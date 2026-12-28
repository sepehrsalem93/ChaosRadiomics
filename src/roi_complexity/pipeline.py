"""End-to-end run: manifest -> features -> cross-validation -> report."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import yaml
from joblib import Parallel, delayed

from . import __version__, data
from .evaluate import FEATURE_SETS, MODELS, evaluate, univariate_auc
from .extract import FeatureConfig, extract_features

DEFAULTS = {
    "seed": 0,
    "segmentation": None,  # "fcm" to segment images that have no mask
    "clusters": 4,  # intensity groups for that segmentation
    "features": {},  # any field of FeatureConfig
    "evaluation": {
        "positive": None,
        "folds": 5,
        "repeats": 5,
        "bootstrap": 1000,
        "models": list(MODELS),
        "leakage_check": True,
    },
}


def check_feature_options(options):
    """Fail early on an unknown field or a wavelet that does not exist."""
    options = options or {}
    bad = set(options) - set(FeatureConfig.__dataclass_fields__)
    if bad:
        raise ValueError(f"unknown feature options: {sorted(bad)}")
    pywt.Wavelet(FeatureConfig(**options).wavelet)


def read_features(path):
    """Feature table with exact numbers; ids, groups and labels stay text."""
    kinds = {"id": str, "group": str, "label": str}
    return pd.read_csv(path, dtype=kinds, float_precision="round_trip")


def load_config(path=None):
    user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {} if path else {}
    cfg = {**DEFAULTS, **user}
    cfg["evaluation"] = {**DEFAULTS["evaluation"], **(user.get("evaluation") or {})}
    cfg["features"] = user.get("features") or {}
    if cfg["segmentation"] not in (None, "fcm"):
        raise ValueError("segmentation must be null or 'fcm'")
    unknown = (set(cfg) - set(DEFAULTS)) | (set(cfg["evaluation"]) - set(DEFAULTS["evaluation"]))
    if unknown:
        raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
    bad = set(cfg["evaluation"]["models"]) - set(MODELS)
    if bad:
        raise ValueError(f"unknown models: {sorted(bad)}")
    check_feature_options(cfg["features"])
    return cfg


def _one(row, fc, segmentation, clusters):
    try:
        image = data.read_image(row["image"])
        if "mask" in row:
            mask = data.read_mask(row["mask"])
        elif segmentation == "fcm":
            from .segment import segment_brightest

            mask = segment_brightest(image, clusters)
        else:
            raise ValueError("no mask column; set 'segmentation: fcm' or provide masks")
        return extract_features(image, mask, fc), None
    except Exception as e:  # one bad file must not stop a long run
        return None, f"{type(e).__name__}: {e}"


def extract_table(manifest, cfg, n_jobs=1):
    """Features for every row of a manifest, plus a table of failures."""
    fc = FeatureConfig(**cfg["features"])
    rows = manifest.to_dict("records")
    results = Parallel(n_jobs=n_jobs, verbose=1 if len(rows) > 50 else 0)(
        delayed(_one)(r, fc, cfg["segmentation"], cfg["clusters"]) for r in rows
    )
    good, bad = [], []
    for r, (feats, err) in zip(rows, results):
        if err:
            bad.append({"id": r["id"], "image": r["image"], "error": err})
        else:
            meta = {"id": r["id"], "group": r.get("group", r["id"]), "label": r["label"]}
            if "synthetic" in r:
                meta["synthetic"] = r["synthetic"]
            good.append(meta | feats)
    if not good:
        reason = bad[0]["error"] if bad else "the manifest is empty"
        raise RuntimeError(f"no image could be processed; first error: {reason}")
    return pd.DataFrame(good), pd.DataFrame(bad, columns=["id", "image", "error"])


def _figure(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = list(summary["features"].unique())
    models = list(summary["model"].unique())
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(sets) * (len(models) + 1) + 1.2))
    colors = plt.get_cmap("tab10").colors
    for i, m in enumerate(models):
        d = summary[summary["model"] == m].set_index("features").loc[sets]
        y = np.arange(len(sets)) * (len(models) + 1) + i
        x = d["balanced_accuracy"]
        err = np.clip([x - d["balanced_accuracy_lo"], d["balanced_accuracy_hi"] - x], 0, None)
        ax.errorbar(x, y, xerr=err, fmt="o", ms=5, lw=1.5, color=colors[i], label=m)
    ax.set_yticks(np.arange(len(sets)) * (len(models) + 1) + (len(models) - 1) / 2, sets)
    ax.invert_yaxis()
    ax.set_xlabel("Balanced accuracy (95% interval)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values)


def _ci(d, m):
    return [f"{a:.3f} ({b:.3f}-{c:.3f})" for a, b, c in zip(d[m], d[f"{m}_lo"], d[f"{m}_hi"])]


def write_report(out, table, summary, naive, classes, uni, n_failed, has_groups, cfg):
    s = summary.sort_values("balanced_accuracy", ascending=False, kind="stable")
    show = pd.DataFrame(
        {
            "Features": s["features"],
            "Model": s["model"],
            "Balanced accuracy": _ci(s, "balanced_accuracy"),
            "Accuracy": _ci(s, "accuracy"),
            "Sensitivity": s["sensitivity"].map("{:.3f}".format),
            "Specificity": s["specificity"].map("{:.3f}".format),
            "F1": s["f1"].map("{:.3f}".format),
            "AUC": s["auc"].map("{:.3f}".format),
        }
    )
    counts = table["label"].astype(str).value_counts()
    groups = table.groupby(table["label"].astype(str))["group"].nunique()
    ev = cfg["evaluation"]
    lines = [
        "# Results",
        "",
        f"{len(table)} images from {table['group'].nunique()} groups. "
        + ", ".join(f"{c}: {counts[c]} images / {groups[c]} groups" for c in classes)
        + f". {ev['folds']}-fold cross-validation, {ev['repeats']} repeats, seed {cfg['seed']}.",
        "",
    ]
    if len(classes) == 2:
        lines += [f"Positive class: **{classes[1]}**.", ""]
    if "synthetic" in table:
        lines += [
            "**SYNTHETIC DATA. The images are random shapes; these numbers only test the software "
            "and say nothing about real images.**",
            "",
        ]
    if n_failed:
        lines += [f"**{n_failed} images failed and were left out; see `errors.csv`.**", ""]
    if not has_groups:
        lines += [
            "**Warning: every image is its own group.** The manifest has no `group` column or "
            "it repeats the image ids. Related images (same patient or lesion) cannot be kept "
            "together, so if there are any, all results are too optimistic.",
            "",
        ]
    lines += [
        "![Balanced accuracy](balanced_accuracy.png)",
        "",
        _table(show),
        "",
        "Brackets are approximate 95% corrected resampled t-intervals. The table is sorted by "
        "performance, so its top row is selected on the same data and is optimistic. Fix the "
        "model in advance or confirm it on new data.",
        "",
    ]
    if naive is not None:
        j = summary.merge(naive, on=["features", "model"], suffixes=("", "_naive"))
        gap = (j["balanced_accuracy_naive"] - j["balanced_accuracy"]).to_numpy()
        lines += [
            "## Leakage check",
            "",
            "The same models were also run with an image-level split, which lets one group appear "
            f"in both training and test data. That changed balanced accuracy by {gap.mean():+.3f} "
            f"on average (range {gap.min():+.3f} to {gap.max():+.3f}). Do not report the "
            "image-level numbers as performance.",
            "",
        ]
    if len(uni):
        top = uni.head(10).assign(
            auc=lambda d: d["auc"].map("{:.3f}".format),
            missing=lambda d: d["missing"].map("{:.0%}".format),
        )
        lines += [
            "## Strongest single features",
            "",
            "AUC on the full data, for description only. Below 0.5 means lower values in the "
            "positive class.",
            "",
            _table(top.rename(columns={"feature": "Feature", "auc": "AUC", "missing": "Missing"})),
            "",
        ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(table, cfg, out, n_failed=0, has_groups=True, n_jobs=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("metrics_image_level_split.csv", "univariate.csv", "report.md"):
        (out / name).unlink(missing_ok=True)
    ev = dict(cfg["evaluation"])
    check = ev.pop("leakage_check")
    kw = dict(ev, seed=cfg["seed"], n_jobs=n_jobs)
    summary, preds, classes = evaluate(table, **kw)
    naive = None
    if check and has_groups and table["group"].nunique() < len(table):
        naive = evaluate(table, split_unit="image", **kw)[0]
        naive.to_csv(out / "metrics_image_level_split.csv", index=False, float_format="%.6g")
    uni = univariate_auc(table, classes)
    summary.to_csv(out / "metrics.csv", index=False, float_format="%.6g")
    preds.to_csv(out / "predictions.csv", index=False)
    if len(uni):
        uni.to_csv(out / "univariate.csv", index=False, float_format="%.6g")
    _figure(summary, out / "balanced_accuracy.png")
    write_report(out, table, summary, naive, classes, uni, n_failed, has_groups, cfg)
    return summary


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(manifest_path, out, config_path=None, n_jobs=1):
    """Full pipeline. Same inputs, config and package versions give same files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    manifest = data.load_manifest(manifest_path)
    table, errors = extract_table(manifest, cfg, n_jobs)
    table.to_csv(out / "features.csv", index=False, float_format="%.10g")
    table = read_features(out / "features.csv")
    (out / "errors.csv").unlink(missing_ok=True)
    if len(errors):
        errors.to_csv(out / "errors.csv", index=False)
    has_groups = "group" in manifest and not manifest["group"].equals(manifest["id"])
    summary = run_evaluation(table, cfg, out, len(errors), has_groups, n_jobs)
    packages = ("numpy", "scipy", "scikit-learn", "scikit-image", "PyWavelets", "numba", "pandas")
    record = {
        "roi_complexity": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in packages},
        "config": cfg,
        "manifest_sha256": _sha(manifest_path),
        "features_sha256": _sha(out / "features.csv"),
        "metrics_sha256": _sha(out / "metrics.csv"),
        "n_images": len(table),
        "n_failed": len(errors),
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return summary, errors


__all__ = ["DEFAULTS", "FEATURE_SETS", "extract_table", "load_config", "run", "run_evaluation"]
