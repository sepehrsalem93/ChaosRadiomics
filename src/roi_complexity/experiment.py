"""Experiments in the modes brain_2020, melanoma_2023, enhanced and compare."""

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

try:
    import resource
except ImportError:  # Windows
    resource = None

from . import __version__, data, published, reporting, segment
from .evaluate import (
    MODELS,
    PUBLISHED_MODELS,
    evaluate,
    external_validation,
    paired_differences,
    univariate_auc,
)
from .extract import FeatureConfig, extract_features
from .historical import repeated_holdout, selection_then_kfold
from .pipeline import _sha, check_feature_options, read_features
from .selection import check_options

MODES = ("brain_2020", "melanoma_2023", "enhanced", "compare_brain", "compare_melanoma")
SEGMENTATIONS = ("mask", "fcm_threshold", "oracm")

DEFAULTS = {
    "mode": None,
    "variant": "source",  # source, text or both (published modes)
    "segmentation": "mask",  # mask, fcm_threshold (brain) or oracm (skin)
    "seed": 0,
    "positive": None,
    "protocols": ["historical", "modern"],
    "models": None,  # default: those of the paper, or the enhanced ones
    "features": {},  # FeatureConfig fields for the enhanced features
    "sets": None,  # names of feature sets; default: all that apply
    "historical": {"runs": 10, "train_fraction": 0.8, "folds": 5, "selection": {}},
    "modern": {
        "folds": 5,
        "repeats": 5,
        "bootstrap": 1000,
        "selection": None,
        "tune": False,
        "leakage_check": True,
        "ablation": True,
        "ablation_models": None,  # default: all models
    },
}
OUTPUTS = ("balanced_accuracy", "ablation", "roc", "pareto_front")
RESULT_FILES = (
    "predictions.csv",
    "paired_differences.csv",
    "selection_frequency.csv",
    "segmentation_quality.csv",
    "ablation.csv",
    "univariate.csv",
    "runtime.csv",
    "runtime.md",
    "report.md",
    "run.json",
)
PAPER_MODELS = {
    "brain_2020": ("matlab_svm", "matlab_knn", "patternnet"),
    "melanoma_2023": PUBLISHED_MODELS[:5],
}


def load_config(path_or_dict):
    user = path_or_dict
    if not isinstance(user, dict):
        user = yaml.safe_load(Path(user).read_text(encoding="utf-8")) or {}
    cfg = {**DEFAULTS, **user}
    for part in ("historical", "modern"):
        cfg[part] = {**DEFAULTS[part], **(user.get(part) or {})}
        extra = set(cfg[part]) - set(DEFAULTS[part])
        if extra:
            raise ValueError(f"unknown keys in '{part}': {sorted(extra)}")
    extra = set(cfg) - set(DEFAULTS)
    if extra:
        raise ValueError(f"unknown configuration keys: {sorted(extra)}")
    if cfg["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if cfg["variant"] not in (*published.VARIANTS, "both"):
        raise ValueError("variant must be source, text or both")
    if cfg["segmentation"] not in SEGMENTATIONS:
        raise ValueError(f"segmentation must be one of {SEGMENTATIONS}")
    if not set(cfg["protocols"]) <= {"historical", "modern"}:
        raise ValueError("protocols may contain historical and modern")
    if cfg["mode"] not in PAPER_MODELS and "protocols" not in user:
        cfg["protocols"] = ["modern"]
    if cfg["mode"] not in PAPER_MODELS and "historical" in cfg["protocols"]:
        raise ValueError("the historical protocol exists only for the two published modes")
    if cfg["models"] is None:
        cfg["models"] = list(PAPER_MODELS.get(cfg["mode"], MODELS))
    bad = (
        {*cfg["models"], *(cfg["modern"]["ablation_models"] or ())}
        - set(MODELS)
        - set(PUBLISHED_MODELS)
    )
    if bad:
        raise ValueError(f"unknown models: {sorted(bad)}")
    check_feature_options(cfg["features"])
    if not cfg["models"] or not cfg["protocols"]:
        raise ValueError("models and protocols must not be empty")
    _named_sets(cfg)
    h, m = cfg["historical"], cfg["modern"]
    whole = [("historical.runs", h["runs"], 1), ("historical.folds", h["folds"], 2)]
    whole += [("modern.folds", m["folds"], 2), ("modern.repeats", m["repeats"], 1)]
    whole += [("modern.bootstrap", m["bootstrap"], 1)]
    for name, v, low in whole:
        if not isinstance(v, int) or isinstance(v, bool) or v < low:
            raise ValueError(f"{name} must be a whole number of at least {low}")
    if not 0 < h["train_fraction"] < 1:
        raise ValueError("historical.train_fraction must lie between 0 and 1")
    if h["selection"] and cfg["mode"] != "melanoma_2023":
        raise ValueError("historical.selection is only used in mode melanoma_2023")
    for sel in (h["selection"], m["selection"]):
        if sel:
            check_options(**sel)
    return cfg


def _clear(out):
    """Remove results of an earlier run, so that old and new files never mix."""
    for pattern in ("metrics*.csv", "historical_*.csv", "table_*.tex", "*.png", "*.pdf"):
        for f in out.glob(pattern):
            if f.stem.startswith(OUTPUTS) or f.suffix in (".csv", ".tex"):
                f.unlink()
    for name in RESULT_FILES:
        (out / name).unlink(missing_ok=True)


def _plan(cfg):
    """(paper or None, variants, whether the enhanced features are computed)."""
    mode = cfg["mode"]
    paper = {
        "compare_brain": "brain_2020",
        "compare_melanoma": "melanoma_2023",
        "enhanced": None,
    }.get(mode, mode)
    variants = published.VARIANTS if cfg["variant"] == "both" else (cfg["variant"],)
    return paper, variants, mode not in published.PAPERS


def _load(row, cfg, melanoma):
    """Grey image and mask, with the preprocessing of the chosen mode."""
    given = data.read_mask(row["mask"]) if "mask" in row else None
    if melanoma:
        if Path(row["image"]).suffix.lower() == ".mat":
            raise ValueError("melanoma mode expects photographs, not .mat files")
        gray = published.to_gray_matlab(data._read_array(row["image"]))
        if given is not None and given.shape != gray.shape:
            raise ValueError(f"image {gray.shape} and mask {given.shape} differ in size")
        gray, given = published.resize_melanoma(gray, given)
    else:
        gray = data.read_image(row["image"])
    if cfg["segmentation"] == "mask":
        if given is None:
            raise ValueError("no mask column; choose a segmentation method")
        return gray, given, np.nan
    method = {"fcm_threshold": segment.segment_brain, "oracm": segment.segment_lesion}
    mask = method[cfg["segmentation"]](gray)
    return gray, mask, segment.dice(mask, given) if given is not None else np.nan


def extraction_id(cfg):
    """Short hash of everything that influences feature values."""
    what = [
        __version__,
        _plan(cfg),
        cfg["segmentation"],
        asdict(FeatureConfig(**(cfg["features"] or {}))),
    ]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:12]


def _own_groups(table):
    """True if groups are missing or merely repeat the image ids."""
    return "group" not in table or table["group"].astype(str).equals(table["id"].astype(str))


def _failures(features_csv):
    """Number of failed images recorded next to a feature table."""
    f = Path(features_csv).with_name("errors.csv")
    return len(pd.read_csv(f)) if f.exists() else 0


def _peak_mb():
    if resource is None:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _extract_one(row, cfg):
    paper, variants, enhanced = _plan(cfg)
    info = {"id": row["id"]}
    t0 = time.perf_counter()
    try:
        gray, mask, dice = _load(row, cfg, paper == "melanoma_2023")
        info["pixel_hash"] = hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest()[:16]
        info |= {"dice": dice, "load_and_segment_s": time.perf_counter() - t0}
        feats = {}
        for v in variants if paper else ():
            t = time.perf_counter()
            feats |= published.published_features(paper, gray, mask, v)
            info[f"{paper}_{v}_s"] = time.perf_counter() - t
        if enhanced:
            t = time.perf_counter()
            feats |= extract_features(gray, mask, FeatureConfig(**(cfg["features"] or {})))
            info["enhanced_s"] = time.perf_counter() - t
        info["peak_memory_mb"] = _peak_mb()
        return feats, info, None
    except Exception as e:  # one bad file must not stop a long run
        return None, info, f"{type(e).__name__}: {e}"


def extract(manifest, cfg, n_jobs=1, shard=None):
    """Feature table, per-image runtime table and failures for a manifest.

    shard : (k, n) computes only every n-th image, for job arrays.
    """
    if shard:
        k, n = shard
        if not 1 <= k <= n:
            raise ValueError("shard must be k/n with 1 <= k <= n")
        manifest = manifest.iloc[k - 1 :: n]
    rows = manifest.to_dict("records")
    out = Parallel(n_jobs=n_jobs)(delayed(_extract_one)(r, cfg) for r in rows)
    good, timing, bad = [], [], []
    for r, (feats, info, err) in zip(rows, out):
        if err:
            bad.append({"id": r["id"], "image": r["image"], "error": err})
            continue
        meta = {"id": r["id"], "group": r.get("group", r["id"]), "label": r["label"]}
        meta |= {"pixel_hash": info.pop("pixel_hash"), "extraction": extraction_id(cfg)}
        if "synthetic" in r:
            meta["synthetic"] = r["synthetic"]
        good.append(meta | feats)
        timing.append(info)
    if not good and not shard:
        reason = bad[0]["error"] if bad else "the manifest is empty"
        raise RuntimeError(f"no image could be processed; first error: {reason}")
    if not good:  # a shard without usable images still gets a readable table
        good = pd.DataFrame(columns=["id", "group", "label", "pixel_hash", "extraction"])
        timing = pd.DataFrame(columns=["id"])
    return (
        pd.DataFrame(good),
        pd.DataFrame(timing),
        pd.DataFrame(bad, columns=["id", "image", "error"]),
    )


def ablation_sets(table):
    """Each family alone and everything but that family (enhanced features)."""
    fams = [f for f in ("contour", "interior", "texture", "intensity", "shape")]
    present = [f for f in fams if any(c.startswith(f + ".") for c in table)]
    if len(present) < 2:
        return {}
    out = {f"only {f}": (f,) for f in present}
    out |= {f"without {f}": tuple(g for g in present if g != f) for f in present}
    out["all"] = tuple(present)
    return out


def _named_sets(cfg):
    if not cfg["sets"]:
        return None
    from .evaluate import FEATURE_SETS

    bad = set(cfg["sets"]) - set(FEATURE_SETS)
    if bad:
        raise ValueError(f"unknown feature sets: {sorted(bad)}")
    return {k: FEATURE_SETS[k] for k in cfg["sets"]}


def _comparison_pairs(names, paper):
    """Enhanced against published, and everything against the shape baseline."""
    pub = [n for n in names if paper and n.startswith(paper) and n.endswith(":combined")]
    pairs = [(e, p) for e, p in product(("all", "complexity+texture"), pub) if e in names]
    pairs += [(n, "shape") for n in [*pub, "complexity", "all"] if {n, "shape"} <= set(names)]
    return pairs


def analyse(table, cfg, out, n_jobs=1, has_groups=True, timing=None, n_failed=0):
    """Run the configured protocols on a feature table and write all results."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _clear(out)
    sets, seed, pos = _named_sets(cfg), cfg["seed"], cfg["positive"]
    res = {"cfg": cfg, "table": table, "has_groups": has_groups, "n_failed": n_failed}
    clock = {}

    def save(df, name):
        df.to_csv(out / name, index=False, float_format="%.6g")

    if "historical" in cfg["protocols"]:
        t = time.perf_counter()
        h = cfg["historical"]
        if cfg["mode"] == "brain_2020":
            summary, runs, _ = repeated_holdout(
                table, cfg["models"], pos, sets, h["runs"], h["train_fraction"], seed
            )
        else:
            summary, runs, picked = selection_then_kfold(
                table, cfg["models"], pos, sets, h["folds"], seed, h["selection"], n_jobs
            )
            front = [
                {"features": s, "size": k, "error": e, "chosen": bool((m == r.mask).all())}
                for s, (_, r) in picked.items()
                for k, e, m in r.front
            ]
            chosen = [
                {"features": s, "feature": c}
                for s, (cols, r) in picked.items()
                for c, keep in zip(cols, r.mask)
                if keep
            ]
            save(pd.DataFrame(chosen), "historical_selected_features.csv")
            if front:
                res["front"] = pd.DataFrame(front)
                save(res["front"], "historical_pareto_front.csv")
        save(summary, "historical_metrics.csv")
        save(runs, "historical_runs.csv")
        res["historical"] = summary
        clock["historical_s"] = time.perf_counter() - t

    if "modern" in cfg["protocols"]:
        t = time.perf_counter()
        m = cfg["modern"]
        kw = dict(
            models=cfg["models"],
            positive=pos,
            folds=m["folds"],
            repeats=m["repeats"],
            bootstrap=m["bootstrap"],
            seed=seed,
            n_jobs=n_jobs,
            selection=m["selection"],
            tune=m["tune"],
        )
        summary, preds, classes, extra = evaluate(table, sets=sets, details=True, **kw)
        save(summary, "metrics.csv")
        preds.to_csv(out / "predictions.csv", index=False, float_format="%.6g")
        res |= {"summary": summary, "predictions": preds, "classes": classes}
        if len(extra["selection"]):
            save(extra["selection"], "selection_frequency.csv")
        paper = _plan(cfg)[0]
        pairs = _comparison_pairs(list(summary["features"].unique()), paper)
        diff = paired_differences(summary, extra["folds"], pairs, m["folds"])
        if len(diff):
            save(diff, "paired_differences.csv")
            res["differences"] = diff
        ab = ablation_sets(table) if m["ablation"] else {}
        if ab:
            only = {"models": m["ablation_models"] or cfg["models"]}
            res["ablation"] = evaluate(table, sets=ab, **(kw | only))[0]
            save(res["ablation"], "ablation.csv")
        if m["leakage_check"] and has_groups and table["group"].nunique() < len(table):
            res["naive"] = evaluate(table, sets=sets, split_unit="image", **kw)[0]
            save(res["naive"], "metrics_image_level_split.csv")
        uni = univariate_auc(table, classes)
        if len(uni):
            save(uni, "univariate.csv")
        clock["modern_s"] = time.perf_counter() - t

    if timing is not None and len(timing):
        save(timing, "runtime.csv")
        res["timing"] = timing
        if timing["dice"].notna().any():
            save(timing[["id", "dice"]], "segmentation_quality.csv")
    reporting.write_all(out, res)
    return res, clock


def _record(cfg, clock, **extra):
    packages = (
        "numpy",
        "scipy",
        "scikit-learn",
        "scikit-image",
        "PyWavelets",
        "numba",
        "pandas",
        "joblib",
    )
    return {
        "roi_complexity": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in packages},
        "config": cfg,
        "runtime": clock | {"peak_memory_mb": _peak_mb()},
        **extra,
    }


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def run(manifest_path, config, out, n_jobs=1):
    cfg = load_config(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = data.load_manifest(manifest_path)
    if len(manifest) == 0:
        raise ValueError("the manifest is empty")
    if cfg["positive"] is not None and cfg["positive"] not in set(manifest["label"]):
        raise ValueError(
            f"positive class '{cfg['positive']}' is not among the labels "
            f"{sorted(set(manifest['label']))}"
        )
    t = time.perf_counter()
    table, timing, errors = extract(manifest, cfg, n_jobs)
    extraction = time.perf_counter() - t
    table.to_csv(out / "features.csv", index=False, float_format="%.10g")
    table = read_features(out / "features.csv")  # same rounding as a later re-analysis
    (out / "errors.csv").unlink(missing_ok=True)
    if len(errors):
        errors.to_csv(out / "errors.csv", index=False)
    res, clock = analyse(table, cfg, out, n_jobs, not _own_groups(manifest), timing, len(errors))
    clock = {"extraction_s": extraction} | clock
    _write_json(
        out / "run.json",
        _record(
            cfg,
            clock,
            manifest_sha256=_sha(manifest_path),
            features_sha256=_sha(out / "features.csv"),
            n_images=len(table),
            n_failed=len(errors),
        ),
    )
    return res, errors


def run_external(train_csv, test_csv, config, out):
    """Fit on one feature table, test once on another."""
    cfg = load_config(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a, b = read_features(train_csv), read_features(test_csv)
    m = cfg["modern"]
    summary, preds, classes = external_validation(
        a,
        b,
        _named_sets(cfg),
        cfg["models"],
        cfg["positive"],
        m["bootstrap"],
        cfg["seed"],
        m["selection"],
        m["tune"],
    )
    summary.to_csv(out / "external_metrics.csv", index=False, float_format="%.6g")
    preds.to_csv(out / "external_predictions.csv", index=False, float_format="%.6g")
    failed = _failures(train_csv), _failures(test_csv)
    reporting.write_external(out, summary, a, b, classes, failed)
    _write_json(
        out / "run.json",
        _record(cfg, {}, train_sha256=_sha(train_csv), test_sha256=_sha(test_csv)),
    )
    return summary
