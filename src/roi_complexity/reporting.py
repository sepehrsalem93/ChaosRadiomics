"""Figures (PNG and PDF), CSV/LaTeX tables and the Markdown report."""

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import GRIDS

LABELS = {
    "balanced_accuracy": "Balanced accuracy",
    "accuracy": "Accuracy",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "precision": "Precision",
    "f1": "F1",
    "auc": "AUROC",
}
HISTORICAL_NOTES = {
    "brain_2020": "Not from the paper: the number of runs; the SVM kernel scale (median pairwise "
    "distance instead of MATLAB's undocumented heuristic). `Main_Code.m` averages recall and "
    "specificity over both classes, which makes them equal; that value is "
    "`macro_recall_as_in_code` in `historical_runs.csv`. The table gives the usual definitions.",
    "melanoma_2023": "Not from the paper: stratified folds; the selection objective and the "
    "mutation percentage; the SVM kernel scale. The paper reports selection for the combined "
    "features; here it is also applied to each group alone.",
}
STYLE = {
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.hashsalt": "roi-complexity",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(
        out / f"{name}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "Producer": None, "Creator": None},
    )
    _plt().close(fig)


def forest(summary, out, name, metric="balanced_accuracy"):
    plt = _plt()
    sets, models = list(summary["features"].unique()), list(summary["model"].unique())
    colors = plt.get_cmap("tab10").colors
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.5, 0.17 * len(sets) * (len(models) + 1) + 0.8))
        step = len(models) + 1
        for i, m in enumerate(models):
            d = summary[summary["model"] == m].set_index("features").loc[sets]
            y, x = np.arange(len(sets)) * step + i, d[metric]
            err = np.nan_to_num(np.clip([x - d[f"{metric}_lo"], d[f"{metric}_hi"] - x], 0, None))
            ax.errorbar(x, y, xerr=err, fmt="o", ms=3.5, lw=1.1, color=colors[i % 10], label=m)
        ax.set_yticks(np.arange(len(sets)) * step + (len(models) - 1) / 2, sets)
        ax.invert_yaxis()
        ax.axvline(0.5, color="0.6", lw=0.8, ls=":")
        ax.set_xlabel(f"{LABELS[metric]} (95% CI)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _save(fig, out, name)


def roc(predictions, summary, classes, out):
    """Mean ROC per feature set for its best-AUROC model, pooled per repeat."""
    plt = _plt()
    grid = np.linspace(0, 1, 201)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        for i, (s, d) in enumerate(summary.groupby("features", sort=False)):
            if d["auc"].isna().all():
                continue
            m = d.loc[d["auc"].idxmax(), "model"]
            p = predictions[(predictions["features"] == s) & (predictions["model"] == m)]
            curves = []
            for _, q in p.groupby(["repeat", "fold"]):
                y = (q["true"] == classes[1]).to_numpy()
                if y.all() or not y.any():
                    continue
                o = np.argsort(-q["score"].to_numpy(), kind="stable")
                sc, y = q["score"].to_numpy()[o], y[o]
                last = np.r_[sc[1:] != sc[:-1], True]
                tpr = np.r_[0, np.cumsum(y)[last] / y.sum()]
                fpr = np.r_[0, np.cumsum(~y)[last] / (~y).sum()]
                curves.append(np.interp(grid, fpr, tpr))
            if curves:
                c = np.mean(curves, axis=0)
                c[0] = 0
                label = f"{s} / {m} ({d['auc'].max():.2f})"
                ax.plot(grid, c, lw=1.2, color=plt.get_cmap("tab20").colors[i % 20], label=label)
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":")
        ax.set(xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
        ax.set_aspect("equal")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Features / model (AUROC)")
        _save(fig, out, "roc")


def pareto(front, out):
    plt = _plt()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4, 2.8))
        for i, (s, d) in enumerate(front.groupby("features", sort=False)):
            c = plt.get_cmap("tab10").colors[i % 10]
            ax.plot(d["size"], d["error"], "o-", ms=3.5, lw=1, color=c, label=s)
            k = d[d["chosen"]]
            ax.plot(k["size"], k["error"], "o", ms=8, mfc="none", color=c)
        ax.set(xlabel="Number of features", ylabel="Objective (ring = chosen)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _save(fig, out, "pareto_front")


def md_table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values)


def _tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def latex_table(df):
    body = "\n".join(" & ".join(map(_tex, r)) + r" \\" for r in df.values)
    head = " & ".join(map(_tex, df.columns)) + r" \\"
    cols = "ll" + "c" * (len(df.columns) - 2)
    parts = [f"\\begin{{tabular}}{{{cols}}}", r"\hline", head, r"\hline", body, r"\hline"]
    return "\n".join([*parts, r"\end{tabular}", ""])


def format_summary(s):
    out = {"Features": s["features"], "Model": s["model"]}
    for m, name in LABELS.items():
        if m not in s:
            continue
        out[name] = [
            "n/a" if np.isnan(v) else (f"{v:.3f}" if np.isnan(a) else f"{v:.3f} ({a:.3f}-{b:.3f})")
            for v, a, b in zip(s[m], s[f"{m}_lo"], s[f"{m}_hi"])
        ]
    return pd.DataFrame(out)


def _format_historical(h):
    out = {"Features": h["features"], "Model": h["model"]}
    for m in ("accuracy", "sensitivity", "specificity", "balanced_accuracy", "precision", "f1"):
        out[LABELS[m]] = [
            f"{a:.3f} ± {b:.3f}" for a, b in zip(h[f"{m}_mean"], h[f"{m}_sd"].fillna(0))
        ]
    return pd.DataFrame(out)


def write_all(out, res):
    out = Path(out)
    cfg, table = res["cfg"], res["table"]
    counts = table["label"].astype(str).value_counts().sort_index()
    groups = table.groupby(table["label"].astype(str))["group"].nunique()
    lines = [
        f"# Results: {cfg['mode']}",
        "",
        f"{len(table)} images, {table['group'].nunique()} groups. "
        + ", ".join(f"{c}: {n} images / {groups[c]} groups" for c, n in counts.items())
        + f". Variant: {cfg['variant']}. Segmentation: {cfg['segmentation']}. Seed {cfg['seed']}.",
        "",
    ]
    if "synthetic" in table:
        lines += [
            "**SYNTHETIC DATA. The images are random shapes; these numbers only test the software "
            "and say nothing about real images.**",
            "",
        ]
    if res["n_failed"]:
        lines += [f"**{res['n_failed']} images failed and were left out; see `errors.csv`.**", ""]
    if not res["has_groups"]:
        lines += [
            "**Warning: every image is its own group.** The manifest has no `group` column or "
            "it repeats the image ids. Related images (same patient or lesion) cannot be kept "
            "together, so if there are any, all results are too optimistic.",
            "",
        ]
    if "summary" in res:
        s = res["summary"].sort_values("balanced_accuracy", ascending=False, kind="stable")
        shown = format_summary(s)
        (out / "table_modern.tex").write_text(latex_table(shown), encoding="utf-8")
        forest(res["summary"], out, "balanced_accuracy")
        m = cfg["modern"]
        lines += [
            "## Leakage-safe evaluation",
            "",
            f"{m['folds']}-fold cross-validation by group, {m['repeats']} repeats. Imputation, "
            "scaling, feature selection and tuning use the training folds only. Brackets: "
            "approximate 95% corrected resampled t-intervals (Nadeau & Bengio). In simulations "
            "they covered the truth in 90-96% of cases with 40 or more groups and real signal, "
            "and in 83-91% with 20 groups or without signal.",
            "",
            f"Feature selection: {m['selection'] or 'none'}. Tuning: "
            + (
                "grid search for the models that have a grid (" + ", ".join(GRIDS) + ")."
                if m["tune"]
                else "none."
            ),
            "",
        ]
        if len(res["classes"]) == 2:
            roc(res["predictions"], res["summary"], res["classes"], out)
            lines += [f"Positive class: **{res['classes'][1]}**.", ""]
        else:
            lines += [
                "More than two classes: sensitivity, specificity, precision and F1 are macro "
                "averages; AUROC is one-vs-rest and given only for models with probabilities.",
                "",
            ]
        lines += [
            md_table(shown),
            "",
            "The table is sorted by performance, so its first row is chosen on the same data and "
            "is optimistic. Fix the model in advance or confirm it on external data.",
            "",
        ]
        if "differences" in res:
            d = res["differences"]
            t = pd.DataFrame(
                {
                    "A": d["set_a"],
                    "B": d["set_b"],
                    "Model": d["model"],
                    "Metric": d["metric"].map(LABELS),
                    "A - B": [
                        f"{a:+.3f} ({b:+.3f} to {c:+.3f})"
                        for a, b, c in zip(d["difference"], d["lo"], d["hi"])
                    ],
                }
            )
            (out / "table_differences.tex").write_text(latex_table(t), encoding="utf-8")
            lines += [
                "### Paired differences between feature sets",
                "",
                "Same model and same folds; intervals as above. They are not corrected for "
                "multiple comparisons and are too short with few groups, so an interval that "
                "excludes 0 is not a significance test.",
                "",
                md_table(t),
                "",
            ]
        if "ablation" in res:
            forest(res["ablation"], out, "ablation")
            a = format_summary(res["ablation"])[["Features", "Model", "Balanced accuracy", "AUROC"]]
            (out / "table_ablation.tex").write_text(latex_table(a), encoding="utf-8")
            lines += ["### Ablation of feature families", "", md_table(a), ""]
        if "naive" in res:
            j = res["summary"].merge(res["naive"], on=["features", "model"], suffixes=("", "_n"))
            gap = (j["balanced_accuracy_n"] - j["balanced_accuracy"]).to_numpy()
            lines += [
                "### Leakage check",
                "",
                f"Splitting by image instead of by group changed balanced accuracy by "
                f"{gap.mean():+.3f} on average (range {gap.min():+.3f} to {gap.max():+.3f}).",
                "",
            ]
    if "historical" in res:
        t = _format_historical(res["historical"])
        (out / "table_historical.tex").write_text(latex_table(t), encoding="utf-8")
        how = (
            f"random {cfg['historical']['train_fraction']:.0%} training split by image, "
            f"{cfg['historical']['runs']} runs"
            if cfg["mode"] == "brain_2020"
            else f"feature selection on all images, then {cfg['historical']['folds']}-fold "
            "cross-validation by image"
        )
        lines += [
            "## Historical protocol (not leakage-safe)",
            "",
            f"**Do not report these as performance estimates.** Protocol of the paper: {how}. "
            "Mean ± SD over runs or folds.",
            "",
            HISTORICAL_NOTES[cfg["mode"]],
            "",
            md_table(t),
            "",
        ]
        if "front" in res:
            pareto(res["front"], out)
    if "timing" in res:
        t = res["timing"]
        rows = [
            {"Step": c, "Median s/image": f"{t[c].median():.3f}", "Maximum": f"{t[c].max():.3f}"}
            for c in t
            if c.endswith("_s")
        ]
        text = [
            "## Runtime",
            "",
            md_table(pd.DataFrame(rows)),
            "",
            f"Peak memory of a worker process: {t['peak_memory_mb'].max():.0f} MB. The first image "
            "of each process includes compilation.",
            "",
        ]
        if t["dice"].notna().any():
            q = t["dice"].describe()
            text += [
                f"Dice overlap of `{cfg['segmentation']}` with the supplied masks: median "
                f"{q['50%']:.3f}, range {q['min']:.3f} to {q['max']:.3f}, n = {int(q['count'])}.",
                "",
            ]
        # Kept out of report.md, which is identical between runs.
        (out / "runtime.md").write_text("\n".join(text), encoding="utf-8")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_external(out, summary, train, test, classes, failed=(0, 0)):
    shown = format_summary(summary)
    (Path(out) / "table_external.tex").write_text(latex_table(shown), encoding="utf-8")
    forest(summary, Path(out), "external_balanced_accuracy")
    lines = [
        "# External validation",
        "",
        f"Trained on {len(train)} images ({train['group'].nunique()} groups), tested once on "
        f"{len(test)} images ({test['group'].nunique()} groups). Positive class: {classes[-1]}. "
        "Brackets: 95% intervals from resampling test groups, for these fitted models.",
        "",
        f"Images that failed and are missing here: {failed[0]} in training, {failed[1]} in test.",
        "",
        "Shared ids, groups, identical images and identical feature rows were excluded. The same "
        "patient or lesion under different names, and rescaled copies, cannot be detected.",
        "",
        md_table(shown),
        "",
        "Rows are in the order of the configuration. Picking the best row afterwards makes its "
        "result optimistic.",
        "",
    ]
    if "synthetic" in train or "synthetic" in test:
        lines.insert(2, "**SYNTHETIC DATA. These numbers only test the software.**\n")
    (Path(out) / "report.md").write_text("\n".join(lines), encoding="utf-8")


__all__ = ["forest", "roc", "pareto", "write_all", "write_external"]
