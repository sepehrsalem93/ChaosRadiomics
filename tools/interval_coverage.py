#!/usr/bin/env python3
"""Coverage of the confidence intervals on simulated data (about 6 minutes, 2 cores).

Three images per patient, five features of which one may differ between classes,
logistic regression, 5-fold cross-validation with 5 repeats, 300 data sets per
row. The true value is the mean performance, on new patients, of models trained
on 80% of the patients.
"""

import os
import warnings

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from roi_complexity.evaluate import evaluate, fit_model, predict_scores, weighted_auc


def sample(rng, groups, signal):
    y = np.arange(groups) % 2
    centre = rng.normal(size=(groups, 5))
    centre[:, 0] += signal * y
    g = np.repeat(np.arange(groups), 3)
    return centre[g] + 0.5 * rng.normal(size=(len(g), 5)), y[g], g


def truth(groups, signal):
    if signal == 0:
        return {"balanced_accuracy": 0.5, "auc": 0.5}
    out = []
    for s in range(150):
        rng = np.random.default_rng([99, s])
        x, y, g = sample(rng, int(0.8 * groups), signal)
        z, t, _ = sample(rng, 2000, signal)
        est, _ = fit_model("logistic", x, y, g, 0)
        p = est.predict(z)
        ba = ((p[t == 1] == 1).mean() + (p[t == 0] == 0).mean()) / 2
        score = predict_scores(est, z, 2)[:, 1]
        out.append((ba, weighted_auc(t, score, np.ones((1, len(t))))[0]))
    return dict(zip(("balanced_accuracy", "auc"), np.mean(out, axis=0)))


def one(seed, groups, signal):
    warnings.simplefilter("ignore")
    x, y, g = sample(np.random.default_rng([seed, groups, int(10 * signal)]), groups, signal)
    df = pd.DataFrame(x, columns=[f"shape.f{i}" for i in range(5)])
    df["label"], df["group"] = y.astype(str), g
    return evaluate(df, models=("logistic",), bootstrap=400, seed=seed)[0].iloc[0]


def main():
    print("| Groups | Signal | Metric | Corrected t | Group bootstrap |\n|---|---|---|---|---|")
    for groups, signal in ((20, 1.5), (40, 0), (40, 1.5), (100, 1.5), (230, 1.5)):
        t = truth(groups, signal)
        r = pd.DataFrame(Parallel(-1)(delayed(one)(s, groups, signal) for s in range(300)))
        for m, v in t.items():
            c = [((r[f"{m}{k}_lo"] <= v) & (v <= r[f"{m}{k}_hi"])).mean() for k in ("", "_boot")]
            print(f"| {groups} | {signal} | {m} | {c[0]:.3f} | {c[1]:.3f} |", flush=True)


if __name__ == "__main__":
    main()
