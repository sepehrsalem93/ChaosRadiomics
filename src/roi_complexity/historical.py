"""The evaluation protocols of the two papers, kept apart from ``evaluate``.

These numbers are for comparison with the papers only. Both protocols split by
image, so slices of one patient can be in training and test data, and the 2023
protocol selects features on all images before cross-validation. Expect
optimistic results.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

from .evaluate import confusion_metrics, encode_labels, fit_model, in_id_order, matrix, resolve_sets
from .selection import select_features


def _confusion(y, p):
    cm = np.zeros((2, 2))
    np.add.at(cm, (y, p), 1)
    return cm


def _summarise(runs):
    df = pd.DataFrame(runs)
    metrics = [c for c in df if c not in ("features", "model", "run")]
    g = df.groupby(["features", "model"], sort=False)[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    return out[[f"{m}_{s}" for m in metrics for s in ("mean", "sd")]].reset_index()


def _row(features, model, run, y, p):
    m = {k: float(v) for k, v in confusion_metrics(_confusion(y, p)).items()}
    # Main_Code.m averages recall and specificity over both classes. With two
    # classes the two averages are the same number.
    m["macro_recall_as_in_code"] = m["balanced_accuracy"]
    return {"features": features, "model": model, "run": run, **m}


def _check_binary(classes):
    if len(classes) != 2:
        raise ValueError(f"the published protocols need two classes, got {classes}")


def repeated_holdout(table, models, positive, sets=None, runs=10, train_fraction=0.8, seed=0):
    """2020 paper: random 80/20 split by image, repeated "several times".

    The number of repetitions is not published; 10 is assumed.
    """
    table = in_id_order(table)
    y, classes = encode_labels(table["label"], positive)
    _check_binary(classes)
    rows, n = [], len(y)
    for s, cols in resolve_sets(table, sets).items():
        x = matrix(table, cols)
        for run in range(runs):
            rng = np.random.default_rng([seed, run])
            for _ in range(1000):  # redraw the rare split that misses a class
                order = rng.permutation(n)
                tr, te = np.split(order, [int(np.floor(train_fraction * n))])
                if len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2:
                    break
            else:
                raise ValueError("could not draw a split containing both classes")
            for m in models:
                est, _ = fit_model(m, x[tr], y[tr], tr, seed + run)
                rows.append(_row(s, m, run, y[te], est.predict(x[te])))
    return _summarise(rows), pd.DataFrame(rows), {}


def selection_then_kfold(
    table, models, positive, sets=None, folds=5, seed=0, selection=None, n_jobs=1
):
    """2023 paper: select features on ALL images, then 5-fold CV by image."""
    from joblib import Parallel, delayed

    table = in_id_order(table)
    y, classes = encode_labels(table["label"], positive)
    _check_binary(classes)
    rows, results = [], {}
    names = resolve_sets(table, sets)
    selection = {"method": "nsga2"} | (selection or {})
    if selection["method"] == "nsga2":
        selection = {"n_features": 8} | selection

    def choose(cols):
        x = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(
            matrix(table, cols)
        )
        return select_features(x, y, seed=seed, **selection)

    picked = Parallel(n_jobs=n_jobs)(delayed(choose)(c) for c in names.values())
    for (s, cols), res in zip(names.items(), picked):
        results[s] = (cols, res)
        x = matrix(table, cols)[:, res.mask]
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        for run, (tr, te) in enumerate(cv.split(x, y)):
            for m in models:
                est, _ = fit_model(m, x[tr], y[tr], tr, seed + run)
                rows.append(_row(s, m, run, y[te], est.predict(x[te])))
    return _summarise(rows), pd.DataFrame(rows), results
