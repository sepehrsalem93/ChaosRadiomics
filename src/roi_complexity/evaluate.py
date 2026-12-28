"""Leakage-safe classification: repeated, stratified, group-aware CV."""

import re
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student_t
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .networks import LMNetwork, MatlabKNN, MatlabSVM
from .selection import select_features

FEATURE_SETS = {
    "shape": ("shape",),
    "complexity": ("contour", "interior"),
    "texture": ("texture", "intensity"),
    "complexity+texture": ("contour", "interior", "texture", "intensity"),
    "all": ("contour", "interior", "texture", "intensity", "shape"),
    "legacy": ("legacy",),
}
for _p, _v in product(("brain_2020", "melanoma_2023"), ("source", "text")):
    _f = f"{_p}_{_v}"
    FEATURE_SETS |= {
        f"{_f}:nonlinear": (f"{_f}_nonlinear",),
        f"{_f}:texture": (f"{_f}_texture",),
        f"{_f}:combined": (f"{_f}_nonlinear", f"{_f}_texture"),
    }

MODELS = ("logistic", "svm", "knn", "naive_bayes", "boosting", "mlp")
NETWORKS = ("patternnet", "feedforwardnet", "fitnet")
PUBLISHED_MODELS = ("matlab_svm", "matlab_knn", *NETWORKS)
# The same networks with 15% of the training rows held out for early stopping.
PUBLISHED_MODELS += tuple(f"{n}+validation" for n in NETWORKS)
METRICS = (
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "gmean",
    "auc",
)

GRIDS = {
    "logistic": {"C": [0.01, 0.1, 1, 10]},
    "svm": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
    "knn": {"n_neighbors": [3, 5, 9, 15]},
    "boosting": {"n_estimators": [50, 100], "max_depth": [2, 3]},
    "mlp": {"alpha": [1e-3, 1e-1, 1.0]},
}


def make_model(name, seed):
    model = {
        "logistic": lambda: LogisticRegression(max_iter=5000, class_weight="balanced"),
        "svm": lambda: SVC(kernel="rbf", gamma="scale", class_weight="balanced"),
        "knn": lambda: KNeighborsClassifier(5),
        "naive_bayes": GaussianNB,
        "boosting": lambda: GradientBoostingClassifier(random_state=seed),
        # Same hidden layers as the paper's networks.
        "mlp": lambda: MLPClassifier((15, 19), alpha=1e-2, max_iter=2000, random_state=seed),
        "matlab_svm": MatlabSVM,
        "matlab_knn": MatlabKNN,
    } | {
        n + suffix: (lambda n=n, v=bool(suffix): LMNetwork(n, validation=v, random_state=seed))
        for n in NETWORKS
        for suffix in ("", "+validation")
    }
    model = model[name]()
    # Imputation and scaling are refitted inside every training fold.
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    if name in PUBLISHED_MODELS:  # these scale internally, as in MATLAB
        return make_pipeline(impute, model)
    return make_pipeline(impute, StandardScaler(), model)


def choose_features(x, y, groups, seed, selection):
    """Column mask from training rows only."""
    filled = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(x)
    return select_features(filled, y, seed=seed, groups=groups, **selection).mask


def fit_model(name, x, y, groups, seed, selection=None, tune=False):
    """Fit one model on training data only. Returns (estimator, column mask).

    Feature selection and the hyperparameter search see nothing but the rows
    passed in, and split them by group.
    """
    if isinstance(selection, np.ndarray):  # chosen earlier on the same rows
        keep = selection
    elif selection:
        keep = choose_features(x, y, groups, seed, selection)
    else:
        keep = np.ones(x.shape[1], bool)
    est = make_model(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if tune and name in GRIDS:
            smallest = min(len(np.unique(groups[y == c])) for c in np.unique(y))
            if smallest >= 2:
                cv = StratifiedGroupKFold(min(3, smallest), shuffle=True, random_state=seed)
                step = est.steps[-1][0]
                est = GridSearchCV(
                    est,
                    {f"{step}__{k}": v for k, v in GRIDS[name].items()},
                    scoring="balanced_accuracy",
                    cv=list(cv.split(x, y, groups)),
                )
        est.fit(x[:, keep], y)
    return est, keep


def in_id_order(df):
    """Rows sorted by id, so that splits do not depend on the order of the manifest."""
    if "id" in df:
        df = df.sort_values("id", key=lambda v: v.astype(str), kind="stable")
    return df.reset_index(drop=True)


def matrix(df, columns):
    """Feature values with infinities (e.g. SampEn without matches) as missing."""
    x = df[columns].to_numpy(float, copy=True)
    x[~np.isfinite(x)] = np.nan
    return x


def _divide(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.true_divide(a, b)


def confusion_metrics(cm):
    """Metrics from confusion matrices of shape (..., k, k), rows = truth.

    With two classes the second one is the positive class; with more, the
    per-class values are macro-averaged.
    """
    cm = np.asarray(cm, dtype=float)
    total = cm.sum((-1, -2))
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fn = cm.sum(-1) - tp
    fp = cm.sum(-2) - tp
    tn = total[..., None] - tp - fn - fp
    sens, spec = _divide(tp, tp + fn), _divide(tn, tn + fp)
    prec = np.where(tp + fp > 0, _divide(tp, np.maximum(tp + fp, 1)), 0.0)
    f1 = _divide(2 * tp, 2 * tp + fp + fn)

    def pick(a):
        return a[..., 1] if cm.shape[-1] == 2 else a.mean(-1)

    return {
        "accuracy": _divide(tp.sum(-1), total),
        "balanced_accuracy": sens.mean(-1),
        "sensitivity": pick(sens),
        "specificity": pick(spec),
        "precision": pick(prec),
        "f1": pick(f1),
        "gmean": np.sqrt(pick(sens) * pick(spec)),
    }


def weighted_auc(y, scores, weights):
    """AUC for each row of ``weights`` (draws x samples); ties count one half."""
    y, scores, w = np.asarray(y), np.asarray(scores), np.atleast_2d(weights).astype(float)
    order = np.argsort(scores, kind="stable")
    s, w, pos = scores[order], w[:, order], y[order] == 1
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    p = np.add.reduceat(w * pos, start, axis=1)
    n = np.add.reduceat(w * ~pos, start, axis=1)
    below = np.cumsum(n, axis=1) - n
    return _divide((p * (below + n / 2)).sum(1), p.sum(1) * n.sum(1))


def _splits(y, groups, folds, seed, unit):
    if unit == "group":
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        return list(cv.split(y, y, groups))
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y))


def predict_scores(est, x, k):
    """Class scores of shape (n, k); probabilities where available."""
    last = getattr(est, "best_estimator_", est)
    if hasattr(last, "predict_proba"):
        return est.predict_proba(x)
    s = est.decision_function(x)
    return np.column_stack([-s, s]) if s.ndim == 1 else s


def _run_model(x, y, groups, k, model, folds, repeats, seed, unit, masks, tune):
    n = len(y)
    preds, fold_of = np.empty((repeats, n), int), np.empty((repeats, n), int)
    scores = np.full((repeats, n, k), np.nan)
    chosen = np.zeros((repeats * folds, x.shape[1]), bool)
    inner = groups if unit == "group" else np.arange(n)
    for r in range(repeats):
        for f, (tr, te) in enumerate(_splits(y, groups, folds, seed + r, unit)):
            chosen_now = None if masks is None else masks[r, f]
            est, keep = fit_model(model, x[tr], y[tr], inner[tr], seed + r, chosen_now, tune)
            preds[r, te] = est.predict(x[te][:, keep])
            scores[r, te] = predict_scores(est, x[te][:, keep], k)
            fold_of[r, te] = f
            chosen[r * folds + f] = keep
    return preds, fold_of, scores, chosen.mean(axis=0)


def _auc_draws(y, fold_of, scores, k, weights):
    """Mean over folds and repeats of the within-fold AUC, for every draw."""
    if k > 2:
        values = []
        for r, folds in enumerate(fold_of):
            for f in np.unique(folds):
                te = folds == f
                s = scores[r, te]
                if len(np.unique(y[te])) == k and np.allclose(s.sum(1), 1):
                    values.append(roc_auc_score(y[te], s, multi_class="ovr", labels=np.arange(k)))
        return np.array([np.mean(values)]) if values else np.array([np.nan])
    out = []
    for r, folds in enumerate(fold_of):
        for f in np.unique(folds):
            te = folds == f
            out.append(weighted_auc(y[te], scores[r, te, 1], weights[:, te]))
    out = np.array(out)
    ok = np.isfinite(out)
    return _divide(np.where(ok, out, 0).sum(0), ok.sum(0))


def corrected_interval(values, center, folds, level=0.95):
    """Corrected resampled t-interval (Nadeau & Bengio 2003).

    values : one number per fold of repeated k-fold cross-validation. Training
        sets overlap, so the variance of the mean is (1/n + n_test/n_train) s^2
        rather than s^2/n. See VALIDATION_REPORT.md for simulated coverage.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    half = student_t.ppf((1 + level) / 2, len(v) - 1)
    half *= np.sqrt(1 / len(v) + 1 / (folds - 1)) * v.std(ddof=1)
    return center - half, center + half


def fold_metrics(y, preds, fold_of, scores, k):
    """Every metric on every test fold, as arrays of repeats x folds values."""
    cms, aucs = [], []
    for r, folds in enumerate(fold_of):
        for f in np.unique(folds):
            te = folds == f
            cms.append(confusion_matrix(y[te], preds[r, te], labels=np.arange(k)))
            auc = np.nan
            if len(np.unique(y[te])) == k:
                if k == 2:
                    auc = weighted_auc(y[te], scores[r, te, 1], np.ones((1, te.sum())))[0]
                elif np.allclose(scores[r, te].sum(1), 1):
                    auc = roc_auc_score(
                        y[te], scores[r, te], multi_class="ovr", labels=np.arange(k)
                    )
            aucs.append(auc)
    return confusion_metrics(np.stack(cms)) | {"auc": np.array(aucs)}


def group_draws(n_groups, bootstrap, seed):
    return np.random.default_rng(seed).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=bootstrap
    )


# Used as positive class when none is given, so that sensitivity refers to disease.
DISEASE = ("glioma", "melanoma", "malignant")


def encode_labels(labels, positive=None):
    if labels.isna().any():
        raise ValueError(f"{int(labels.isna().sum())} labels are missing")
    labels = labels.astype(str)
    classes = sorted(labels.unique())
    if len(classes) < 2:
        raise ValueError("at least two classes are needed")
    if positive is None and len(classes) == 2:
        known = [c for c in classes if c.lower() in DISEASE]
        positive = known[0] if len(known) == 1 else None
    if positive is not None:
        if positive not in classes:
            raise ValueError(f"positive class '{positive}' not in {classes}")
        classes = [c for c in classes if c != positive] + [positive]
    return labels.map({c: i for i, c in enumerate(classes)}).to_numpy(), classes


def resolve_sets(df, sets=None):
    """Columns of every feature set that is complete in the table."""
    columns = {}
    for name, fams in dict(FEATURE_SETS if sets is None else sets).items():
        cols = [c for c in df if "." in c and c.split(".")[0] in fams]
        if {c.split(".")[0] for c in cols} == set(fams):
            columns[name] = cols
    if not columns:
        raise ValueError("no feature set matches the columns of the table")
    return columns


def evaluate(
    features,
    label="label",
    group="group",
    sets=None,
    models=MODELS,
    positive=None,
    folds=5,
    repeats=5,
    bootstrap=1000,
    seed=0,
    split_unit="group",
    n_jobs=1,
    selection=None,
    tune=False,
    details=False,
):
    """Cross-validate every feature set with every model.

    Returns ``(summary, predictions, classes)``. ``<metric>_lo/_hi`` are corrected
    resampled t-intervals over folds; ``<metric>_boot_lo/_boot_hi`` resample whole
    groups with the predictions fixed and are narrower. With ``details`` a fourth
    value holds fold-wise metrics and selection frequencies.
    """
    if split_unit not in ("group", "image"):
        raise ValueError("split_unit must be 'group' or 'image'")
    if group not in features or label not in features:
        raise ValueError(f"the table needs the columns '{label}' and '{group}'")
    df = in_id_order(features)
    if df[group].isna().any():
        raise ValueError(f"{int(df[group].isna().sum())} group values are missing")
    if "id" in df and df["id"].duplicated().any():
        raise ValueError("ids are not unique")
    y, classes = encode_labels(df[label], positive)
    k = len(classes)
    gcode, gnames = pd.factorize(df[group].astype(str))
    unit = gcode if split_unit == "group" else np.arange(len(y))
    smallest = min(len(np.unique(unit[y == c])) for c in range(k))
    if smallest < folds:
        raise ValueError(
            f"the smallest class has {smallest} independent {split_unit}s, "
            f"fewer than the {folds} folds requested; lower 'folds' or add data"
        )
    columns = resolve_sets(df, sets)
    jobs = [(s, m) for s in columns for m in models]
    masks = dict.fromkeys(columns)
    if selection:
        # One selection per training fold, shared by all models.
        inner = gcode if split_unit == "group" else np.arange(len(y))
        tasks = [
            (s, r, f, tr)
            for s in columns
            for r in range(repeats)
            for f, (tr, _) in enumerate(_splits(y, gcode, folds, seed + r, split_unit))
        ]
        found = Parallel(n_jobs=n_jobs)(
            delayed(choose_features)(
                matrix(df, columns[s])[tr], y[tr], inner[tr], seed + r, selection
            )
            for s, r, f, tr in tasks
        )
        for (s, r, f, _), mask in zip(tasks, found):
            if masks[s] is None:
                masks[s] = np.zeros((repeats, folds, len(mask)), bool)
            masks[s][r, f] = mask
    results = Parallel(n_jobs=n_jobs)(
        delayed(_run_model)(
            matrix(df, columns[s]),
            y,
            gcode,
            k,
            m,
            folds,
            repeats,
            seed,
            split_unit,
            masks[s],
            tune,
        )
        for s, m in jobs
    )
    draws = group_draws(len(gnames), bootstrap, seed)
    rows, preds_out, per_fold, freq = [], [], {}, []
    for (s, m), (preds, fold_of, scores, chosen) in zip(jobs, results):
        cms = np.stack([confusion_matrix(y, p, labels=np.arange(k)) for p in preds])
        point = {n: v.mean() for n, v in confusion_metrics(cms).items()}
        per_group = np.zeros((len(gnames), k, k))
        for p in preds:
            np.add.at(per_group, (gcode, y, p), 1)
        boot = confusion_metrics(np.tensordot(draws, per_group, axes=1))
        point["auc"] = _auc_draws(y, fold_of, scores, k, np.ones((1, len(y))))[0]
        if k == 2:
            boot["auc"] = _auc_draws(y, fold_of, scores, k, draws[:, gcode])
        per_fold[s, m] = fold_metrics(y, preds, fold_of, scores, k)
        row = {"features": s, "model": m, "n_features": len(columns[s])}
        for name in METRICS:
            row[name] = point[name]
            ci = corrected_interval(per_fold[s, m][name], point[name], folds)
            row[f"{name}_lo"], row[f"{name}_hi"] = np.clip(ci, 0, 1)
            draws_ok = name in boot and np.isfinite(boot[name]).any()
            ci = np.nanpercentile(boot[name], [2.5, 97.5]) if draws_ok else (np.nan, np.nan)
            row[f"{name}_boot_lo"], row[f"{name}_boot_hi"] = ci
        rows.append(row)
        if selection:
            freq += [
                {"features": s, "model": m, "feature": c, "selected": f}
                for c, f in zip(columns[s], chosen)
            ]
        for r in range(repeats):
            preds_out.append(
                pd.DataFrame(
                    {
                        "features": s,
                        "model": m,
                        "repeat": r,
                        "fold": fold_of[r],
                        "id": df["id"] if "id" in df else df.index,
                        "group": df[group],
                        "true": [classes[i] for i in y],
                        "predicted": [classes[i] for i in preds[r]],
                        "score": scores[r, :, 1] if k == 2 else np.nan,
                    }
                )
            )
    out = pd.DataFrame(rows), pd.concat(preds_out, ignore_index=True), classes
    if not details:
        return out
    return *out, {"folds": per_fold, "selection": pd.DataFrame(freq)}


def paired_differences(summary, per_fold, pairs, folds, metrics=("balanced_accuracy", "auc")):
    """Fold-wise differences between feature sets for the same model."""
    s = summary.set_index(["features", "model"])
    rows = []
    for a, b in pairs:
        for m in summary["model"].unique():
            if (a, m) not in per_fold or (b, m) not in per_fold:
                continue
            for metric in metrics:
                diff = s.loc[(a, m), metric] - s.loc[(b, m), metric]
                d = per_fold[a, m][metric] - per_fold[b, m][metric]
                lo, hi = corrected_interval(d, diff, folds)
                rows.append(
                    {
                        "set_a": a,
                        "set_b": b,
                        "model": m,
                        "metric": metric,
                        "difference": diff,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def _normal_id(v):
    """Identifier without case, extension or the ISIC 2019 "_downsampled" suffix."""
    v = re.sub(r"\.(jpe?g|png|bmp|tiff?|mat|dcm|npy|0)$", "", str(v).strip().casefold())
    return v.removesuffix("_downsampled")


def check_independent(train, test):
    """Refuse tables that share images, patients or extraction settings."""
    names = [{_normal_id(v) for c in ("id", "group") for v in t[c]} for t in (train, test)]
    shared = names[0] & names[1]
    if shared:
        raise ValueError(
            f"{len(shared)} ids or groups occur in both tables, e.g. {min(shared)!r}; "
            "external data must be independent"
        )
    if "pixel_hash" in train and "pixel_hash" in test:
        n = len(set(train["pixel_hash"]) & set(test["pixel_hash"]))
        if n:
            raise ValueError(f"{n} identical images occur in both tables under different ids")
    cols = [c for c in train if "." in c and c in test]
    if cols:
        rows = [set(map(tuple, matrix(t, cols).round(6))) for t in (train, test)]
        n = len({r for r in rows[0] & rows[1] if not np.isnan(r).all()})
        if n:
            raise ValueError(f"{n} rows with identical features occur in both tables")
    if "extraction" in train and "extraction" in test:
        if set(train["extraction"]) != set(test["extraction"]):
            raise ValueError(
                "the tables were extracted with different settings (mode, variant, segmentation, "
                "feature options or version); extract both with the same configuration"
            )
    else:
        warnings.warn("extraction settings of the tables cannot be compared", stacklevel=3)


def external_validation(
    train,
    test,
    sets=None,
    models=MODELS,
    positive=None,
    bootstrap=1000,
    seed=0,
    selection=None,
    tune=False,
):
    """Fit on one table, test once on another. Refuses shared groups or ids."""
    classes = encode_labels(train["label"], positive)[1]
    extra = set(test["label"].astype(str)) - set(classes)
    if extra:
        raise ValueError(f"test labels not present in training: {sorted(extra)}")
    check_independent(train, test)
    train, test = in_id_order(train), in_id_order(test)
    y = encode_labels(train["label"], positive)[0]
    yt = test["label"].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
    k = len(classes)
    if len(np.unique(yt)) < k:
        raise ValueError("the test table must contain every class")
    g = pd.factorize(train["group"].astype(str))[0]
    gt, names = pd.factorize(test["group"].astype(str))
    draws = group_draws(len(names), bootstrap, seed)[:, gt]
    a, b = resolve_sets(train, sets), resolve_sets(test, sets)
    rows, preds = [], []
    for s, m in product([s for s in a if s in b], models):
        if set(a[s]) != set(b[s]):
            raise ValueError(f"feature set '{s}' has different columns in the two tables")
        est, keep = fit_model(m, matrix(train, a[s]), y, g, seed, selection, tune)
        x = matrix(test, a[s])[:, keep]
        p, sc = est.predict(x), predict_scores(est, x, k)
        onehot = np.zeros((len(yt), k, k))
        onehot[np.arange(len(yt)), yt, p] = 1
        point = confusion_metrics(onehot.sum(0))
        boot = confusion_metrics(np.tensordot(draws, onehot, axes=1))
        if k == 2:
            point["auc"] = weighted_auc(yt, sc[:, 1], np.ones((1, len(yt))))[0]
            boot["auc"] = weighted_auc(yt, sc[:, 1], draws)
        row = {"features": s, "model": m, "n_features": len(keep), "n_selected": int(keep.sum())}
        for name, v in point.items():
            row[name] = float(v)
            row[f"{name}_lo"], row[f"{name}_hi"] = np.nanpercentile(boot[name], [2.5, 97.5])
        rows.append(row)
        preds.append(
            pd.DataFrame(
                {
                    "features": s,
                    "model": m,
                    "id": test["id"].to_numpy(),
                    "group": test["group"].to_numpy(),
                    "true": [classes[i] for i in yt],
                    "predicted": [classes[i] for i in p],
                    "score": sc[:, 1] if k == 2 else np.nan,
                }
            )
        )
    if not rows:
        raise ValueError("the two tables share no complete feature set")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), classes


def univariate_auc(features, classes, label="label"):
    """AUC of each feature alone, for description only (not cross-validated)."""
    y = features[label].astype(str)
    if len(classes) != 2:
        return pd.DataFrame(columns=["feature", "auc", "missing"])
    rows = []
    for c in [c for c in features if "." in c]:
        v = features[c].astype(float).replace([np.inf, -np.inf], np.nan)
        ok = v.notna()
        t = y[ok] == classes[1]
        a = roc_auc_score(t, v[ok]) if t.nunique() == 2 else np.nan
        rows.append({"feature": c, "auc": a, "missing": float(1 - ok.mean())})
    df = pd.DataFrame(rows)
    order = (df["auc"] - 0.5).abs().sort_values(ascending=False, kind="stable").index
    return df.loc[order].reset_index(drop=True)
