"""Wrapper feature selection with GA, PSO, WWO and NSGA-II (2023 paper, section 2.4).

Every function receives training data only. Whether that is the whole dataset
(the published protocol) or one training fold (the leakage-safe protocol) is
decided by the caller.
"""

import inspect
import zlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METHODS = ("nsga2", "ga", "pso", "wwo")


@dataclass
class SelectionResult:
    mask: np.ndarray
    cost: float  # error without any penalty on the number of features
    front: list = field(default_factory=list)  # (n_features, error, mask)
    history: list = field(default_factory=list)
    evaluations: int = 0


class NetworkError:
    """Mean squared error of a small Levenberg-Marquardt network.

    0.8 x training error + 0.2 x held-out error, hidden layer of 10. The paper
    does not define its objective; this form is an assumption.
    """

    def __init__(self, x, y, seed, groups=None, hidden=(10,), epochs=50):
        self.x, self.y, self.seed = x, y, seed
        self.hidden, self.epochs = hidden, epochs
        rng = np.random.default_rng([seed, 1])
        groups = np.arange(len(y)) if groups is None else np.asarray(groups)
        # About 15% of each class, by whole groups.
        test = np.zeros(len(y), bool)
        for c in np.unique(y):
            want = max(1, int(round(0.15 * (y == c).sum())))
            for g in rng.permutation(np.unique(groups[y == c]))[:-1]:
                if test[y == c].sum() >= want:
                    break
                test |= groups == g
        if not test.any() or len(np.unique(y[~test])) < len(np.unique(y)):
            raise ValueError("too few groups for feature selection")
        self.test = test

    def __call__(self, mask):
        from .networks import LMNetwork

        x = self.x[:, mask]
        tr, te = ~self.test, self.test
        if (np.ptp(x[tr], axis=0) == 0).all():
            return 1.0
        # The network seed depends on the subset, so a cost is a fixed number.
        seed = [self.seed, zlib.crc32(np.packbits(mask).tobytes())]
        net = LMNetwork("patternnet", self.hidden, self.epochs, validation=True, random_state=seed)
        net.fit(x[tr], self.y[tr])
        out = (net.decision_function(x) + 1) / 2
        t = (self.y == net.classes_[1]).astype(float)
        e = (out - t) ** 2
        return float(0.8 * e[tr].mean() + 0.2 * e[te].mean())


class CrossValidatedError:
    """1 - balanced accuracy from an inner, group-aware cross-validation."""

    def __init__(self, x, y, seed, groups=None, model="knn", folds=3):
        self.x, self.y = x, y
        groups = np.arange(len(y)) if groups is None else groups
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        self.splits = list(cv.split(x, y, groups))
        self.model = model

    def __call__(self, mask):
        x, scores = self.x[:, mask], []
        for tr, te in self.splits:
            m = (
                KNeighborsClassifier(5)
                if self.model == "knn"
                else LogisticRegression(class_weight="balanced", max_iter=1000)
            )
            m = make_pipeline(StandardScaler(), m).fit(x[tr], self.y[tr])
            scores.append(balanced_accuracy_score(self.y[te], m.predict(x[te])))
        return float(1 - np.mean(scores))


class _Cached:
    def __init__(self, f):
        self.f, self.store = f, {}

    def __call__(self, mask):
        k = mask.tobytes()
        if k not in self.store:
            self.store[k] = self.f(mask)
        return self.store[k]


def _round(x):
    return int(np.floor(x + 0.5))  # MATLAB rounds halves up


def _repair(mask, rng):
    if not mask.any():
        mask[rng.integers(len(mask))] = True
    return mask


def _crossover(a, b, rng):
    kind, n = rng.integers(3), len(a)
    if kind == 2 or n < 3:
        take = rng.random(n) < 0.5
    else:
        cut = np.sort(rng.choice(np.arange(1, n), size=1 + kind, replace=False))
        take = np.arange(n) < cut[0]
        if kind == 1:
            take |= np.arange(n) >= cut[1]
    return np.where(take, a, b), np.where(take, b, a)


def _mutate(a, rate, rng):
    a = a.copy()
    k = max(1, int(np.ceil(rate * len(a))))
    flip = rng.choice(len(a), size=k, replace=False)
    a[flip] = ~a[flip]
    return a


# --- NSGA-II ---------------------------------------------------------------


def non_dominated_sort(costs):
    """Rank of each row (0 = Pareto front) for minimisation (Deb et al. 2002)."""
    c = np.asarray(costs, dtype=float)
    dom = (c[:, None] <= c[None]).all(-1) & (c[:, None] < c[None]).any(-1)
    counts = dom.sum(axis=0)
    rank = np.full(len(c), -1)
    level = 0
    while (rank < 0).any():
        front = (counts == 0) & (rank < 0)
        rank[front] = level
        counts = counts - dom[front].sum(axis=0)
        level += 1
    return rank


def crowding_distance(costs, rank):
    c = np.asarray(costs, dtype=float)
    d = np.zeros(len(c))
    for r in np.unique(rank):
        idx = np.flatnonzero(rank == r)
        for k in range(c.shape[1]):
            o = idx[np.argsort(c[idx, k], kind="stable")]
            span = c[o[-1], k] - c[o[0], k]
            d[o[0]] = d[o[-1]] = np.inf
            if span > 0 and len(o) > 2:
                d[o[1:-1]] += (c[o[2:], k] - c[o[:-2], k]) / span
    return d


def nsga2(
    error,
    n,
    seed=0,
    pop_size=30,
    iterations=20,
    crossover=0.7,
    mutation=0.4,
    mutation_rate=0.1,
):
    """NSGA-II over (number of features, error). Table 3 values are the
    defaults; the mutation percentage is missing there and 0.4 is assumed."""
    rng = np.random.default_rng([seed, 2])
    f = _Cached(error)

    def cost(p):
        return np.array([[m.sum(), f(m)] for m in p], dtype=float)

    pop = np.array([_repair(rng.random(n) < 0.5, rng) for _ in range(pop_size)])
    c = cost(pop)
    rank = non_dominated_sort(c)
    crowd = crowding_distance(c, rank)
    history = [float(c[:, 1].min())]

    def tournament():
        a, b = rng.integers(len(pop), size=2)
        if rank[a] != rank[b]:
            return a if rank[a] < rank[b] else b
        return a if crowd[a] >= crowd[b] else b

    for _ in range(iterations):
        kids = []
        for _ in range(_round(crossover * pop_size / 2)):
            kids += _crossover(pop[tournament()], pop[tournament()], rng)
        for _ in range(_round(mutation * pop_size)):
            kids.append(_mutate(pop[rng.integers(len(pop))], mutation_rate, rng))
        kids = np.array([_repair(k, rng) for k in kids])
        merged = np.vstack([pop, kids])
        merged = merged[np.sort(np.unique(merged, axis=0, return_index=True)[1])]
        if len(merged) < pop_size:  # tiny search spaces
            merged = np.vstack([merged, pop[: pop_size - len(merged)]])
        mc = cost(merged)
        r = non_dominated_sort(mc)
        d = crowding_distance(mc, r)
        keep = np.lexsort((-d, r))[:pop_size]
        pop, c = merged[keep], mc[keep]
        rank = non_dominated_sort(c)
        crowd = crowding_distance(c, rank)
        history.append(float(c[:, 1].min()))
    front = {}
    for i in np.flatnonzero(rank == 0):
        front.setdefault(int(c[i, 0]), (int(c[i, 0]), float(c[i, 1]), pop[i].copy()))
    return [front[k] for k in sorted(front)], history, len(f.store)


def pick_from_front(front, n_features=None, tolerance=0.05):
    """The solution with ``n_features`` (or the closest smaller size), or the
    smallest one whose error is within ``tolerance`` of the front's range."""
    if n_features is not None:
        le = [s for s in front if s[0] <= n_features]
        return le[-1] if le else front[0]
    e = np.array([s[1] for s in front])
    return front[int(np.flatnonzero(e <= e.min() + tolerance * (e.max() - e.min()))[0])]


# --- single-objective methods -----------------------------------------------


def _penalised(error, n, beta=0.5):
    """error x (1 + beta x fraction of features used); assumed, not published."""
    f = _Cached(error)
    return (lambda m: f(m) * (1 + beta * m.sum() / n)), f


def ga(error, n, seed=0, pop_size=20, iterations=20, pc=0.8, pm=0.3, mu=0.02, pressure=8):
    rng = np.random.default_rng([seed, 3])
    cost, f = _penalised(error, n)
    pop = np.array([_repair(rng.random(n) < 0.5, rng) for _ in range(pop_size)])
    c = np.array([cost(m) for m in pop])
    order = np.argsort(c, kind="stable")
    pop, c, history = pop[order], c[order], [float(c.min())]
    for _ in range(iterations):
        p = np.exp(-pressure * c / max(c.max(), 1e-300))
        p /= p.sum()
        kids = []
        for _ in range(_round(pc * pop_size / 2)):
            i, j = rng.choice(pop_size, size=2, p=p)
            kids += _crossover(pop[i], pop[j], rng)
        for _ in range(_round(pm * pop_size)):
            kids.append(_mutate(pop[rng.integers(pop_size)], mu, rng))
        kids = np.array([_repair(k, rng) for k in kids])
        pop = np.vstack([pop, kids])
        c = np.concatenate([c, [cost(m) for m in kids]])
        order = np.argsort(c, kind="stable")[:pop_size]
        pop, c = pop[order], c[order]
        history.append(float(c[0]))
    return pop[0], history, len(f.store)


def pso(error, n, seed=0, pop_size=20, iterations=20, w=1.0, damp=0.99, c1=2.0, c2=2.0):
    rng = np.random.default_rng([seed, 4])
    cost, f = _penalised(error, n)

    def decode(v):
        m = v >= 0.5
        if not m.any():
            m[v.argmax()] = True
        return m

    x = rng.random((pop_size, n))
    v, vmax = np.zeros_like(x), 0.1
    c = np.array([cost(decode(p)) for p in x])
    best, best_c = x.copy(), c.copy()
    g = int(c.argmin())
    top, top_c = x[g].copy(), float(c[g])
    history = [top_c]
    for _ in range(iterations):
        for i in range(pop_size):
            v[i] = (
                w * v[i] + c1 * rng.random(n) * (best[i] - x[i]) + c2 * rng.random(n) * (top - x[i])
            )
            v[i] = np.clip(v[i], -vmax, vmax)
            x[i] = x[i] + v[i]
            v[i] = np.where((x[i] < 0) | (x[i] > 1), -v[i], v[i])
            x[i] = np.clip(x[i], 0, 1)
            ci = cost(decode(x[i]))
            if ci < best_c[i]:
                best[i], best_c[i] = x[i], ci
                if ci < top_c:
                    top, top_c = x[i].copy(), ci
        w *= damp
        history.append(top_c)
    return decode(top), history, len(f.store)


def wwo(
    error,
    n,
    seed=0,
    pop_size=20,
    iterations=20,
    wavelength=0.5,
    h_max=6,
    alpha=1.0026,
    beta=(0.01, 0.25),
):
    """Water wave optimisation (Zheng 2015) on [0, 1]^n, thresholded at 0.5.

    Population size and iterations are not published; those of GA/PSO are used.
    """
    rng = np.random.default_rng([seed, 5])
    cost, f = _penalised(error, n)

    def value(v):
        m = v >= 0.5
        if not m.any():
            m[v.argmax()] = True
        return cost(m), m

    x = rng.random((pop_size, n))
    c = np.array([value(p)[0] for p in x])
    h, lam = np.full(pop_size, h_max), np.full(pop_size, float(wavelength))
    g = int(c.argmin())
    top, top_c = x[g].copy(), float(c[g])
    history = [top_c]
    for t in range(iterations):
        b = beta[1] - (beta[1] - beta[0]) * t / max(iterations - 1, 1)
        for i in range(pop_size):
            new = x[i] + rng.uniform(-1, 1, n) * lam[i]  # propagation
            out = (new < 0) | (new > 1)
            new[out] = rng.random(out.sum())
            cn = value(new)[0]
            if cn < c[i]:
                x[i], c[i], h[i] = new, cn, h_max
                if cn < top_c:
                    top, top_c = new.copy(), cn
                    # Breaking: solitary waves, one changed dimension each.
                    k = rng.integers(1, min(12, max(1, n // 2)) + 1)
                    crest = top.copy()
                    for d in rng.choice(n, size=k, replace=False):
                        w = crest.copy()
                        w[d] = np.clip(w[d] + rng.normal() * b, 0, 1)
                        cw = value(w)[0]
                        if cw < top_c:
                            top, top_c = w, cw
                            x[i], c[i] = w.copy(), cw
            else:
                h[i] -= 1
                if h[i] == 0:  # refraction
                    old = max(c[i], 1e-300)
                    new = np.clip(rng.normal((top + x[i]) / 2, np.abs(top - x[i]) / 2), 0, 1)
                    x[i], c[i], h[i] = new, value(new)[0], h_max
                    lam[i] = min(lam[i] * c[i] / old, 1.0)
                    if c[i] < top_c:
                        top, top_c = x[i].copy(), float(c[i])
        eps, lo, hi = 1e-12, c.min(), c.max()
        lam *= alpha ** (-(hi - c + eps) / (hi - lo + eps))
        history.append(top_c)
    return value(top)[1], history, len(f.store)


def check_options(method="nsga2", objective="network", n_features=None, **params):
    """Raise ValueError for options that the method would not use."""
    if method not in METHODS:
        raise ValueError(f"unknown selection method '{method}'; choose from {METHODS}")
    if objective not in ("network", "knn", "logistic"):
        raise ValueError(f"unknown objective '{objective}'")
    if n_features is not None and method != "nsga2":
        raise ValueError(f"'{method}' chooses the number of features itself; remove n_features")
    allowed = set(inspect.signature(globals()[method]).parameters) - {"error", "n", "seed"}
    if set(params) - allowed:
        raise ValueError(
            f"unknown selection options {sorted(set(params) - allowed)}; allowed: {sorted(allowed)}"
        )


def select_features(
    x, y, method="nsga2", objective="network", seed=0, groups=None, n_features=None, **params
):
    """Choose columns of ``x``. NaNs must have been imputed already."""
    check_options(method=method, objective=objective, n_features=n_features, **params)
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    n = x.shape[1]
    if objective == "network":
        error = NetworkError(x, y, seed, groups)
    elif objective in ("knn", "logistic"):
        error = CrossValidatedError(x, y, seed, groups, objective)
    else:
        raise ValueError(f"unknown objective '{objective}'")
    if method == "nsga2":
        front, history, evals = nsga2(error, n, seed, **params)
        _, e, mask = pick_from_front(front, n_features)
        return SelectionResult(mask, e, front, history, evals)
    mask, history, evals = {"ga": ga, "pso": pso, "wwo": wwo}[method](error, n, seed, **params)
    return SelectionResult(mask, error(mask), [], history, evals)
