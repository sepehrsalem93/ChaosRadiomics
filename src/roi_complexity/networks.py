"""MATLAB-style shallow networks trained with Levenberg-Marquardt, and
MATLAB-style SVM and k-NN wrappers.

``feedforwardnet``, ``fitnet`` and ``patternnet`` with ``trainlm`` have no
scikit-learn counterpart, so they are implemented here from their published
algorithm and the settings in ``NN_Run.m``. MATLAB's random stream and some
internals are not reproducible outside MATLAB; see METHODOLOGY_AUDIT.md.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted


def _minmax_fit(x):
    lo, hi = x.min(axis=0), x.max(axis=0)
    keep = hi > lo  # removeconstantrows
    return lo, np.where(keep, hi - lo, 1.0), keep


def _nguyen_widrow(n_in, n_out, rng):
    """Nguyen-Widrow initialisation for inputs in [-1, 1] and tansig units."""
    beta = 0.7 * n_out ** (1 / n_in)
    w = rng.uniform(-1, 1, (n_out, n_in))
    w *= beta / np.linalg.norm(w, axis=1, keepdims=True)
    b = beta * np.linspace(-1, 1, n_out) * np.sign(w[:, 0]) if n_out > 1 else np.zeros(1)
    return w, b


class LMNetwork(ClassifierMixin, BaseEstimator):
    """Two-class network trained with Levenberg-Marquardt on squared error.

    kind : "feedforwardnet", "fitnet" (identical architectures: tansig hidden
        layers, linear output) or "patternnet" (sigmoid output).
    validation : False trains on all rows. NN_Run.m asks for a 70/15/15 split but
        sets ``divideMode = 'time'``; a plain matrix has one time step, so
        nothing is held out. Fig. 10 of the 2023 paper agrees (only a training
        curve, reaching 5e-32). True holds out 15% for early stopping.
    """

    def __init__(
        self,
        kind="patternnet",
        hidden=(15, 19),
        epochs=200,
        max_fail=6,
        min_grad=1e-16,
        validation=False,
        random_state=0,
    ):
        self.kind = kind
        self.hidden = hidden
        self.epochs = epochs
        self.max_fail = max_fail
        self.min_grad = min_grad
        self.validation = validation
        self.random_state = random_state

    def _forward(self, theta, x):
        acts, i = [x], 0
        sizes = self._sizes
        for k in range(len(sizes) - 1):
            n_in, n_out = sizes[k], sizes[k + 1]
            w = theta[i : i + n_in * n_out].reshape(n_out, n_in)
            i += n_in * n_out
            z = acts[-1] @ w.T + theta[i : i + n_out]
            i += n_out
            if k < len(sizes) - 2:
                z = np.tanh(z)
            elif self.kind == "patternnet":
                z = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            acts.append(z)
        return acts

    def _jacobian(self, theta, acts):
        """d output / d theta, one row per sample."""
        out = acts[-1]
        delta = out * (1 - out) if self.kind == "patternnet" else np.ones_like(out)
        blocks, i = [], len(theta)
        sizes = self._sizes
        for k in range(len(sizes) - 2, -1, -1):
            n_in, n_out = sizes[k], sizes[k + 1]
            i -= n_out + n_in * n_out
            blocks.append(delta)
            blocks.append((delta[:, :, None] * acts[k][:, None, :]).reshape(len(out), -1))
            if k:
                w = theta[i : i + n_in * n_out].reshape(n_out, n_in)
                delta = (delta @ w) * (1 - acts[k] ** 2)
        return np.hstack(blocks[::-1])

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        self.classes_, code = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("the published networks are defined for two classes only")
        if self.kind not in ("patternnet", "feedforwardnet", "fitnet"):
            raise ValueError(f"unknown network kind '{self.kind}'")
        rng = np.random.default_rng(self.random_state)
        # Logistic output for patternnet, mapminmax targets otherwise.
        t = code.astype(float) if self.kind == "patternnet" else 2.0 * code - 1
        self._lo, self._range, self._keep = _minmax_fit(x)
        if not self._keep.any():
            self._keep[0] = True  # nothing to learn from; only the bias is fitted
        x = self._scale(x)
        n = len(x)
        train, val = np.arange(n), None
        if self.validation:
            order = rng.permutation(n)
            n_val = n_test = int(round(0.15 * n))
            if n_val and n - n_val - n_test > 1:
                val, train = order[:n_val], order[n_val + n_test :]
        self._sizes = (x.shape[1], *self.hidden, 1)
        parts = []
        for a, b in zip(self._sizes[:-2], self._sizes[1:-1]):
            w, bias = _nguyen_widrow(a, b, rng)
            parts += [w.ravel(), bias]
        parts += [rng.uniform(-1, 1, self._sizes[-2]), rng.uniform(-1, 1, 1)]
        theta = np.concatenate(parts)
        xt, tt = x[train], t[train]

        def mse(th, idx):
            return float(np.mean((self._forward(th, x[idx])[-1][:, 0] - t[idx]) ** 2))

        mu, fails = 1e-3, 0
        perf = mse(theta, train)
        best, best_val = theta, mse(theta, val) if val is not None else np.inf
        history = [perf]
        for _ in range(self.epochs):
            acts = self._forward(theta, xt)
            e = acts[-1][:, 0] - tt
            j = self._jacobian(theta, acts)
            g = j.T @ e
            if 2 * np.linalg.norm(g) / len(e) < self.min_grad or perf == 0:
                break
            # (J'J + mu I)^-1 J'e = J'(JJ' + mu I)^-1 e; solve the smaller one.
            dual = j.shape[0] < j.shape[1]
            h = j @ j.T if dual else j.T @ j
            improved = False
            while mu <= 1e10:
                try:
                    a = h + mu * np.eye(len(h))
                    s = cho_solve(cho_factor(a, check_finite=False), e if dual else g)
                    step = j.T @ s if dual else s
                    new = theta - step
                    new_perf = mse(new, train)
                except np.linalg.LinAlgError:
                    new_perf = np.inf
                if new_perf < perf:
                    theta, perf, improved = new, new_perf, True
                    mu = max(mu * 0.1, 1e-20)
                    break
                mu *= 10
            if not improved:
                break
            history.append(perf)
            if val is not None:
                v = mse(theta, val)
                if v < best_val:
                    best, best_val, fails = theta, v, 0
                else:
                    fails += 1
                    if fails >= self.max_fail:
                        break
        self.coef_ = best if val is not None else theta
        self.history_ = np.array(history)
        self.n_features_in_ = len(self._keep)
        return self

    def _scale(self, x):
        return (2 * (x - self._lo) / self._range - 1)[:, self._keep]

    def decision_function(self, x):
        """Network output rescaled so that 0 is the boundary."""
        check_is_fitted(self, "coef_")
        out = self._forward(self.coef_, self._scale(np.asarray(x, dtype=float)))[-1][:, 0]
        return 2 * out - 1 if self.kind == "patternnet" else out

    def predict(self, x):
        # MATLAB rounds the output to a label. An output beyond the label range
        # would there create a third class; here it goes to the nearest label.
        return self.classes_[(self.decision_function(x) >= 0).astype(int)]


class _Standardize:
    def _fit_scale(self, x):
        self.mean_ = x.mean(axis=0)
        sd = x.std(axis=0, ddof=1)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        return (x - self.mean_) / self.scale_


class MatlabSVM(_Standardize, ClassifierMixin, BaseEstimator):
    """fitcsvm(..., 'Standardize', true, 'KernelFunction', 'RBF', 'KernelScale', 'auto').

    MATLAB's automatic kernel scale is an undocumented subsampling heuristic.
    The median pairwise distance is used in its place.
    """

    def __init__(self, box=1.0):
        self.box = box

    def fit(self, x, y):
        z = self._fit_scale(np.asarray(x, dtype=float))
        s = np.median(pdist(z))
        self.kernel_scale_ = s if s > 0 else 1.0
        self.svc_ = SVC(C=self.box, gamma=1 / self.kernel_scale_**2).fit(z, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, x):
        return self.svc_.decision_function((np.asarray(x, float) - self.mean_) / self.scale_)

    def predict(self, x):
        return self.svc_.predict((np.asarray(x, float) - self.mean_) / self.scale_)


class MatlabKNN(_Standardize, ClassifierMixin, BaseEstimator):
    """fitcknn(..., 'NumNeighbors', 5, 'Standardize', 1)."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, x, y):
        z = self._fit_scale(np.asarray(x, dtype=float))
        self.knn_ = KNeighborsClassifier(self.n_neighbors, algorithm="brute").fit(z, y)
        self.classes_ = self.knn_.classes_
        return self

    def predict_proba(self, x):
        return self.knn_.predict_proba((np.asarray(x, float) - self.mean_) / self.scale_)

    def predict(self, x):
        return self.knn_.predict((np.asarray(x, float) - self.mean_) / self.scale_)
