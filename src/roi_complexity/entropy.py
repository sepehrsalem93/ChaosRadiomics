"""Entropy measures for 1-D series and 2-D masked images."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _matches_1d(x, m, r, refs, n_templates, strict):
    """Count templates within r (Chebyshev) of each reference, self included."""
    out = np.zeros(len(refs), dtype=np.int64)
    for a in range(len(refs)):
        i = refs[a]
        c = 0
        for j in range(n_templates):
            ok = True
            for k in range(m):
                d = abs(x[i + k] - x[j + k])
                if d > r or (strict and d == r):
                    ok = False
                    break
            if ok:
                c += 1
        out[a] = c
    return out


def _refs(n, max_refs):
    if max_refs is None or n <= max_refs:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_refs).astype(np.int64))


def approximate_entropy(x, m=2, r=0.2, max_refs=None):
    """ApEn(m, r) of Pincus; ``r`` is a fraction of the standard deviation."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    if n < m + 10 or x.std() == 0:
        return np.nan
    tol = r * x.std(ddof=1)
    phi = []
    for mm in (m, m + 1):
        nt = n - mm + 1
        c = _matches_1d(x, mm, tol, _refs(nt, max_refs), nt, False)
        phi.append(np.log(c / nt).mean())
    return float(phi[0] - phi[1])


def sample_entropy(x, m=2, r=0.2, max_refs=None):
    """SampEn(m, r) of Richman & Moorman; NaN when no matches are found."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    if n < m + 10 or x.std() == 0:
        return np.nan
    tol = r * x.std(ddof=1)
    nt = n - m
    refs = _refs(nt, max_refs)
    b = (_matches_1d(x, m, tol, refs, nt, False) - 1).sum()
    a = (_matches_1d(x, m + 1, tol, refs, nt, False) - 1).sum()
    return float(np.log(b / a)) if a > 0 and b > 0 else np.nan


def permutation_entropy(x, order=3, delay=1, normalize=True):
    """Bandt-Pompe permutation entropy (0 = regular, 1 = random if normalised)."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x) - (order - 1) * delay
    if n < 2:
        return np.nan
    emb = np.column_stack([x[i * delay : i * delay + n] for i in range(order)])
    ranks = np.argsort(emb, axis=1, kind="stable")
    codes = ranks @ (order ** np.arange(order))
    p = np.unique(codes, return_counts=True)[1] / n
    h = float(-(p * np.log(p)).sum()) + 0.0
    return h / math.log(math.factorial(order)) if normalize else h


@njit(cache=True)
def _matches_2d(img, rows, cols, refs, m, r):
    b = 0
    a = 0
    n = len(rows)
    for q in range(len(refs)):
        i = refs[q]
        for j in range(n):
            if i == j:
                continue
            ok = True
            for u in range(m):
                for v in range(m):
                    if abs(img[rows[i] + u, cols[i] + v] - img[rows[j] + u, cols[j] + v]) > r:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue
            b += 1
            for u in range(m + 1):
                if (
                    abs(img[rows[i] + u, cols[i] + m] - img[rows[j] + u, cols[j] + m]) > r
                    or abs(img[rows[i] + m, cols[i] + u] - img[rows[j] + m, cols[j] + u]) > r
                ):
                    ok = False
                    break
            if ok:
                a += 1
    return b, a


def sample_entropy_2d(image, mask=None, m=2, r=0.2, max_refs=1500):
    """Two-dimensional sample entropy (Silva et al.) restricted to a mask.

    Compares m x m and (m+1) x (m+1) patches directly, so no scan order is
    imposed on the pixels.
    """
    img = np.asarray(image, dtype=float)
    k = np.ones(img.shape, bool) if mask is None else np.asarray(mask, bool)
    if min(img.shape) <= m or k.sum() < 25 or img[k].std() == 0:
        return np.nan
    win = np.lib.stride_tricks.sliding_window_view(k, (m + 1, m + 1)).all(axis=(2, 3))
    rows, cols = np.nonzero(win)
    if len(rows) < 10:
        return np.nan
    refs = _refs(len(rows), max_refs)
    b, a = _matches_2d(img, rows, cols, refs, m, r * img[k].std(ddof=1))
    return float(np.log(b / a)) if a > 0 and b > 0 else np.nan
