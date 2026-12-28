"""Literal port of the original MATLAB feature code.

Kept so the published pipeline can be compared with the corrected one. The
behaviour is reproduced on purpose, including the parts that the corrected
modules change (see "Differences from the MATLAB code" in the README).
Do not use these features for new work.
"""

import numpy as np
import pywt
from numba import njit
from scipy.stats import kurtosis, skew
from skimage.measure import label

from .entropy import _matches_1d


def _unit_pairs(x, tol, strict):
    """Exact neighbour counts for template lengths 1 and 2 from a 2-D histogram.

    Same numbers as the pairwise loop, but linear in the series length, so
    lesions with 10^5 pixels are feasible. None if there are too many distinct
    values (then the loop is used).
    """
    u, code = np.unique(x, return_inverse=True)
    if len(u) > 4096 or len(x) < 2000:
        return None
    # Tolerance test on the actual differences, to round exactly like the loop.
    inside = np.abs(u[:, None] - u[None])
    inside = inside < tol if strict else inside <= tol
    lo = inside.argmax(axis=1)
    hi = lo + inside.sum(axis=1)
    c1 = np.concatenate([[0], np.cumsum(np.bincount(code, minlength=len(u)))])
    one = (c1[hi] - c1[lo])[code]
    h = np.zeros((len(u) + 1, len(u) + 1), dtype=np.int64)
    np.add.at(h, (code[:-1] + 1, code[1:] + 1), 1)
    h = h.cumsum(0).cumsum(1)
    a, b = code[:-1], code[1:]
    two = h[hi[a], hi[b]] - h[lo[a], hi[b]] - h[hi[a], lo[b]] + h[lo[a], lo[b]]
    return one, two


def higuchi(x, kmax=4):
    n = len(x)
    lengths = []
    for k in range(1, kmax + 1):
        lm = [
            np.abs(np.diff(x[m::k])).sum() * (n - 1) / (((n - 1 - m) // k) * k) / k
            for m in range(k)
        ]
        lengths.append(np.mean(lm))
    ks = np.arange(1, kmax + 1)
    return float(np.polyfit(np.log(1 / ks), np.log(lengths), 1)[0])


def katz(x):
    n = len(x) - 1
    length = np.sqrt(1 + np.diff(x) ** 2).sum()
    d = np.sqrt(np.arange(1, n + 1) ** 2 + (x[0] - x[1:]) ** 2).max()
    return float(np.log10(n) / (np.log10(n) + np.log10(d / length)))


def box_counting(x):
    """Depends almost only on len(x): the z-scored signal is cast to logical."""
    on = (x - x.mean()) / x.std(ddof=1) != 0
    p = int(np.ceil(np.log2(len(on))))
    padded = np.zeros(2**p, bool)
    padded[: len(on)] = on
    n = [padded.reshape(-1, 2**g).any(axis=1).sum() for g in range(p + 1)]
    df = -np.diff(np.log(n)) / np.log(2)
    return float(df[3:8].mean()) if len(df) >= 8 else np.nan


def petrosian(x, w=10):
    x = (x - x.mean()) / x.std(ddof=1)
    win = np.lib.stride_tricks.sliding_window_view(x, w)[: len(x) - w]
    up = np.diff(win, axis=1) >= 0
    nd = (up[:, 1:] != up[:, :-1]).sum(axis=1)
    k = w - 1
    return float((np.log10(k) / (np.log10(k) + np.log10(k / (k + 0.4 * nd)))).mean())


def approximate_entropy(x, dim=1, r=0.2):
    n = len(x)
    tol = r * x.std(ddof=1)
    phi = []
    fast = _unit_pairs(x, tol, True) if dim == 1 else None
    for m in (dim, dim + 1):
        nt = n - m + 1
        c = fast[m - 1] if fast else _matches_1d(x, m, tol, np.arange(nt), nt, True)
        phi.append(np.log(c / nt).mean())
    return float(phi[0] - phi[1])


def sample_entropy(x, dim=1, r=0.2):
    x = (x - x.mean()) / x.std(ddof=1)
    n = len(x)
    res = []
    fast = _unit_pairs(x, r, False) if dim == 1 else None
    for m in (dim, dim + 1):
        if fast:
            c = fast[m - 1][: n - m] - 1
        else:
            c = _matches_1d(x, m, r, np.arange(n - m), n - m + 1, False) - 1
        res.append((c / (n - m - 1)).mean())
    return float(np.log(res[0] / res[1]))


def permutation_entropy(x, order=2):
    if order != 2:
        raise NotImplementedError("the original pipeline only uses order 2")
    p = np.mean(x[:-1] <= x[1:])
    return float(-sum(q * np.log(q) for q in (p, 1 - p) if q > 0)) + 0.0


@njit(cache=True)
def _local_expansion(x):
    n = len(x)
    lo, hi = n // 4 - 1, n // 2 - 1
    out = np.zeros(n // 4 + 1)
    for i in range(lo, hi + 1):
        dist = abs(x[i + 1] - x[i])
        idx = i + 1
        for j in range(n - 5):
            d = abs(x[i] - x[j])
            if i != j and d < dist:
                dist, idx = d, j
        s = 0.0
        base = abs(x[i] - x[idx])
        for k in range(1, 6):
            d = abs(x[i + k] - x[idx + k])
            if d > 1e-6 and base > 1e-6:
                s += (np.log(d) - np.log(base)) / k
        if i - lo < len(out):
            out[i - lo] = s / 5
    return out


def lyapunov(x):
    """Return (mean local expansion, all local values sorted descending)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 10:  # MATLAB stops with an index error here
        return np.nan, np.full(4, np.nan)
    e = np.sort(_local_expansion(x))[::-1]
    return float(e.mean()), np.r_[e, np.full(max(0, 4 - len(e)), np.nan)]


# Clockwise neighbours starting from north (row, col).
_NB = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def trace_boundary(mask):
    """Closed 8-connected Moore boundary, like the outer trace of bwboundaries."""
    m = np.pad(np.asarray(mask, bool), 1)
    cols, rows = np.nonzero(m.T)
    start = (rows[0], cols[0])  # top pixel of the leftmost column
    path = [start]
    cur, came = start, 6  # entered from the west, which is background
    first_move = None
    while True:
        for s in range(1, 9):
            d = (came + s) % 8
            nxt = (cur[0] + _NB[d][0], cur[1] + _NB[d][1])
            if m[nxt]:
                break
        else:
            return np.array([start, start]) - 1  # isolated pixel
        if cur == start:
            if first_move is None:
                first_move = d
            elif d == first_move:
                return np.array(path) - 1
        # Backtrack: the neighbour checked just before the hit, seen from nxt.
        b = (d - 1) % 8
        back = (cur[0] + _NB[b][0] - nxt[0], cur[1] + _NB[b][1] - nxt[1])
        came = _NB.index(back)
        cur = nxt
        path.append(cur)


def _graycomatrix(g):
    """MATLAB defaults for doubles: 8 levels over [0, 1], offset [0 1]."""
    q = np.clip(np.floor(g * 8), 0, 7).astype(int)
    p = np.zeros((8, 8))
    np.add.at(p, (q[:, :-1].ravel(), q[:, 1:].ravel()), 1)
    return p / p.sum()


def pca_coeff(x):
    """MATLAB ``pca`` loadings, including its sign convention."""
    x = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    c = vt.T[:, : min(x.shape[0] - 1, x.shape[1])]
    sign = np.sign(c[np.abs(c).argmax(axis=0), np.arange(c.shape[1])])
    return c * np.where(sign == 0, 1, sign)


def loading_statistics(g):
    """The 13 statistics DWT_featurs.m computes on the PCA loadings."""
    p = _graycomatrix(g)
    i, j = np.indices(p.shape) + 1
    mi, mj = (i * p).sum(), (j * p).sum()
    sd = np.sqrt(((i - mi) ** 2 * p).sum() * ((j - mj) ** 2 * p).sum())
    grey = np.floor(np.clip(g, 0, 1) * 255 + 0.5).astype(int)
    h = np.bincount(grey.ravel(), minlength=256) / g.size
    h = h[h > 0]
    r, c = np.indices(g.shape)
    v = g.ravel()
    return {
        "contrast": float(((i - j) ** 2 * p).sum()),
        "correlation": float(((i - mi) * (j - mj) * p).sum() / sd) if sd > 0 else np.nan,
        "energy": float((p**2).sum()),
        "homogeneity": float((p / (1 + np.abs(i - j))).sum()),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)),
        "entropy": float(-(h * np.log2(h)).sum()),
        "rms": float(np.sqrt((g**2).mean(axis=0)).mean()),
        "variance": float(g.var(axis=0, ddof=1).mean()),
        "smoothness": float(1 - 1 / (1 + v.sum())),
        "kurtosis": float(kurtosis(v, fisher=False)),
        "skewness": float(skew(v)),
        "idm": float((g / (1 + (r - c) ** 2)).sum()),
    }


def dwt_features(roi):
    a = np.asarray(roi, dtype=float)
    for _ in range(2):
        a = pywt.dwt2(a, "db4", mode="symmetric")[0]
    a, (h, v, d) = pywt.dwt2(a, "db4", mode="symmetric")
    return loading_statistics(pca_coeff(np.hstack([a, h, v, d])))


def main_code_features(image, mask):
    """The 24 features of Main_Code.m, in the same order.

    Identical to the original for one region without holes that does not touch
    the top or left image border. Elsewhere the original either stops with an
    error or mixes regions, and this function differs on purpose:

    * several regions: only the largest is used (the original indexes the
      properties of all regions as if there were one);
    * holes: only the outer boundary is traced (the original appends the
      boundary of each hole to the series);
    * region at the top or left border: the box is clamped (original: error);
    * 128 pixels or fewer: box counting is NaN (original: error).
    """
    image, mask = np.asarray(image, float), np.asarray(mask, bool)
    lab = label(mask, connectivity=2)
    main = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    mask = main
    r, c = np.nonzero(mask)
    # floor(BoundingBox) in the original adds one row above and one column left.
    box = np.s_[max(r.min() - 1, 0) : r.max() + 1, max(c.min() - 1, 0) : c.max() + 1]
    out = {f"dwt_{k}": v for k, v in dwt_features(np.where(mask, image, 0)[box]).items()}
    b = trace_boundary(main)
    centre = np.argwhere(main).mean(axis=0)
    _, e = lyapunov(np.hypot(*(b - centre).T))
    out.update({f"lyap_{i + 1}": float(e[i]) for i in range(4)})
    x = image.T[mask.T]  # MATLAB logical indexing reads column by column
    if x.std() == 0:
        return out | dict.fromkeys(
            ("higuchi_fd", "katz_fd", "boxcount_fd", "petrosian_fd", "apen", "permen", "sampen"),
            np.nan,
        )
    out["higuchi_fd"] = higuchi(x, 4)
    out["katz_fd"] = katz(x)
    out["boxcount_fd"] = box_counting(x)
    out["petrosian_fd"] = petrosian(x, 10)
    out["apen"] = approximate_entropy(x, 1, 0.2)
    out["permen"] = permutation_entropy(x, 2)
    out["sampen"] = sample_entropy(x, 1, 0.2)
    return out
