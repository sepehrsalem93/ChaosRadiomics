"""Phase-space reconstruction, Lyapunov exponents and K-S entropy."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def delay_embed(x, m, tau, periodic=False):
    """Time-delay embedding (paper eqs. 15-16); one row per phase-space point.

    ``periodic=True`` wraps around the end, which is right for closed contours:
    every sample then has a full delay vector and no start point is special.
    """
    x = np.asarray(x, dtype=float).ravel()
    if periodic:
        return np.column_stack([np.roll(x, -i * tau) for i in range(m)])
    n = len(x) - (m - 1) * tau
    if n < 1:
        raise ValueError("series too short for this embedding")
    return np.column_stack([x[i * tau : i * tau + n] for i in range(m)])


def optimal_delay(x, max_lag=20, bins=16):
    """First minimum of the average mutual information."""
    x = np.asarray(x, dtype=float).ravel()
    max_lag = min(max_lag, len(x) // 10)
    prev = np.inf
    for lag in range(1, max_lag + 1):
        h = np.histogram2d(x[:-lag], x[lag:], bins=bins)[0]
        p = h / h.sum()
        e = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
        nz = p > 0
        mi = (p[nz] * np.log(p[nz] / e[nz])).sum()
        if mi > prev:
            return lag - 1
        prev = mi
    return max(max_lag, 1)


def embedding_dimension(x, tau, max_dim=6, rtol=15.0, atol=2.0, threshold=0.05):
    """Smallest dimension with few false nearest neighbours (Kennel et al.)."""
    x = np.asarray(x, dtype=float).ravel()
    sd = x.std()
    for m in range(1, max_dim + 1):
        n = len(x) - m * tau
        if n < 20:
            return max(m - 1, 1)
        emb = delay_embed(x, m, tau)[:n]
        dist, idx = cKDTree(emb).query(emb, k=2)
        d, j = dist[:, 1], idx[:, 1]
        extra = np.abs(x[np.arange(n) + m * tau] - x[j + m * tau])
        d = np.maximum(d, 1e-9 * sd)  # exact repeats of a periodic signal
        false = (extra / d > rtol) | (np.hypot(extra, d) / sd > atol)
        if false.mean() < threshold:
            return m
    return max_dim


def _embedding(x, m, tau):
    tau = optimal_delay(x) if tau == "auto" else int(tau)
    m = embedding_dimension(x, tau) if m == "auto" else int(m)
    return m, tau


def _mean_period(x):
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x))
    return int(np.ceil(p[1:].sum() / (p[1:] * f[1:]).sum()))


def largest_lyapunov(x, m="auto", tau="auto", horizon=6, theiler="auto", periodic=False):
    """Largest Lyapunov exponent per sample (Rosenstein et al.).

    Neighbours closer in time than ``theiler`` samples are excluded, so
    consecutive points on one trajectory are not mistaken for divergence.

    On short series the estimate is biased upwards: the closest neighbour tends
    to move away even without chaos, and 256-point periodic curves reach about
    0.1. Compare values between samples; a positive value proves nothing.
    """
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 50 or x.std() < 1e-12:
        return np.nan
    m, tau = _embedding(x, m, tau)
    emb = delay_embed(x, m, tau, periodic)
    if theiler == "auto":
        theiler = min(_mean_period(x), len(emb) // 10)
    total = len(emb)
    n = total if periodic else total - horizon
    if n < 20:
        return np.nan
    d = cdist(emb[:n], emb[:n])
    i = np.arange(n)
    lag = np.abs(i[:, None] - i[None, :])
    if periodic:
        lag = np.minimum(lag, total - lag)
    d[lag <= theiler] = np.inf
    d[d < 1e-9 * x.std()] = np.inf
    j = d.argmin(axis=1)
    ok = np.isfinite(d[i, j])
    i, j = i[ok], j[ok]
    if len(i) < 20:
        return np.nan
    curve = []
    for k in range(horizon + 1):
        dk = np.linalg.norm(emb[(i + k) % total] - emb[(j + k) % total], axis=1)
        dk = dk[dk > 0]
        if not len(dk):
            return np.nan
        curve.append(np.log(dk).mean())
    return float(np.polyfit(np.arange(horizon + 1), curve, 1)[0])


def lyapunov_spectrum(x, m="auto", tau="auto", n_neighbors=None, periodic=False):
    """All Lyapunov exponents, per sample, from local Jacobians.

    Follows the Jacobian/QR approach in paper eqs. 17-21: a local linear map is
    fitted around every phase-space point and the products are accumulated with
    repeated QR decompositions.
    """
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 50 or x.std() < 1e-12:
        return np.array([np.nan])
    m, tau = _embedding(x, m, tau)
    emb = delay_embed(x, m, tau, periodic)
    n = len(emb) if periodic else len(emb) - tau
    k = n_neighbors or 2 * (m + 1) + 2
    if n < 3 * k:
        return np.full(m, np.nan)
    src = emb[:n]
    # The image of each point tau steps later is known except in its last
    # coordinate, so only one row of the Jacobian has to be estimated.
    target = np.roll(emb[:, -1], -tau)[:n]
    idx = cKDTree(src).query(src, k=k + 1)[1][:, 1:]
    rows = np.array(
        [
            np.linalg.lstsq(src[idx[i]] - src[i], target[idx[i]] - target[i], rcond=1e-6)[0]
            for i in range(n)
        ]
    )
    logs = np.zeros(m)
    count = 0
    for start in range(tau):
        q = np.eye(m)
        steps = range(start, n, tau)
        # First pass around a closed contour only aligns the directions.
        for warm in (True, False) if periodic else (False,):
            for i in steps:
                jac = np.eye(m, k=1)
                jac[-1] = rows[i]
                q, rr = np.linalg.qr(jac @ q)
                if not warm:
                    logs += np.log(np.maximum(np.abs(np.diag(rr)), 1e-12))
                    count += 1
    return np.sort(logs / count / tau)[::-1]


def ks_entropy(spectrum):
    """Kolmogorov-Sinai entropy as the sum of positive exponents (Pesin)."""
    s = np.asarray(spectrum, dtype=float)
    return np.nan if np.isnan(s).any() else float(s[s > 0].sum())
