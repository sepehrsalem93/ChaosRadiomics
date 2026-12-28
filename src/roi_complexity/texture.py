"""DWT + GLCM texture features and first-order statistics."""

import numpy as np
import pywt
from scipy.stats import kurtosis, skew

ANGLES = ((0, 1), (-1, 1), (-1, 0), (-1, -1))


def glcm(q, levels, offset, mask=None, symmetric=True):
    """Normalised co-occurrence matrix; both pixels must be in mask."""
    dr, dc = offset
    h, w = q.shape
    a = np.s_[max(0, -dr) : h - max(0, dr), max(0, -dc) : w - max(0, dc)]
    b = np.s_[max(0, dr) : h + min(0, dr), max(0, dc) : w + min(0, dc)]
    i, j = q[a].ravel(), q[b].ravel()
    if mask is not None:
        ok = (mask[a] & mask[b]).ravel()
        i, j = i[ok], j[ok]
    if len(i) == 0:
        return None
    p = np.bincount(i * levels + j, minlength=levels**2).reshape(levels, levels)
    if symmetric:
        p = p + p.T
    return p / p.sum()


def haralick(p):
    """Contrast, correlation, energy, homogeneity, entropy (paper eqs. 7-11)."""
    n = len(p)
    i, j = np.indices((n, n))
    mu_i, mu_j = (i * p).sum(), (j * p).sum()
    sd = np.sqrt((((i - mu_i) ** 2) * p).sum() * (((j - mu_j) ** 2) * p).sum())
    nz = p[p > 0]
    return {
        "contrast": float(((i - j) ** 2 * p).sum()),
        "correlation": float(((i - mu_i) * (j - mu_j) * p).sum() / sd) if sd > 0 else np.nan,
        "energy": float((p**2).sum()),
        "homogeneity": float((p / (1 + np.abs(i - j))).sum()),
        "entropy": float(-(nz * np.log2(nz)).sum()),
    }


def dwt_glcm_features(roi, mask, wavelet="db4", levels=5, bins=16):
    """GLCM statistics of the LH and HL sub-bands at each DWT level.

    Pixels outside the mask are set to the region mean before the transform and
    excluded from the co-occurrence counts, so the shape of the mask does not
    become a texture feature. Results are averaged over four angles and the two
    sub-bands. Levels too coarse for the region are NaN.
    """
    mask = np.asarray(mask, bool)
    img = np.where(mask, roi, roi[mask].mean()).astype(float)
    f = 2**levels
    pad = [(0, -s % f) for s in img.shape]
    a = np.pad(img, pad, constant_values=roi[mask].mean())
    m = np.pad(mask, pad)
    names = ("contrast", "correlation", "energy", "homogeneity", "entropy")
    out = {}
    for lev in range(1, levels + 1):
        a, (lh, hl, _) = pywt.dwt2(a, wavelet, mode="periodization")
        m = m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2).mean(axis=(1, 3)) >= 0.5
        stats = []
        for band in (lh, hl):
            if m.sum() < 16:
                continue
            sd = band[m].std()
            if sd == 0:
                continue
            q = np.clip((band / (3 * sd) + 1) / 2 * bins, 0, bins - 1).astype(np.int64)
            for off in ANGLES:
                p = glcm(q, bins, off, m)
                if p is not None:
                    stats.append(haralick(p))
        for k in names:
            v = [s[k] for s in stats if np.isfinite(s[k])]
            out[f"l{lev}_{k}"] = float(np.mean(v)) if v else np.nan
    return out


def first_order_features(values, bins=64):
    """Histogram statistics of already normalised intensities."""
    v = np.asarray(values, dtype=float)
    p = np.histogram(v, bins=bins)[0] / len(v)
    p = p[p > 0]
    var = v.var()
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "rms": float(np.sqrt((v**2).mean())),
        "variance": float(var),
        "smoothness": float(1 - 1 / (1 + var)),
        "skewness": float(skew(v)) if var > 0 else 0.0,
        "kurtosis": float(kurtosis(v, fisher=False)) if var > 0 else 0.0,
        "entropy": float(-(p * np.log2(p)).sum()),
    }
