"""Fractal dimension estimators for 1-D series, contours and grey-level images."""

import numpy as np


def _series(x):
    return np.asarray(x, dtype=float).ravel()


def higuchi_fd(x, kmax=8):
    """Higuchi fractal dimension of a 1-D series (1 = smooth, 2 = noise)."""
    x = _series(x)
    n = len(x)
    if n < 2 * kmax + 2 or np.ptp(x) == 0:
        return np.nan
    ks = np.arange(1, kmax + 1)
    lengths = []
    for k in ks:
        lm = []
        for m in range(k):
            steps = (n - 1 - m) // k
            lm.append(np.abs(np.diff(x[m::k])).sum() * (n - 1) / (steps * k) / k)
        lengths.append(np.mean(lm))
    lengths = np.array(lengths)
    if np.any(lengths <= 0):
        return np.nan
    return float(np.polyfit(np.log(1.0 / ks), np.log(lengths), 1)[0])


def katz_fd(x):
    """Katz fractal dimension with unit spacing between samples.

    The value depends on the amplitude scale of ``x``; standardise the series
    first when comparing samples.
    """
    x = _series(x)
    n = len(x) - 1
    if n < 2:
        return np.nan
    length = np.sqrt(1 + np.diff(x) ** 2).sum()
    d = np.sqrt(np.arange(1, n + 1) ** 2 + (x[1:] - x[0]) ** 2).max()
    return float(np.log10(n) / (np.log10(n) + np.log10(d / length)))


def katz_contour_fd(contour):
    """Katz dimension of a planar curve; independent of its scale.

    Uses true point spacing instead of the unit spacing of :func:`katz_fd`.
    """
    c = _closed(contour)
    step = np.hypot(*np.diff(c, axis=0).T)
    length = step.sum()
    if length == 0:
        return np.nan
    dense = c[:: max(len(c) // 512, 1)]
    diameter = np.sqrt(((dense[:, None] - dense[None]) ** 2).sum(-1)).max()
    n = len(step)
    return float(np.log10(n) / (np.log10(n) + np.log10(diameter / length)))


def _closed(contour):
    c = np.asarray(contour, dtype=float)
    return c if np.allclose(c[0], c[-1]) else np.vstack([c, c[:1]])


def petrosian_fd(x):
    """Petrosian fractal dimension from sign changes of the first difference."""
    x = _series(x)
    n = len(x)
    if n < 4:
        return np.nan
    up = np.diff(x) >= 0
    changes = np.count_nonzero(up[1:] != up[:-1])
    return float(np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * changes))))


def contour_box_counting_fd(contour, grid=512, min_box=4, max_box=64):
    """Box-counting dimension of a closed contour (about 1 = smooth curve).

    The contour is scaled to a fixed grid, so the result does not depend on the
    size of the object, and each box size is averaged over several offsets.
    """
    c = np.asarray(contour, dtype=float)
    if len(c) < 8:
        return np.nan
    c = c - c.min(axis=0)
    extent = c.max()
    if extent <= 0:
        return np.nan
    c = c / extent * (grid - 1)
    c = _closed(c)
    # Sample the polygon densely enough that no box it crosses is skipped.
    seg = np.hypot(*np.diff(c, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], int(np.ceil(s[-1] * 4)) + 1)
    pts = np.column_stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])])
    sizes, counts = [], []
    box = min_box
    while box <= max_box:
        offsets = [(i * box / 4, j * box / 4) for i in range(4) for j in range(4)]
        n = [
            len(np.unique(np.floor((pts + o) / box).astype(np.int64) @ [1 << 20, 1]))
            for o in offsets
        ]
        sizes.append(box)
        counts.append(np.mean(n))
        box *= 2
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])


def differential_box_counting_fd(image, mask=None):
    """Differential box counting (Sarkar & Chaudhuri) of a grey-level image.

    2 = flat surface, 3 = maximally rough. Only boxes lying fully inside
    ``mask`` are used, and grey levels are scaled to the masked range. Like the
    published method it underestimates rough surfaces; use it to rank regions.
    """
    img = np.asarray(image, dtype=float)
    m = np.ones(img.shape, bool) if mask is None else np.asarray(mask, bool)
    if m.sum() < 64:
        return np.nan
    lo, hi = np.percentile(img[m], [1, 99])
    if hi <= lo:
        return np.nan
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    side = int(np.sqrt(m.sum()))
    sizes, counts = [], []
    s = 2
    while s <= max(side // 3, 2):
        h, w = (img.shape[0] // s) * s, (img.shape[1] // s) * s
        if h and w:
            shape = (h // s, s, w // s, s)
            full = m[:h, :w].reshape(shape).all(axis=(1, 3))
            if full.any():
                b = img[:h, :w].reshape(shape)
                height = s / side
                top = np.floor(b.max(axis=(1, 3))[full] / height)
                bottom = np.floor(b.min(axis=(1, 3))[full] / height)
                # Boxes per unit area, scaled to the whole region.
                sizes.append(s)
                counts.append((top - bottom + 1).mean() * m.sum() / s**2)
        s += 1 if s < 4 else s // 2
    if len(sizes) < 3:
        return np.nan
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])
