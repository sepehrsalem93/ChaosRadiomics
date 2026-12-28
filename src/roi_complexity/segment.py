"""Fuzzy C-means segmentation (paper section 3.1), for data without masks."""

import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label
from skimage.morphology import closing, disk, opening


def fuzzy_cmeans(values, n_clusters=4, m=2.0, max_iter=300, tol=1e-6, weights=None):
    """1-D fuzzy C-means. Returns sorted centres and memberships (n, k).

    Centres start at evenly spaced quantiles, so no random seed is involved.
    """
    v = np.asarray(values, dtype=float).ravel()
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    centres = (
        np.interp((np.arange(n_clusters) + 0.5) / n_clusters, np.cumsum(w) / w.sum(), v)
        if weights is not None
        else np.quantile(v, (np.arange(n_clusters) + 0.5) / n_clusters)
    )

    def membership(c):
        d = np.maximum(np.abs(v[:, None] - c[None]), 1e-12) ** (-2 / (m - 1))
        return d / d.sum(axis=1, keepdims=True)

    for _ in range(max_iter):
        um = membership(centres) ** m * w[:, None]
        new = (um * v[:, None]).sum(0) / um.sum(0)
        done = np.abs(new - centres).max() < tol * (np.ptp(v) + 1e-12)
        centres = new
        if done:
            break
    centres = np.sort(centres)
    return centres, membership(centres)


def segment_brightest(image, n_clusters=4, sigma=1.0, opening_radius=2):
    """Largest connected region of the brightest FCM cluster.

    Assumes the target is brighter than its surroundings, as an enhancing
    tumour is on contrast-enhanced T1. Always inspect the masks.
    """
    img = gaussian(np.asarray(image, dtype=float), sigma, preserve_range=True)
    if np.ptp(img) == 0:
        raise ValueError("cannot segment a constant image")
    fg = binary_fill_holes(img > threshold_otsu(img) * 0.5)
    hist, edges = np.histogram(img[fg], bins=256)
    mids = (edges[:-1] + edges[1:]) / 2
    keep = hist > 0
    _, u = fuzzy_cmeans(mids[keep], n_clusters, weights=hist[keep])
    bright = mids[keep][u.argmax(axis=1) == n_clusters - 1]
    mask = opening(fg & (img >= bright.min()), disk(opening_radius))
    lab = label(mask, connectivity=1)
    if lab.max() == 0:
        raise ValueError("segmentation found no region")
    return binary_fill_holes(lab == np.bincount(lab.ravel())[1:].argmax() + 1)


def fcm_threshold(image, switch=1):
    """Threshold from 3-class fuzzy C-means; returns (binary, level in [0, 1]).

    Follows ``fcmthresh`` (G. Xiong, MATLAB File Exchange 8351): the cut lies
    midway between the middle and the bright class (switch=1) or between the
    dark and the middle class (switch=0). The caption of Fig. 3 in the 2020
    paper ("Fcm1, level=0.354902") has this function's form.
    """
    img = np.asarray(image, dtype=float)
    lo, hi = img.min(), img.max()
    if hi == lo:
        raise ValueError("cannot segment a constant image")
    # 8-bit levels, as after mat2gray on a stored image.
    q = np.round((img - lo) / (hi - lo) * 255).astype(int)
    count = np.bincount(q.ravel(), minlength=256)
    levels = np.flatnonzero(count) / 255
    if len(levels) < 3:
        raise ValueError("image has fewer than three grey levels")
    _, u = fuzzy_cmeans(levels, 3, weights=count[count > 0], tol=1e-9)
    lab = u.argmax(axis=1)
    a, b = (1, 2) if switch else (0, 1)
    level = (levels[lab == a].max() + levels[lab == b].min()) / 2
    return q / 255 > level, float(level)


def segment_brain(image, opening_radius=3, min_area=50):
    """Tumour region from ``fcm_threshold`` (2020 paper, Fig. 3).

    The paper does not say how the skull is separated from the tumour in the
    thresholded image. Here the binary image is opened and the component with
    the largest area x solidity x (1 - fraction of its box touching the head
    outline) is kept. That step is an assumption; check the masks.
    """
    from scipy.ndimage import binary_erosion
    from skimage.measure import regionprops

    img = np.asarray(image, dtype=float)
    bw, _ = fcm_threshold(img)
    head = binary_fill_holes(img > threshold_otsu(img) * 0.5)
    rim = head & ~binary_erosion(head, iterations=max(2, min(img.shape) // 40))
    lab = label(opening(bw, disk(opening_radius)), connectivity=1)
    best, score = None, 0.0
    for p in regionprops(lab):
        if p.area < min_area:
            continue
        inside = 1 - rim[lab == p.label].mean()
        s = p.area * p.solidity**2 * inside**2
        if s > score:
            best, score = p.label, s
    if best is None:
        raise ValueError("segmentation found no region")
    return binary_fill_holes(lab == best)


def oracm(image, init=None, radius=3, max_iter=100):
    """Online region-based active contour (Talu 2013); returns (inside, iterations).

    phi is binary (+1 inside, -1 outside). Each iteration computes the region
    means c1 and c2, the signed pressure force
    spf = (I - (c1 + c2)/2) / max|I - (c1 + c2)/2|, sets phi from the Heaviside
    of spf and regularises it by morphological opening and closing.

    Secondary sources give the update as d(phi)/dt = H(spf) phi. Taken literally
    with H in [0, 1] that never changes the sign of phi, so the contour could
    not move; the block-thresholding reading used here is an interpretation.
    Structuring element and stopping rule are not published either.
    """
    img = np.asarray(image, dtype=float)
    if np.ptp(img) == 0:
        raise ValueError("cannot segment a constant image")
    if init is None:
        phi = np.zeros(img.shape, bool)
        h, w = img.shape
        phi[h // 4 : h - h // 4, w // 4 : w - w // 4] = True
    else:
        phi = np.asarray(init, bool).copy()
    se = disk(radius)
    seen = set()
    for it in range(1, max_iter + 1):
        if phi.all() or not phi.any():
            raise ValueError("ORACM contour vanished")
        spf = img - (img[phi].mean() + img[~phi].mean()) / 2
        spf /= np.abs(spf).max()
        new = closing(opening(spf > 0, se), se)
        key = np.packbits(new).tobytes()
        if (new == phi).all() or key in seen:
            return new, it
        seen.add(key)
        phi = new
    return phi, max_iter


def segment_lesion(gray, radius=3):
    """Skin lesion by ORACM on the inverted image (lesions are darker than skin).

    Of the resulting regions, the one with the largest centre-weighted area is
    kept and its holes are filled. The weighting rejects dark image corners; it
    is an assumption, as the paper describes no post-processing.
    """
    g = np.asarray(gray, dtype=float)
    inside, _ = oracm(g.max() - g, radius=radius)
    lab = label(inside, connectivity=1)
    if lab.max() == 0:
        raise ValueError("segmentation found no region")
    h, w = g.shape
    yy, xx = np.ogrid[:h, :w]
    weight = np.exp(-(((yy - h / 2) / (h / 3)) ** 2 + ((xx - w / 2) / (w / 3)) ** 2))
    score = np.bincount(lab.ravel(), weights=(weight * (lab > 0)).ravel())
    return binary_fill_holes(lab == score[1:].argmax() + 1)


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
