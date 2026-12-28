"""Masks, contours, radial signatures and shape descriptors."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours, label, regionprops
from skimage.transform import resize


def largest_component(mask):
    lab = label(np.asarray(mask, bool), connectivity=2)
    if lab.max() == 0:
        raise ValueError("mask is empty")
    return lab == np.bincount(lab.ravel())[1:].argmax() + 1


def crop(image, mask, pad=0):
    r, c = np.nonzero(mask)
    s = np.s_[max(r.min() - pad, 0) : r.max() + 1 + pad, max(c.min() - pad, 0) : c.max() + 1 + pad]
    return image[s], mask[s]


def limit_size(image, mask, max_side):
    """Shrink large regions so runtime stays bounded; never enlarges."""
    if not max_side or max(image.shape) <= max_side:
        return image, mask
    shape = [max(1, round(s * max_side / max(image.shape))) for s in image.shape]
    small = resize(image.astype(float), shape, anti_aliasing=True, preserve_range=True)
    return small, resize(mask.astype(float), shape, anti_aliasing=False) >= 0.5


def outer_contour(mask, sigma=1.0):
    """Closed sub-pixel outer contour of the largest component.

    A small Gaussian removes the staircase of the pixel grid, which would
    otherwise be read as boundary irregularity.
    """
    m = np.pad(largest_component(mask).astype(float), 5)
    if sigma:
        m = gaussian_filter(m, sigma)
    cs = find_contours(m, 0.5)
    if not cs:
        raise ValueError("no contour found; the region is too small")
    return max(cs, key=len) - 5


def resample_contour(contour, n):
    """n points at equal arc-length spacing (closing point not repeated)."""
    c = np.asarray(contour, float)
    if not np.allclose(c[0], c[-1]):
        c = np.vstack([c, c[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])])


def radial_signature(contour, n=256):
    """Centre-to-boundary distance along the contour (paper eq. 14), in pixels.

    Sampled at ``n`` equal arc-length steps from the point farthest from the
    centre, so it does not depend on where the tracing algorithm started.
    """
    dense = resample_contour(contour, 16 * n)
    r = np.hypot(*(dense - dense.mean(axis=0)).T)
    return np.roll(r, -int(r.argmax()))[::16]


def shape_features(mask, contour):
    """Simple shape descriptors: the baseline complexity measures must beat."""
    p = regionprops(largest_component(mask).astype(np.uint8))[0]
    c = np.vstack([contour, contour[:1]])
    perimeter = np.hypot(*np.diff(c, axis=0).T).sum()
    r = radial_signature(contour)
    return {
        "area": float(p.area),
        "perimeter": float(perimeter),
        "compactness": float(perimeter**2 / (4 * np.pi * p.area)),
        "solidity": float(p.solidity),
        "eccentricity": float(p.eccentricity),
        "extent": float(p.extent),
        "radial_cv": float(r.std() / r.mean()),
    }
