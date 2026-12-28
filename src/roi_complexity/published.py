"""Feature sets of the two published pipelines.

Each paper has two variants, because the papers and the MATLAB code disagree:

``source``  what the supplied MATLAB functions compute. Verified against
            GNU Octave. No MATLAB code of the 2023 study was available, so its
            source variant applies the 2020 functions; its texture table (paper
            Table 2) lists exactly the 13 outputs of ``DWT_featurs.m``.
``text``    what the text and equations describe. Unpublished parameters are
            assumptions, listed in METHODOLOGY_AUDIT.md.

No denoising, resampling or invariance correction from the enhanced pipeline is
applied here.
"""

import numpy as np
import pywt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew
from skimage.transform import resize

from . import chaos, entropy, fractal, legacy
from .geometry import largest_component
from .texture import ANGLES, glcm, haralick

VARIANTS = ("source", "text")
PAPERS = ("brain_2020", "melanoma_2023")
RGB_TO_Y = np.linalg.inv([[1, 0.956, 0.621], [1, -0.272, -0.647], [1, -1.106, 1.703]])[0]
MELANOMA_SHAPE = (576, 766)  # rows, columns; "766 x 576" in the paper


def to_gray_matlab(image):
    """rgb2gray of an 8-bit image, rounded to integers."""
    a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., :3].astype(float) @ RGB_TO_Y
        return np.floor(a + 0.5)
    return a.astype(float)


def resize_melanoma(gray, mask=None):
    """Rescale to 766 x 576 as stated (PH2 images are 768 x 560)."""
    g = np.asarray(gray, dtype=float)
    if g.shape != MELANOMA_SHAPE:
        g = resize(g, MELANOMA_SHAPE, order=3, anti_aliasing=True, preserve_range=True)
        g = np.clip(np.floor(g + 0.5), 0, 255)
        if mask is not None:
            m = np.asarray(mask, float)
            mask = resize(m, MELANOMA_SHAPE, order=1, anti_aliasing=False) >= 0.5
    return g, mask


def feret_diameter(mask):
    """Largest distance between two boundary pixels, in pixels."""
    p = legacy.trace_boundary(largest_component(mask)).astype(float)
    try:
        p = p[ConvexHull(p).vertices]
    except (QhullError, ValueError):  # pixels on one line
        pass
    return float(pdist(p).max()) if len(p) > 1 else 0.0


def boundary_series(mask):
    """Distance of each boundary pixel to the region centroid (2020 eq. 14)."""
    m = largest_component(mask)
    b = legacy.trace_boundary(m)[:-1]
    return np.hypot(*(b - np.argwhere(m).mean(axis=0)).T)


def boundary_box_counting(mask):
    """Slope of log(count) against log(1/s) for the boundary image.

    Boxes of 1, 2, 4, ... pixels up to a quarter of the boundary's extent. On
    discs this gives 0.82 (radius 10) to 0.95 (radius 400) instead of 1, so it
    also carries object size; the enhanced features use a scale-free version.
    """
    b = legacy.trace_boundary(largest_component(mask))
    b = b - b.min(axis=0)
    extent = b.max() + 1
    sizes = 2 ** np.arange(0, max(int(np.log2(extent / 4)), 1) + 1)
    n = [len(np.unique(b // s, axis=0)) for s in sizes]
    return float(np.polyfit(np.log(1 / sizes), np.log(n), 1)[0])


def _subbands(roi, levels):
    a = np.asarray(roi, dtype=float)
    for _ in range(levels):
        a, (h, v, _) = pywt.dwt2(a, "db4", mode="symmetric")
        yield h, v


def text_texture(roi, levels=5, extended=False):
    """GLCM features of the LH and HL sub-bands of a five-level db4 transform.

    d = 1 and the four angles as published; averaged over angles, sub-bands and
    levels, since the papers report one number per feature. Assumed: 8 grey
    levels over each sub-band's range and a non-symmetric matrix (the MATLAB
    defaults after ``mat2gray``).
    """
    rows = []
    for band in (b for pair in _subbands(roi, levels) for b in pair):
        span = np.ptp(band)
        if span == 0:
            continue
        q = np.clip(np.floor((band - band.min()) / span * 8), 0, 7).astype(np.int64)
        stats = []
        for off in ANGLES:
            p = glcm(q, 8, off, symmetric=False)
            s = haralick(p)
            i, j = np.indices(p.shape)
            s["idm"] = float((p / (1 + (i - j) ** 2)).sum())
            stats.append(s)
        r = {k: np.nanmean([s[k] for s in stats]) for k in stats[0]}
        v = band.ravel()
        r |= {
            "mean": v.mean(),
            "std": v.std(ddof=1),
            "rms": np.sqrt((v**2).mean()),
            "variance": v.var(ddof=1),
            "smoothness": 1 - 1 / (1 + v.var(ddof=1)),
            "kurtosis": kurtosis(v, fisher=False),
            "skewness": skew(v),
        }
        rows.append(r)
    names = ["contrast", "correlation", "energy", "homogeneity", "entropy"]
    if extended:
        names += ["idm", "mean", "std", "rms", "variance", "smoothness", "kurtosis", "skewness"]
    if not rows:
        return dict.fromkeys(names, np.nan)
    return {k: float(np.mean([r[k] for r in rows])) for k in names}


def _jacobian_exponents(series):
    s = chaos.lyapunov_spectrum(series, "auto", "auto")
    return float(s[0]), float(np.mean(s))


def _masked_box(image, mask):
    r, c = np.nonzero(mask)
    box = np.s_[r.min() : r.max() + 1, c.min() : c.max() + 1]
    return np.where(mask, image, 0)[box]


def brain_2020(image, mask, variant="source"):
    """Returns (nonlinear, texture) dictionaries."""
    image, mask = np.asarray(image, dtype=float), np.asarray(mask, bool)
    if variant == "source":
        f = legacy.main_code_features(image, mask)
        tex = {k[4:]: v for k, v in f.items() if k.startswith("dwt_")}
        return {k: v for k, v in f.items() if not k.startswith("dwt_")}, tex
    r = boundary_series(mask)
    lle, le_mean = _jacobian_exponents(r)
    nonlinear = {
        "boxcount_fd": boundary_box_counting(mask),
        "lle": lle,
        "le_mean": le_mean,
        "apen": entropy.approximate_entropy(r, 1, 0.2),
    }
    return nonlinear, text_texture(_masked_box(image, mask))


def melanoma_2023(gray, mask, variant="source"):
    """Eight nonlinear indices and 13 texture features plus Feret's diameter."""
    gray, mask = np.asarray(gray, dtype=float), np.asarray(mask, bool)
    if variant == "source":
        f = legacy.main_code_features(gray, mask)
        nonlinear = {
            "boxcount_fd": f["boxcount_fd"],
            "petrosian_fd": f["petrosian_fd"],
            "katz_fd": f["katz_fd"],
            "higuchi_fd": f["higuchi_fd"],
            "lle": f["lyap_1"],
            "apen": f["apen"],
            "permen": f["permen"],
            "sampen": f["sampen"],
        }
        texture = {k[4:]: v for k, v in f.items() if k.startswith("dwt_")}
    else:
        r = boundary_series(mask)
        nonlinear = {
            "boxcount_fd": boundary_box_counting(mask),
            "petrosian_fd": fractal.petrosian_fd(r),
            "katz_fd": fractal.katz_fd(r),
            "higuchi_fd": fractal.higuchi_fd(r, 4),
            "lle": _jacobian_exponents(r)[0],
            "apen": entropy.approximate_entropy(r, 1, 0.2),
            # Table 1 reports 0.92, above ln 2 = 0.69, the maximum for order 2.
            "permen": entropy.permutation_entropy(r, 3, normalize=False),
            "sampen": entropy.sample_entropy(r, 1, 0.2),
        }
        texture = text_texture(_masked_box(gray, mask), extended=True)
    texture["diameter"] = feret_diameter(mask)
    return nonlinear, texture


def published_features(paper, image, mask, variant):
    """Flat dictionary with ``family.feature`` names for one image."""
    if paper not in PAPERS or variant not in VARIANTS:
        raise ValueError(f"unknown published pipeline: {paper}/{variant}")
    mask = np.asarray(mask) > 0
    if mask.sum() < 25:
        raise ValueError(f"mask has {int(mask.sum())} pixels; at least 25 are needed")
    func = brain_2020 if paper == "brain_2020" else melanoma_2023
    parts = zip(("nonlinear", "texture"), func(image, mask, variant))
    prefix = f"{paper}_{variant}"
    return {f"{prefix}_{fam}.{k}": v for fam, d in parts for k, v in d.items()}
