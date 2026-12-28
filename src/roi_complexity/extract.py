"""Turn one image + mask into a flat dictionary of named features."""

import warnings
from dataclasses import dataclass

import numpy as np

from . import chaos, entropy, fractal, geometry, legacy, texture

FAMILIES = ("contour", "interior", "texture", "intensity", "shape", "legacy")


@dataclass(frozen=True)
class FeatureConfig:
    families: tuple = ("contour", "interior", "texture", "intensity", "shape")
    contour_points: int = 256
    contour_sigma: float = 1.0
    min_radial_sd: float = 0.5  # pixels
    entropy_m: int = 2
    entropy_r: float = 0.2
    permutation_order: int = 3
    higuchi_kmax: int = 8
    embedding_dim: object = 3
    embedding_delay: object = 4
    wavelet: str = "db4"
    dwt_levels: int = 5
    glcm_bins: int = 16
    max_refs: int = 500
    max_side: int = 256

    def __post_init__(self):
        object.__setattr__(self, "families", tuple(self.families))
        unknown = set(self.families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown feature families: {sorted(unknown)}")


def _orientations(a):
    """The eight flips/rotations of an image."""
    for b in (a, a.T):
        for k in range(4):
            yield np.ascontiguousarray(np.rot90(b, k))


def _mean_dicts(dicts):
    dicts = list(dicts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN means stay NaN
        return {k: float(np.nanmean([d[k] for d in dicts])) for k in dicts[0]}


def _series_measures(x, cfg):
    sd = x.std()
    z = (x - x.mean()) / sd if sd > 0 else x * 0
    return {
        "higuchi_fd": fractal.higuchi_fd(z, cfg.higuchi_kmax),
        "katz_fd": fractal.katz_fd(z),
        "petrosian_fd": fractal.petrosian_fd(z),
        "apen": entropy.approximate_entropy(z, cfg.entropy_m, cfg.entropy_r, cfg.max_refs),
        "sampen": entropy.sample_entropy(z, cfg.entropy_m, cfg.entropy_r, cfg.max_refs),
        "permen": entropy.permutation_entropy(z, cfg.permutation_order),
    }


def _directional_chaos(r, cfg):
    kw = dict(m=cfg.embedding_dim, tau=cfg.embedding_delay, periodic=True)
    spec = chaos.lyapunov_spectrum(r, **kw)
    return {
        "lle": chaos.largest_lyapunov(r, **kw),
        "le_max": float(spec[0]),
        "le_mean": float(spec.mean()),
        "ks_entropy": chaos.ks_entropy(spec),
    }


def contour_features(contour, cfg):
    r = geometry.radial_signature(contour, cfg.contour_points)
    out = {
        "boxcount_fd": fractal.contour_box_counting_fd(contour),
        "katz_fd": fractal.katz_contour_fd(geometry.resample_contour(contour, cfg.contour_points)),
    }
    if r.std() < cfg.min_radial_sd:
        # The radius varies by less than the pixel grid can resolve. Scaling
        # that up would measure quantisation noise and call a disc chaotic, so
        # report the values of a perfectly regular boundary instead.
        out.update(higuchi_fd=1.0, petrosian_fd=1.0, apen=0.0, sampen=0.0, permen=0.0)
        out.update(lle=0.0, le_max=0.0, le_mean=0.0, ks_entropy=0.0)
        return out
    # Tracing direction is arbitrary, so average both.
    both = []
    for x in (r, np.roll(r[::-1], 1)):
        d = _series_measures(x, cfg)
        del d["katz_fd"]
        both.append(d | _directional_chaos(x, cfg))
    out.update(_mean_dicts(both))
    return out


def interior_features(roi, mask, cfg):
    pairs = list(zip(_orientations(roi), _orientations(mask)))
    # Averaging the scans over all flips/rotations removes the dependence on
    # the order in which pixels happen to be read.
    out = _mean_dicts(_series_measures(a[m], cfg) for a, m in pairs)
    out["dbc_fd"] = _mean_dicts(
        {"v": fractal.differential_box_counting_fd(a, m)} for a, m in pairs
    )["v"]
    out["sampen2d"] = _mean_dicts(
        {"v": entropy.sample_entropy_2d(a, m, cfg.entropy_m, cfg.entropy_r, cfg.max_refs)}
        for a, m in pairs
    )["v"]
    return out


def extract_features(image, mask, config=None):
    """Return ``{"family.name": value}`` for one grey-level image and mask.

    Undefined measures are NaN; the evaluation pipeline imputes them inside
    each training fold.
    """
    cfg = config or FeatureConfig()
    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask) > 0
    if image.ndim != 2 or image.shape != mask.shape:
        raise ValueError(f"image {image.shape} and mask {mask.shape} must be equal 2-D shapes")
    if not np.isfinite(image).all():
        raise ValueError("image contains NaN or infinite values")
    if mask.sum() < 25:
        raise ValueError(f"mask has {int(mask.sum())} pixels; at least 25 are needed")

    out = {}

    def add(family, feats):
        out.update({f"{family}.{k}": v for k, v in feats.items()})

    if "legacy" in cfg.families:
        add("legacy", legacy.main_code_features(image, mask))
    if set(cfg.families) == {"legacy"}:
        return out

    main = geometry.largest_component(mask)
    contour = geometry.outer_contour(main, cfg.contour_sigma)
    lo, hi = np.percentile(image, [1, 99])
    norm = np.clip((image - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(image)
    roi, m = geometry.limit_size(*geometry.crop(image, main), cfg.max_side)

    if "contour" in cfg.families:
        add("contour", contour_features(contour, cfg))
    if "interior" in cfg.families:
        add("interior", interior_features(roi, m, cfg))
    if "texture" in cfg.families:
        add(
            "texture",
            _mean_dicts(
                texture.dwt_glcm_features(a, b, cfg.wavelet, cfg.dwt_levels, cfg.glcm_bins)
                for a, b in zip(_orientations(roi), _orientations(m))
            ),
        )
    if "intensity" in cfg.families:
        add("intensity", texture.first_order_features(norm[main]))
    if "shape" in cfg.families:
        add("shape", geometry.shape_features(main, contour))
    return out
