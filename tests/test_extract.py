import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from roi_complexity import FeatureConfig, extract_features
from roi_complexity.segment import fuzzy_cmeans, segment_brightest


def blob(radius=35, amp=0.1, size=128):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:size, :size] - size / 2 + 0.5
    t = np.arctan2(yy, xx)
    r = 1 + sum(amp / k * np.cos(k * t + rng.uniform(0, 6.28)) for k in range(3, 24))
    return np.hypot(yy, xx) < radius * r


@pytest.fixture(scope="module")
def image():
    z = np.random.default_rng(0).normal(size=(128, 128))
    return gaussian_filter(z, (3, 1)) * 100 + 500


@pytest.fixture(scope="module")
def base(image):
    return extract_features(image, blob())


def test_flips_and_rotations(image, base):
    for op in (np.rot90, np.fliplr, np.transpose):
        f = extract_features(np.ascontiguousarray(op(image)), np.ascontiguousarray(op(blob())))
        for k, v in base.items():
            if k.startswith("contour."):
                assert f[k] == pytest.approx(v, abs=0.03), k
            else:
                assert f[k] == pytest.approx(v, rel=1e-3, abs=1e-6, nan_ok=True), k


def test_intensity_scale_does_not_matter(image, base):
    f = extract_features(image * 3 + 7, blob())
    for k, v in base.items():
        assert f[k] == pytest.approx(v, rel=1e-6, abs=1e-9, nan_ok=True), k


def test_disc_is_regular(image):
    f = extract_features(image, blob(amp=0), FeatureConfig(families=("contour",)))
    assert f["contour.lle"] == 0
    assert f["contour.boxcount_fd"] == pytest.approx(1, abs=0.03)


def test_irregular_boundary_scores_higher(image):
    cfg = FeatureConfig(families=("contour", "shape"))
    a, b = (extract_features(image, blob(amp=x), cfg) for x in (0, 0.25))
    for k in ("contour.lle", "contour.boxcount_fd", "contour.katz_fd", "shape.compactness"):
        assert b[k] > a[k], k


def test_outside_pixels_do_not_change_texture(image):
    cfg = FeatureConfig(families=("texture", "interior"))
    other = np.where(blob(), image, 0)
    a, b = extract_features(image, blob(), cfg), extract_features(other, blob(), cfg)
    for k in a:
        assert a[k] == pytest.approx(b[k], nan_ok=True), k


def test_edge_cases(image):
    f = extract_features(np.full((64, 64), 5.0), blob(20, size=64))
    assert np.isnan(f["interior.sampen"])
    border = np.zeros((128, 128), bool)
    border[:40, :50] = True
    assert np.isfinite(extract_features(image, border)["contour.lle"])
    with pytest.raises(ValueError, match="pixels"):
        extract_features(image, np.zeros((128, 128)))
    with pytest.raises(ValueError, match="equal 2-D"):
        extract_features(image, np.ones((5, 5)))
    with pytest.raises(ValueError, match="unknown feature"):
        FeatureConfig(families=("nope",))


def test_fuzzy_cmeans():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(c, 1, 200) for c in (0, 20, 50)])
    centres, u = fuzzy_cmeans(v, 3)
    np.testing.assert_allclose(centres, [0, 20, 50], atol=0.5)
    np.testing.assert_allclose(u.sum(1), 1)


def test_segmentation_finds_bright_region():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:128, :128] - 64
    head, target = np.hypot(yy, xx) < 55, np.hypot(yy - 10, xx + 12) < 14
    img = 200.0 * head + 100 * (head & (xx > 0)) + 500 * target + rng.normal(0, 10, head.shape)
    m = segment_brightest(img)
    assert 2 * (m & target).sum() / (m.sum() + target.sum()) > 0.9
