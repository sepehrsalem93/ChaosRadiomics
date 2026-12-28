import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from roi_complexity import published, segment
from roi_complexity.data import synthetic_sample


@pytest.fixture(scope="module")
def sample():
    return synthetic_sample(0.05, 0.7, np.random.default_rng(0))


def test_feature_counts(sample):
    n = {
        (p, v): len(published.published_features(p, *sample, v))
        for p in published.PAPERS
        for v in published.VARIANTS
    }
    assert n == {
        ("brain_2020", "source"): 24,
        ("brain_2020", "text"): 9,
        ("melanoma_2023", "source"): 22,
        ("melanoma_2023", "text"): 22,
    }


def test_texture_names_are_those_of_table_2(sample):
    for v in published.VARIANTS:
        t = published.melanoma_2023(*sample, v)[1]
        assert set(t) == {
            "contrast", "correlation", "energy", "homogeneity", "mean", "std", "entropy",
            "rms", "variance", "smoothness", "kurtosis", "skewness", "idm", "diameter",
        }  # fmt: skip


def test_feret_diameter():
    m = np.zeros((60, 80), bool)
    m[10:41, 20:61] = True
    assert published.feret_diameter(m) == pytest.approx(np.hypot(30, 40))


def test_boundary_series_of_a_disc():
    yy, xx = np.mgrid[:101, :101] - 50
    r = published.boundary_series(np.hypot(yy, xx) <= 40)
    assert r.max() <= 40 and r.min() > 38.5


def test_boundary_box_counting_of_a_square():
    m = np.zeros((300, 300), bool)
    m[20:220, 20:220] = True
    assert published.boundary_box_counting(m) == pytest.approx(1, abs=0.03)


def test_melanoma_resize():
    g, m = published.resize_melanoma(np.full((560, 768), 100.0), np.ones((560, 768), bool))
    assert g.shape == m.shape == (576, 766) and (g == 100).all() and m.all()


def test_gray_conversion():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], np.uint8)
    np.testing.assert_array_equal(published.to_gray_matlab(rgb), [[76, 150, 29, 255]])


def test_fcm_threshold_lies_between_the_bright_classes():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(c, 4, 3000) for c in (20, 100, 200)]).clip(0, 255)
    bw, level = segment.fcm_threshold(v.reshape(90, 100))
    assert 120 < level * np.ptp(v) + v.min() < 185
    assert bw.mean() == pytest.approx(1 / 3, abs=0.01)
    assert segment.fcm_threshold(v.reshape(90, 100), switch=0)[1] < level


def test_segment_brain_ignores_the_skull():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:256, :256] - 128
    h, tumour = np.hypot(yy, 1.2 * xx), np.hypot(yy - 20, xx + 15) < 22
    img = 20.0 + 330 * (h < 110) + 700 * ((h > 98) & (h < 110)) + 650 * tumour
    img = gaussian_filter(img + rng.normal(0, 40, img.shape), 1)
    assert segment.dice(segment.segment_brain(img), tumour) > 0.9


def test_oracm_segments_a_lesion_and_rejects_dark_corners():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:200, :260]
    yy, xx = yy - 100, xx - 120
    lesion = np.hypot(yy, xx) < 45
    img = np.where(lesion, 90, 190) + rng.normal(0, 15, lesion.shape)
    img[np.hypot(yy, xx - 10) > 145] = 15
    assert segment.dice(segment.segment_lesion(img), lesion) > 0.95


def test_oracm_does_not_depend_on_the_starting_box():
    img = np.zeros((100, 100))
    img[30:70, 40:80] = 100
    init = np.zeros((100, 100), bool)
    init[50:95, 50:95] = True
    a, b = segment.oracm(img)[0], segment.oracm(img, init)[0]
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="constant"):
        segment.oracm(np.ones((20, 20)))


def test_feret_diameter_of_a_diagonal_line():
    assert published.feret_diameter(np.eye(40, dtype=bool)) == pytest.approx(39 * 2**0.5)


def test_source_variant_uses_the_largest_region_only(sample):
    img, mask = sample
    both = mask.copy()
    both[2:8, 2:8] = True
    a = published.published_features("brain_2020", img, mask, "source")
    assert a == published.published_features("brain_2020", img, both, "source")


def test_infinite_sample_entropy_does_not_stop_the_evaluation():
    import pandas as pd

    from roi_complexity.evaluate import matrix

    x = matrix(pd.DataFrame({"a.b": [1.0, np.inf, np.nan]}), ["a.b"])
    assert x[0, 0] == 1 and np.isnan(x[1:]).all()
