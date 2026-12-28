"""The wavelet and PCA steps of the original texture code."""

import os
from pathlib import Path

import numpy as np
import pytest
import pywt

from roi_complexity import legacy

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def octave():
    with np.load(DATA / "octave_end_to_end.npz") as z:
        return dict(z)


def test_db4_symmetric_matches_stored_matlab_output():
    """PyWavelets ships outputs of MATLAB R2012a's dwt for fixed random data."""
    ref = Path(os.path.dirname(pywt.__file__)) / "tests/data/dwt_matlabR2012a_result.npz"
    if not ref.exists():
        pytest.skip("this PyWavelets build has no MATLAB reference data")
    from pywt.tests.test_matlab_compatibility import _get_data_sizes, wavelets

    z, rng, checked = np.load(ref), np.random.RandomState(1234), 0
    for name in wavelets:  # the data depend on the whole random sequence
        for n in _get_data_sizes(pywt.Wavelet(name)):
            x = rng.randn(n)
            if name == "db4":
                a, d = pywt.dwt(x, "db4", "symmetric")
                np.testing.assert_allclose(a, z[f"sym_db4_{n}_ma"].ravel(), atol=1e-9)
                np.testing.assert_allclose(d, z[f"sym_db4_{n}_md"].ravel(), atol=1e-9)
                checked += 1
    assert checked >= 2


def test_three_level_dwt2_matches_independent_octave_code(octave):
    m = octave["mask0"]
    r, c = np.nonzero(m)
    box = np.s_[r.min() - 1 : r.max() + 1, c.min() - 1 : c.max() + 1]
    a = np.where(m, octave["image0"], 0)[box].astype(float)
    for _ in range(2):
        a = pywt.dwt2(a, "db4", mode="symmetric")[0]
    a, (h, v, d) = pywt.dwt2(a, "db4", mode="symmetric")
    for ours, name in ((a, "cA"), (h, "cH"), (v, "cV"), (d, "cD")):
        np.testing.assert_allclose(ours, octave[name], atol=1e-7, err_msg=name)


@pytest.mark.parametrize("i", range(5))
def test_all_24_features_end_to_end(octave, i):
    f = legacy.main_code_features(octave[f"image{i}"], octave[f"mask{i}"])
    np.testing.assert_allclose(list(f.values()), octave["features"][i], rtol=1e-8)


def test_pca_convention():
    x = np.random.default_rng(0).normal(size=(6, 20))
    c = legacy.pca_coeff(x)
    assert c.shape == (20, 5)  # n - 1 components
    np.testing.assert_allclose(c.T @ c, np.eye(5), atol=1e-12)
    assert (c[np.abs(c).argmax(0), np.arange(5)] > 0).all()


def test_rms_feature_only_encodes_region_width():
    """Orthonormal loadings: RMS = 1/sqrt(number of columns), whatever the image."""
    rng = np.random.default_rng(0)
    for w in (60, 100, 300):
        f = legacy.dwt_features(rng.normal(size=(120, w)) * rng.uniform(1, 100))
        n = w
        for _ in range(3):
            n = (n + 7) // 2
        assert f["rms"] == pytest.approx(1 / np.sqrt(4 * n), rel=1e-9)


def test_fast_pair_counts_equal_the_loop(monkeypatch):
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(128, 20, 3000))
    fast = legacy.approximate_entropy(x), legacy.sample_entropy(x)
    monkeypatch.setattr(legacy, "_unit_pairs", lambda *a: None)
    assert fast == (legacy.approximate_entropy(x), legacy.sample_entropy(x))
