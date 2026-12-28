"""The legacy port against output of the original .m files, run in GNU Octave."""

from pathlib import Path

import numpy as np
import pytest

from roi_complexity import legacy


@pytest.fixture(scope="module")
def ref():
    with np.load(Path(__file__).parent / "data" / "matlab_reference.npz") as z:
        return dict(z)


def test_boundary_matches_bwboundaries(ref):
    np.testing.assert_array_equal(legacy.trace_boundary(ref["mask"]), ref["boundary"])


def test_series_and_lyapunov_features(ref):
    f = legacy.main_code_features(ref["image"], ref["mask"])
    names = ["higuchi_fd", "katz_fd", "boxcount_fd", "petrosian_fd", "apen", "permen", "sampen"]
    np.testing.assert_allclose([f[n] for n in names], ref["series"], rtol=1e-10)
    np.testing.assert_allclose([f[f"lyap_{i}"] for i in range(1, 5)], ref["lyap_top4"], rtol=1e-10)
    assert len(f) == 24


def test_pca_loadings(ref):
    # Octave keeps a 13th column that MATLAB drops, and does not fix the signs.
    ours = legacy.pca_coeff(ref["dwt"])
    np.testing.assert_allclose(np.abs(ours), np.abs(ref["loadings"][:, :12]), atol=1e-10)


def test_loading_statistics(ref):
    ours = list(legacy.loading_statistics(ref["loadings"]).values())
    np.testing.assert_allclose(ours, ref["loading_stats"], rtol=1e-9)


def test_original_box_counting_ignores_the_signal():
    rng = np.random.default_rng(0)
    noise, ramp = rng.normal(size=3000), np.arange(3000) + 0.3
    assert legacy.box_counting(noise) == legacy.box_counting(ramp)
