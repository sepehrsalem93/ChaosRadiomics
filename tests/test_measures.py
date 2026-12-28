"""Estimators against systems with known answers."""

import numpy as np
import pytest

from roi_complexity import chaos, entropy, fractal, texture


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def logistic(n=1300):
    x = np.empty(n + 200)
    x[0] = 0.3
    for i in range(n + 199):
        x[i + 1] = 4 * x[i] * (1 - x[i])
    return x[200:]


def henon(n=2500):
    a, b, out = 0.1, 0.1, []
    for _ in range(n + 500):
        a, b = 1 - 1.4 * a * a + b, 0.3 * a
        out.append(a)
    return np.array(out[500:])


def koch(order):
    p = np.array([0, 0.5 + 0.8660254j, 1, 0])
    for _ in range(order):
        a, d = p[:-1], np.diff(p) / 3
        p = np.column_stack([a, a + d, a + d + d * np.exp(1j * np.pi / 3), a + 2 * d]).ravel()
        p = np.append(p, 0)
    return np.column_stack([p.real, p.imag])


def test_logistic_map_exponent_is_ln2():
    x = logistic()
    assert chaos.largest_lyapunov(x, 1, 1, horizon=3, theiler=5) == pytest.approx(
        np.log(2), abs=0.03
    )
    assert chaos.lyapunov_spectrum(x, 1, 1)[0] == pytest.approx(np.log(2), abs=0.03)


def test_henon_exponent_and_ks_entropy():
    s = chaos.lyapunov_spectrum(henon(), 2, 1)
    assert s[0] == pytest.approx(0.419, abs=0.02)
    assert s[1] == pytest.approx(-1.623, abs=0.12)
    assert chaos.ks_entropy(s) == pytest.approx(s[0])


@pytest.mark.parametrize("periodic", [True, False])
def test_regular_contour_scores_below_irregular_one(periodic, rng):
    t = np.arange(256) * 2 * np.pi / 256
    regular = np.cos(2 * t) + 0.3 * np.cos(3 * t)
    ph = rng.uniform(0, 2 * np.pi, 24)
    irregular = sum(np.cos(k * t + ph[k]) / k for k in range(3, 24))
    kw = dict(m=3, tau=4, periodic=periodic)
    # Not exactly zero: see the bias note in largest_lyapunov.
    assert chaos.largest_lyapunov(regular, **kw) < 0.12
    assert chaos.largest_lyapunov(irregular, **kw) > 0.15
    assert chaos.lyapunov_spectrum(regular, **kw)[0] < 0.06
    assert chaos.lyapunov_spectrum(irregular, **kw)[0] > 0.06


def test_automatic_embedding():
    x = np.sin(np.arange(1000) * 2 * np.pi / 40)
    assert 5 <= chaos.optimal_delay(x) <= 15  # a quarter period is 10
    assert chaos.embedding_dimension(x, 10) == 2


def test_contour_box_counting():
    t = np.linspace(0, 2 * np.pi, 2000)
    circle = np.column_stack([np.cos(t), np.sin(t)])
    assert fractal.contour_box_counting_fd(circle) == pytest.approx(1.0, abs=0.03)
    k = fractal.contour_box_counting_fd(koch(6))
    assert k == pytest.approx(np.log(4) / np.log(3), abs=0.03)


def test_series_dimensions(rng):
    w = rng.normal(size=5000)
    assert fractal.higuchi_fd(w) == pytest.approx(2.0, abs=0.03)
    assert fractal.higuchi_fd(np.cumsum(w)) == pytest.approx(1.5, abs=0.06)
    assert fractal.higuchi_fd(np.arange(500.0)) == pytest.approx(1.0, abs=0.01)
    assert fractal.petrosian_fd(np.arange(500.0)) == 1.0
    assert fractal.katz_fd(np.arange(500.0)) == pytest.approx(1.0)


def test_katz_contour_ignores_scale():
    c = koch(4)
    assert fractal.katz_contour_fd(c * 50) == pytest.approx(fractal.katz_contour_fd(c))


def test_differential_box_counting_ranks_roughness():
    def surface(h, n=128):
        f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n))
        f[0, 0] = 1
        z = np.fft.fft2(np.random.default_rng(1).normal(size=(n, n))) * f ** -(h + 1)
        return np.real(np.fft.ifft2(z))

    d = [fractal.differential_box_counting_fd(surface(h)) for h in (0.8, 0.5, 0.2)]
    assert 2 <= d[0] < d[1] < d[2] <= 3


def test_entropy_against_direct_definition(rng):
    x = rng.normal(size=300)
    tol = 0.2 * x.std(ddof=1)

    def count(m, n):
        e = np.column_stack([x[i : i + n] for i in range(m)])
        return (np.abs(e[:, None] - e[None]).max(-1) <= tol).sum(1)

    a, b = count(3, 298) - 1, count(2, 298) - 1
    assert entropy.sample_entropy(x) == pytest.approx(np.log(b.sum() / a.sum()))
    phi = np.log(count(2, 299) / 299).mean() - np.log(count(3, 298) / 298).mean()
    assert entropy.approximate_entropy(x) == pytest.approx(phi)


def test_entropy_orders_noise_above_sine(rng):
    s, w = np.sin(np.arange(1000) * 0.1), rng.normal(size=1000)
    for f in (entropy.sample_entropy, entropy.approximate_entropy, entropy.permutation_entropy):
        assert f(s) < f(w)
    assert entropy.permutation_entropy(np.arange(50.0)) == 0
    assert entropy.permutation_entropy(w) == pytest.approx(1, abs=0.01)


def test_sample_entropy_2d_orders_texture(rng):
    from scipy.ndimage import gaussian_filter

    z = rng.normal(size=(64, 64))
    smooth, rough = gaussian_filter(z, 3), gaussian_filter(z, 1)
    assert entropy.sample_entropy_2d(smooth) < entropy.sample_entropy_2d(rough)


def test_glcm_matches_scikit_image(rng):
    from skimage.feature import graycomatrix, graycoprops

    q = rng.integers(0, 8, (20, 24))
    ours = texture.haralick(texture.glcm(q, 8, (0, 1)))
    g = graycomatrix(q.astype(np.uint8), [1], [0], 8, symmetric=True, normed=True)
    assert ours["contrast"] == pytest.approx(graycoprops(g, "contrast")[0, 0])
    assert ours["correlation"] == pytest.approx(graycoprops(g, "correlation")[0, 0])
    assert ours["energy"] == pytest.approx(graycoprops(g, "ASM")[0, 0])
