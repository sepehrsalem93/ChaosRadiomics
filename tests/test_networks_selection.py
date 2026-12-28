from itertools import product

import numpy as np
import pytest
from sklearn.datasets import make_classification

from roi_complexity import selection as sel
from roi_complexity.networks import LMNetwork, MatlabKNN, MatlabSVM


@pytest.fixture(scope="module")
def xy():
    x, y = make_classification(
        200, 8, n_informative=3, n_redundant=0, class_sep=1.5, random_state=0
    )
    return x, y


@pytest.mark.parametrize("kind", ["patternnet", "feedforwardnet"])
def test_jacobian_against_finite_differences(xy, kind):
    x, y = xy
    net = LMNetwork(kind, epochs=2).fit(x, y)
    th, z = net.coef_, net._scale(x[:4])
    jac = net._jacobian(th, net._forward(th, z))
    for i in np.random.default_rng(0).integers(len(th), size=40):
        e = np.zeros(len(th))
        e[i] = 1e-6
        num = (net._forward(th + e, z)[-1] - net._forward(th - e, z)[-1])[:, 0] / 2e-6
        np.testing.assert_allclose(jac[:, i], num, atol=1e-7)


def test_network_solves_xor():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (400, 2))
    y = np.where(x[:, 0] * x[:, 1] > 0, "a", "b")
    for kind in ("patternnet", "feedforwardnet", "fitnet"):
        net = LMNetwork(kind, random_state=1).fit(x[:300], y[:300])
        assert (net.predict(x[300:]) == y[300:]).mean() > 0.9, kind


def test_training_error_never_increases_and_is_reproducible(xy):
    x, y = xy
    a, b = (LMNetwork(random_state=3).fit(x, y) for _ in range(2))
    assert (np.diff(a.history_) < 0).all()
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_validation_split_stops_early(xy):
    x, y = xy
    full, held = (LMNetwork(validation=v).fit(x, y) for v in (False, True))
    assert full.history_[-1] < 1e-6 < held.history_[-1]


def test_network_limits(xy):
    x, _ = xy
    with pytest.raises(ValueError, match="two classes"):
        LMNetwork().fit(x, np.arange(200) % 3)
    x = x.copy()
    x[:, 2] = 7  # constant column is ignored
    LMNetwork().fit(x, np.arange(200) % 2).predict(x)


def test_matlab_wrappers(xy):
    x, y = xy
    for m in (MatlabSVM(), MatlabKNN()):
        assert (m.fit(x[:150], y[:150]).predict(x[150:]) == y[150:]).mean() > 0.8
    assert MatlabKNN().fit(x, y).scale_[0] == pytest.approx(x[:, 0].std(ddof=1))


def test_non_dominated_sort_against_brute_force():
    c = np.random.default_rng(0).integers(0, 6, (60, 2)).astype(float)
    rank, left, level = np.full(60, -1), set(range(60)), 0
    while left:
        front = [
            i for i in left if not any((c[j] <= c[i]).all() and (c[j] < c[i]).any() for j in left)
        ]
        rank[front] = level
        left -= set(front)
        level += 1
    np.testing.assert_array_equal(sel.non_dominated_sort(c), rank)


def test_crowding_distance():
    c = np.array([[0, 4], [1, 2], [2, 1], [4, 0]], float)
    d = sel.crowding_distance(c, np.zeros(4, int))
    assert np.isinf(d[[0, 3]]).all()
    np.testing.assert_allclose(d[1:3], [2 / 4 + 3 / 4, 3 / 4 + 2 / 4])


def test_nsga2_finds_the_exact_front():
    weight = np.array([5, 3, 2, 1, 0.5, 0.2, 0.1, 0.05])

    def error(m):
        return float(weight[~m].sum() + 0.3 * (m[0] and m[1]))

    best = {}
    for bits in product([False, True], repeat=8):
        m = np.array(bits)
        if m.any():
            best[m.sum()] = min(best.get(m.sum(), np.inf), error(m))
    front, history, _ = sel.nsga2(error, 8, seed=0, iterations=40)
    assert {k: pytest.approx(e) for k, e, _ in front} == best
    assert (np.diff(history) <= 0).all()


@pytest.mark.parametrize("method", ["ga", "pso", "wwo"])
def test_single_objective_methods_find_the_informative_features(method):
    target = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0], bool)

    def error(m):
        return (1 + (m != target).sum()) / 11

    mask, history, _ = getattr(sel, method)(error, 10, seed=1, iterations=60)
    assert (mask != target).sum() <= 1
    assert (np.diff(history) <= 0).all()


@pytest.mark.parametrize("objective", ["network", "knn", "logistic"])
def test_select_features(xy, objective):
    x, y = xy
    kw = dict(objective=objective, n_features=4, pop_size=10, iterations=4)
    a, b = (sel.select_features(x, y, "nsga2", seed=1, **kw) for _ in range(2))
    np.testing.assert_array_equal(a.mask, b.mask)
    assert 1 <= a.mask.sum() <= 4 or a.mask.sum() == a.front[0][0]


def test_pick_from_front():
    f = [(k, e, None) for k, e in ((2, 0.5), (4, 0.11), (7, 0.1))]
    assert sel.pick_from_front(f, 5)[0] == 4
    assert sel.pick_from_front(f, 1)[0] == 2
    assert sel.pick_from_front(f)[0] == 4
