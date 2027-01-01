import numpy as np
import pytest

from Pyfrontier.frontier_model import EnvelopDEA, network_analysis

X = np.array([[6], [2], [3]])
Z = np.array([[2], [4], [1]])
Y = np.array([[2], [1], [3]])


def test_free_and_fixed_match_independent_single_flow_crs_stages():
    first = EnvelopDEA("CRS", "in")
    second = EnvelopDEA("CRS", "in")
    first.fit(X, Z)
    second.fit(Z, Y)
    free = network_analysis(X, Z, Y, frontier="CRS")
    fixed = network_analysis(X, Z, Y, frontier="CRS", link="fixed")
    assert [p.id for p in free] == [0, 1, 2]
    for i, (a, b) in enumerate(zip(first.result, second.result)):
        assert free[i].score == pytest.approx(a.score * b.score, abs=2e-5)
        assert fixed[i].score == pytest.approx(a.score, abs=2e-5)
        np.testing.assert_allclose(fixed[i].targets[0], Z[i])
    assert free[0].score == pytest.approx(1 / 18)
    np.testing.assert_allclose(free[0].targets[0], [2 / 3])
    np.testing.assert_allclose(free[0].weights, [[0, 1 / 6, 0], [0, 0, 2 / 3]])
    assert free[0].reference_weights(0) == pytest.approx({1: 1 / 6})
    assert free[0].reference_weights(1) == pytest.approx({2: 2 / 3})
    out = network_analysis(X, Z, Y, frontier="CRS", orient="out")
    assert out[0].score == pytest.approx(18)
    assert network_analysis(X, Z, Y, frontier="CRS", orient="out", link="fixed")[
        0
    ].score == pytest.approx(3)


@pytest.mark.parametrize("frontier", ["CRS", "VRS", "NIRS", "NDRS"])
@pytest.mark.parametrize("orient", ["in", "out"])
@pytest.mark.parametrize("link", ["free", "fixed"])
def test_feasible_plan(frontier, orient, link):
    x = np.column_stack([X, [1, 5, 7]])
    z = np.column_stack([Z, [1, 3, 2]])
    y = np.column_stack([Y, [3, 3, 5]])
    for p in network_analysis(x, z, y, frontier=frontier, orient=orient, link=link):
        a, b = p.weights
        assert p.weights.min() >= -1e-7
        if frontier in ("NIRS", "VRS"):
            assert (p.weights.sum(axis=1) <= 1 + 1e-6).all()
        if frontier in ("NDRS", "VRS"):
            assert (p.weights.sum(axis=1) >= 1 - 1e-6).all()
        np.testing.assert_allclose(a @ z, b @ z, atol=1e-6)
        np.testing.assert_allclose(p.targets[0], b @ z, atol=1e-6)
        if link == "fixed":
            np.testing.assert_allclose(p.targets[0], z[p.id], atol=1e-6)
        assert (a @ x <= x[p.id] * (p.score if orient == "in" else 1) + 1e-6).all()
        assert (b @ y >= y[p.id] * (p.score if orient == "out" else 1) - 1e-6).all()


def test_vrs_prevents_combining_incompatible_peers():
    # The cheapest first stage produces 4. The only stage consuming 4
    # produces 1, below the required 2. Meeting both forces a mixture.
    result = network_analysis(X, Z, Y)[0]
    assert result.score == pytest.approx((0.5 * 2 + 0.5 * 3) / 6)
    np.testing.assert_allclose(result.targets[0], [2.5])
    scaled = network_analysis(X * 1e6, Z * 1e-8, Y * 0.001)[0]
    assert scaled.score == pytest.approx(result.score)
    np.testing.assert_allclose(scaled.targets[0], [2.5e-8])


@pytest.mark.parametrize(
    "args",
    [
        (X[:2], Z, Y),
        (X, Z[:2], Y),
        (X, Z, Y[:2]),
        (X[:, 0], Z, Y),
        (X, np.empty((3, 0)), Y),
        (X, Z, Y[None]),
        (X * 0, Z, Y),
        (X, -Z, Y),
        (X, Z, np.full(Y.shape, np.nan)),
        (X, np.full(Z.shape, np.inf), Y),
    ],
)
def test_invalid_data(args):
    with pytest.raises(ValueError):
        network_analysis(*args)


@pytest.mark.parametrize(
    "options", [{"link": "other"}, {"orient": "sideways"}, {"frontier": "RTS"}]
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        network_analysis(X, Z, Y, **options)
