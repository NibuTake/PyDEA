import numpy as np
import pytest

from Pyfrontier.frontier_model import (
    dynamic_analysis,
    dynamic_network_analysis,
    network_analysis,
)

X = np.array([[[4], [1], [3]], [[4], [3], [1]]])
Y = np.ones_like(X)
Z = np.repeat(X[:1], 2, axis=0)


def test_final_stage_stock_constrains_initial_inputs_through_stage_links():
    for x, z, y in zip(X, Z, Y):
        assert network_analysis(x, z, y)[0].score == pytest.approx(0.25)
    free = dynamic_network_analysis(X, Y, intermediates=Z, final_carry=Z[:1])[0]
    assert free.score == pytest.approx(0.5)
    np.testing.assert_allclose(free.targets, [[2], [2], [2]])
    fixed = dynamic_network_analysis(
        X, Y, intermediates=Z, final_carry=Z[:1], boundary="fixed"
    )[0]
    assert fixed.score == pytest.approx(1)
    np.testing.assert_allclose(fixed.targets, [[4], [4], [4]])


@pytest.mark.parametrize("orient", ["in", "out"])
@pytest.mark.parametrize("link", ["free", "fixed"])
def test_one_period_matches_network(orient, link):
    plain = network_analysis(X[1], Z[1], X[0], frontier="CRS", orient=orient, link=link)
    joint = dynamic_network_analysis(
        X[1:], X[:1], intermediates=Z[1:], frontier="CRS", orient=orient, link=link
    )
    for a, b in zip(plain, joint):
        assert a.id == b.id
        assert a.score == pytest.approx(b.score)
        np.testing.assert_allclose(a.targets, b.targets)


@pytest.mark.parametrize("orient", ["in", "out"])
@pytest.mark.parametrize("boundary", ["free", "fixed"])
def test_one_stage_matches_dynamic(orient, boundary):
    plain = dynamic_analysis(X, Y, Z[:1], orient=orient, boundary=boundary)
    joint = dynamic_network_analysis(
        X, Y, carry=Z[:1], orient=orient, boundary=boundary
    )
    for a, b in zip(plain, joint):
        assert a.score == pytest.approx(b.score)
        np.testing.assert_allclose(a.targets, b.targets)
        assert b.weights.shape == (2, 3)


@pytest.mark.parametrize("orient", ["in", "out"])
@pytest.mark.parametrize("boundary", ["free", "fixed"])
@pytest.mark.parametrize("link", ["free", "fixed"])
def test_weights_and_target_order(orient, boundary, link):
    x = np.array([[[4], [1], [3]], [[2], [4], [3]], [[1], [1], [4]]])
    y = x[::-1]
    z = x + 1
    c = np.array([[[1], [0], [2]], [[2], [1], [3]]])
    d = np.concatenate([c + 1, c[::-1]], axis=2)
    plans = dynamic_network_analysis(
        x,
        y,
        intermediates=z,
        carry=c,
        final_carry=d,
        orient=orient,
        boundary=boundary,
        link=link,
    )
    for p in plans:
        for t in range(3):
            for stage in range(2):
                node = 2 * t + stage
                peers = p.reference_weights(node)
                np.testing.assert_allclose(
                    [peers.get(i, 0.0) for i in range(3)], p.weights[node], atol=1e-7
                )
        assert p.weights.shape == (6, 3)
        assert len(p.targets) == 7
        np.testing.assert_allclose(p.weights.sum(axis=1), 1, atol=1e-6)
        for t in range(3):
            a, b = p.weights[2 * t : 2 * t + 2]
            assert (
                a @ x[t] <= x[t, p.id] * (p.score if orient == "in" else 1) + 1e-6
            ).all()
            assert (
                b @ y[t] >= y[t, p.id] * (p.score if orient == "out" else 1) - 1e-6
            ).all()
            for w in (a, b):
                np.testing.assert_allclose(w @ z[t], p.targets[t], atol=1e-6)
            if link == "fixed":
                np.testing.assert_allclose(p.targets[t], z[t, p.id], atol=1e-6)
        for s, panel in enumerate([c, d]):
            for t, stock in enumerate(panel):
                v = p.targets[3 + 2 * s + t]
                for k in (t, t + 1):
                    np.testing.assert_allclose(
                        p.weights[2 * k + s] @ stock, v, atol=1e-6
                    )
                if boundary == "fixed":
                    np.testing.assert_allclose(v, stock[p.id], atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"intermediates": Z},
        {"final_carry": Z[:1]},
        {"intermediates": Z[:1], "carry": X[:1]},
        {"intermediates": Z, "carry": X},
        {"intermediates": Z, "final_carry": -X[:1]},
        {"intermediates": Z, "carry": X[:1], "boundary": "other"},
        {"intermediates": Z, "carry": X[:1], "link": "other"},
    ],
)
def test_bad_links(kwargs):
    with pytest.raises(ValueError):
        dynamic_network_analysis(X, Y, **kwargs)
