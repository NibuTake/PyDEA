import numpy as np
import pytest

from Pyfrontier.frontier_model import EnvelopDEA, dynamic_analysis

X = np.array([[[4], [1], [3]], [[4], [3], [1]]])
Y = np.ones_like(X)
STOCK = X[:1]


def test_carry_limits_joint_contraction():
    model = EnvelopDEA("VRS", "in")
    for x, y in zip(X, Y):
        model.fit(x, y)
        assert model.result[0].score == pytest.approx(0.25)
    free = dynamic_analysis(X, Y, STOCK)
    fixed = dynamic_analysis(X, Y, STOCK, boundary="fixed")
    assert [p.id for p in free] == [0, 1, 2]
    assert free[0].score == pytest.approx(0.5)
    for t, row in enumerate(free[0].weights):
        np.testing.assert_allclose(row.sum(), 1)
        np.testing.assert_allclose(row @ X[t], [2])
        np.testing.assert_allclose(row @ STOCK[0], [2])
    np.testing.assert_allclose(free[0].targets, [[2]])
    assert fixed[0].score == pytest.approx(1)
    np.testing.assert_allclose(fixed[0].targets, [[4]])
    assert dynamic_analysis(X, Y, STOCK * 0)[0].score == pytest.approx(0.25)


def test_output_expansion_and_multiple_boundaries():
    x = np.ones((3, 3, 2))
    y = np.array([[[1], [4], [2]], [[1], [2], [4]], [[1], [4], [4]]])
    carry = np.array([[[4, 0], [1, 0], [3, 0]], [[2, 4], [0, 4], [2, 6]]])
    plans = dynamic_analysis(x, y, carry, orient="out")
    assert plans[0].score == pytest.approx(3)
    for p in plans:
        assert len(p.targets) == 2
        np.testing.assert_allclose(p.weights.sum(axis=1), 1)
        for t, c in enumerate(carry):
            np.testing.assert_allclose(p.targets[t], p.weights[t] @ c)
            np.testing.assert_allclose(p.targets[t], p.weights[t + 1] @ c)
        for t, obs in enumerate(y):
            assert (p.weights[t] @ obs >= p.score * obs[p.id] - 1e-6).all()


@pytest.mark.parametrize("frontier", ["CRS", "VRS", "NDRS", "NIRS"])
@pytest.mark.parametrize("orient", ["in", "out"])
def test_single_period_reduces_to_envelope(frontier, orient):
    model = EnvelopDEA(frontier, orient)
    model.fit(X[0], X[1])
    plans = dynamic_analysis(X[:1], X[1:], frontier=frontier, orient=orient)
    assert [p.score for p in plans] == pytest.approx(
        [r.score for r in model.result], abs=2e-5
    )
    assert all(p.weights.shape == (1, 3) and p.targets == () for p in plans)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        X,
        STOCK[0],
        STOCK[:, :2],
        STOCK[:, :, :0],
        -STOCK,
        STOCK * np.inf,
        STOCK * np.nan,
    ],
)
def test_invalid_carry(bad):
    with pytest.raises(ValueError, match="carry"):
        dynamic_analysis(X, Y, bad)


@pytest.mark.parametrize(
    "options", [{"boundary": "x"}, {"frontier": "x"}, {"orient": "x"}]
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        dynamic_analysis(X, Y, STOCK, **options)


@pytest.mark.parametrize("x,y", [(X[:1], Y), (X, Y[:, :2]), (X * 0, Y), (X, Y[0])])
def test_invalid_panel(x, y):
    with pytest.raises(ValueError):
        dynamic_analysis(x, y, STOCK)
