import numpy as np
import pytest

from Pyfrontier.frontier_model import SBMDEA


def test_nonradial_projection_and_original_units():
    model = SBMDEA()
    x = np.array([[4.0, 8], [2, 8]])
    y = np.array([[1.0, 2], [1, 6]])
    model.fit(x, y, index=[12, 34], labels=["a", "b"])
    x[0, 0] = 12
    result, peer = model.result
    assert result.score == pytest.approx(0.75 / 2)
    assert not result.is_efficient
    assert result.weights == pytest.approx([0, 1])
    assert result.x_slack == pytest.approx([2, 0])
    assert result.y_slack == pytest.approx([0, 4])
    target = result.virtual_dmu
    assert target.input == pytest.approx([2, 8])
    assert target.output == pytest.approx([1, 6])
    assert result.id == 0 and target.id == 12
    assert result.label == target.label == "a"
    assert peer.is_efficient
    assert peer.score == pytest.approx(1)


@pytest.mark.parametrize(
    "frontier, scores",
    [
        ("VRS", [1, 1, 1]),
        ("CRS", [0.5, 1, 0.625]),
        ("NIRS", [0.5, 1, 1]),
        ("NDRS", [1, 1, 0.625]),
    ],
)
def test_scale_and_recovered_weights(frontier, scores):
    x = np.array([[1], [2], [4]])
    y = np.array([[1], [4], [5]])
    model = SBMDEA(frontier)
    model.fit(x, y)
    assert [r.score for r in model.result] == pytest.approx(scores)
    for r in model.result:
        assert np.dot(r.weights, x) == pytest.approx(r.virtual_dmu.input)
        assert np.dot(r.weights, y) == pytest.approx(r.virtual_dmu.output)
        if frontier in ("VRS", "NIRS"):
            assert sum(r.weights) <= 1 + 1e-7
        if frontier in ("VRS", "NDRS"):
            assert sum(r.weights) >= 1 - 1e-7


def test_convex_reference_and_unit_invariance():
    x = np.array([[3, 3], [1, 4], [4, 1]])
    y = np.array([[1], [2], [2]])
    for units in ([1, 1], [1000, 0.01]):
        model = SBMDEA()
        model.fit(x * units, y * 10)
        r = model.result[0]
        assert r.score == pytest.approx(5 / 12)
        assert r.weights[0] == pytest.approx(0)
        assert min(r.weights[1:]) > 0
        assert r.score == pytest.approx(
            (1 - np.mean(r.x_slack / r.dmu.input))
            / (1 + np.mean(r.y_slack / r.dmu.output))
        )


def test_parallel_single_input_excess():
    model = SBMDEA(n_jobs=2)
    model.fit([[4], [1]], [[2], [2]])
    assert [r.score for r in model.result] == pytest.approx([0.25, 1])


@pytest.mark.parametrize(
    "overrides",
    [
        dict(inputs=[[0], [1]]),
        dict(inputs=[[np.inf], [1]]),
        dict(outputs=[[-1], [1]]),
        dict(outputs=[[np.nan], [1]]),
        dict(outputs=[[0], [1]]),
        dict(inputs=[1, 2]),
        dict(outputs=[[], []]),
        dict(inputs=[[2]]),
        dict(labels=["only"]),
        dict(index=[0.1, 0.2]),
    ],
)
def test_invalid_data(overrides):
    data = dict(inputs=[[2], [3]], outputs=[[1], [2]])
    with pytest.raises(ValueError):
        SBMDEA().fit(**{**data, **overrides})
