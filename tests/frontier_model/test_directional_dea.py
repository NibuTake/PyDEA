from dataclasses import replace

import numpy as np
import pytest

from Pyfrontier.frontier_model import DirectionalDEA, EnvelopDEA


def test_reduce_one_input_with_a_fixed_output():
    model = DirectionalDEA()
    x = np.array([[120, 9], [80, 8], [60, 14]])
    y = np.ones((3, 1))
    model.fit(x, y, [1, 0], [0], index=[42, 55, 77], labels=["a", "b", "c"])
    result = model.result[0]
    assert result.score == pytest.approx(40 + 20 / 6)
    assert result.weights == pytest.approx([0, 5 / 6, 1 / 6])
    assert result.reference_weights() == pytest.approx({1: 5 / 6, 2: 1 / 6})
    assert result.reference_weights(threshold=0.5) == pytest.approx({1: 5 / 6})
    target = result.virtual_dmu
    assert target.input == pytest.approx([80 - 20 / 6, 9])
    assert target.output == pytest.approx([1])
    assert target.id == 42 and result.id == 0
    assert target.label == result.label == "a"
    assert model.result[1].score == pytest.approx(0, abs=1e-7)


def test_target_does_not_include_slacks():
    model = DirectionalDEA()
    model.fit([[2], [1]], [[1], [3]], [1], [0])
    result = model.result[0]
    assert result.weights == pytest.approx([0, 1])
    assert result.reference_weights() == {1: 1.0}
    assert result.virtual_dmu.output == pytest.approx([1])


def test_reference_weights_preserve_nonunit_intensities():
    model = DirectionalDEA("CRS")
    model.fit([[3], [1], [2]], [[2], [1], [1]], [1], [0])
    row = model.result[0]
    selected = row.reference_weights()
    assert selected == pytest.approx({1: 2.0})
    selected.clear()
    assert row.reference_weights() == pytest.approx({1: 2.0})
    assert row.reference_weights(threshold=row.weights[1]) == {}
    sparse = replace(row, weights=[0.25, 0.0, 0.75])
    assert sparse.reference_weights(threshold=0.25) == {2: 0.75}
    for bad in (-1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="threshold"):
            row.reference_weights(threshold=bad)


def test_simultaneous_change_and_direction_scaling():
    model = DirectionalDEA()
    model.fit([[3], [3], [1]], [[1], [1], [3]], [[1], [2], [0]], [[2], [4], [1]])
    assert [r.score for r in model.result] == pytest.approx([1, 0.5, 0], abs=1e-7)
    for r in model.result[:2]:
        assert r.virtual_dmu.input == pytest.approx([2])
        assert r.virtual_dmu.output == pytest.approx([3])


@pytest.mark.parametrize("frontier", ["VRS", "CRS", "NIRS", "NDRS"])
def test_proportional_input_direction_matches_envelopment(frontier):
    x = np.array([[1.0], [3.0], [4.0]])
    y = np.array([[1.0], [2.0], [4.0]])
    radial = EnvelopDEA(frontier, "in")
    radial.fit(x, y)
    directional = DirectionalDEA(frontier)
    directional.fit(x, y, x, [0])
    for r, d in zip(radial.result, directional.result):
        assert d.score == pytest.approx(1 - r.score, abs=1e-6)
        assert np.all(np.dot(d.weights, x) <= d.virtual_dmu.input + 1e-6)
        assert np.all(np.dot(d.weights, y) >= d.virtual_dmu.output - 1e-6)


@pytest.mark.parametrize(
    "frontier, expected",
    [("CRS", [1, 0, 3]), ("VRS", [0, 0, 0]), ("NIRS", [1, 0, 0]), ("NDRS", [0, 0, 3])],
)
def test_output_only_returns_to_scale(frontier, expected):
    model = DirectionalDEA(frontier)
    model.fit([[1], [2], [4]], [[1], [4], [5]], [0], [1])
    assert [r.score for r in model.result] == pytest.approx(expected, abs=1e-7)


def test_unbounded_output_direction():
    with pytest.raises(RuntimeError, match="Unbounded"):
        DirectionalDEA("CRS").fit([[0]], [[1]], [0], [1])


@pytest.mark.parametrize(
    "override",
    [
        dict(inputs=[]),
        dict(outputs=[[1]]),
        dict(inputs=[[1], [-1]]),
        dict(outputs=[[1], [np.nan]]),
        dict(gx=[np.inf]),
        dict(gy=[-1]),
        dict(gx=[[1]]),
        dict(gy=[1, 1]),
        dict(gx=[[1], [0]]),
        dict(index=[3]),
        dict(labels=["a"]),
    ],
)
def test_invalid_arguments(override):
    args = dict(inputs=[[1], [2]], outputs=[[1], [1]], gx=[1], gy=[0])
    args.update(override)
    with pytest.raises(ValueError):
        DirectionalDEA().fit(**args)


def test_parallel_results_keep_unit_order_and_snapshot_inputs():
    x = np.array([[4.0], [2.0]])
    gx = np.array([1.0])
    model = DirectionalDEA(n_jobs=2)
    model.fit(x, [[1], [1]], gx, [0], labels=["first", "second"])
    x[0, 0] = 9
    gx[0] = 3
    assert [r.label for r in model.result] == ["first", "second"]
    assert [r.score for r in model.result] == pytest.approx([2, 0], abs=1e-7)
    assert model.result[0].virtual_dmu.input == pytest.approx([2])
