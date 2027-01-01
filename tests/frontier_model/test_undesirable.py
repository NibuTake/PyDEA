from dataclasses import replace

import numpy as np
import pytest

from Pyfrontier.domain import FrontierType
from Pyfrontier.frontier_model import UndesirableResult, undesirable_analysis


def test_nonuniform_abatement():
    rows = undesirable_analysis(
        [[2], [3], [1]], [[1], [2], [0]], [[2], [2], [2]], gx=[0], gy=[0], gb=[1]
    )
    assert all(isinstance(row, UndesirableResult) for row in rows)
    a = rows[0]
    assert a.score == pytest.approx(1)
    assert a.active == pytest.approx([0, 0.5, 0])
    assert a.inactive == pytest.approx([0, 0, 0.5])
    assert a.reference_weights() == pytest.approx({1: 0.5, 2: 0.5})
    assert a.input_target == (2,)
    assert a.good_target == (1,)
    assert a.bad_target == pytest.approx([1])


def test_reference_weights_filter_after_combining_both_components():
    row = UndesirableResult(
        0,
        0.0,
        (0.125, 0.25, 0.0, 0.25),
        (0.125, 0.125, 0.375, 0.0),
        (1.0,),
        (1.0,),
        (1.0,),
    )
    selected = row.reference_weights(threshold=0.25)
    assert selected == {1: 0.375, 2: 0.375}
    selected.clear()
    assert row.reference_weights() == {0: 0.25, 1: 0.375, 2: 0.375, 3: 0.25}
    assert row.reference_weights(threshold=0.375) == {}
    for bad in (-1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="threshold"):
            row.reference_weights(threshold=bad)
    with pytest.raises(ValueError, match="inactive weight"):
        replace(row, inactive=(0.0,)).reference_weights()


def test_bad_output_equality_prevents_free_disposal():
    rows = undesirable_analysis(
        [[1], [1]], [[1], [2]], [[2], [0]], gx=[0], gy=[1], gb=[0]
    )
    assert rows[0].score == pytest.approx(0, abs=1e-7)


def test_good_and_bad_change_together():
    rows = undesirable_analysis(
        [[1], [1]], [[1], [3]], [[3], [1]], gx=[0], gy=[1], gb=[1]
    )
    assert rows[0].score == pytest.approx(2)
    assert rows[0].good_target == pytest.approx([3])
    assert rows[0].bad_target == pytest.approx([1])
    assert rows[1].score == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("frontier", ["VRS", "CRS", "NIRS", "NDRS"])
def test_reconstruct_feasible_plan(frontier: FrontierType):
    x = np.array([[4.0, 2.0], [1.0, 1.0], [1.0, 1.0]])
    y = np.array([[1.0, 2.0], [2.0, 3.0], [1.0, 2.0]])
    b = np.array([[4.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    gx = np.array([[1, 1], [0, 1], [0, 0]])
    gy = np.array([1, 0])
    gb = np.array([[3, 0], [1, 0], [0, 1]])
    rows = undesirable_analysis(x, y, b, gx=gx, gy=gy, gb=gb, frontier=frontier)
    assert len(rows) == 3
    assert rows[0].score == pytest.approx(1)
    assert rows[2].score == pytest.approx(0, abs=1e-7)
    for i, row in enumerate(rows):
        assert row.id == i
        a, d = np.array(row.active), np.array(row.inactive)
        assert min(a) >= -1e-7 and min(d) >= -1e-7
        weights = row.reference_weights()
        assert [weights.get(k, 0) for k in range(len(x))] == pytest.approx(
            a + d, abs=1e-7
        )
        assert row.input_target == pytest.approx(x[i] - row.score * gx[i])
        assert row.good_target == pytest.approx(y[i] + row.score * gy)
        assert row.bad_target == pytest.approx(b[i] - row.score * gb[i])
        assert ((a + d) @ x <= np.array(row.input_target) + 1e-6).all()
        assert (a @ y >= np.array(row.good_target) - 1e-6).all()
        np.testing.assert_allclose(a @ b, row.bad_target, atol=1e-6)
        if frontier in ("VRS", "NDRS"):
            assert (a + d).sum() >= 1 - 1e-6
        if frontier in ("VRS", "NIRS"):
            assert (a + d).sum() <= 1 + 1e-6


@pytest.mark.parametrize(
    ("frontier", "score"), [("VRS", 0), ("NIRS", 0), ("CRS", 1), ("NDRS", 1)]
)
def test_scale_limit_on_expansion(frontier: FrontierType, score: float):
    rows = undesirable_analysis(
        [[2], [1]], [[1], [1]], [[0], [0]], gx=[0], gy=[1], gb=[0], frontier=frontier
    )
    assert rows[0].score == pytest.approx(score, abs=1e-7)


@pytest.mark.parametrize(
    ("frontier", "score"), [("VRS", 0), ("NDRS", 0), ("CRS", 1), ("NIRS", 1)]
)
def test_scale_limit_on_contraction(frontier: FrontierType, score: float):
    rows = undesirable_analysis(
        [[2], [2]], [[1], [2]], [[1], [2]], gx=[1], gy=[0], gb=[0], frontier=frontier
    )
    assert rows[0].score == pytest.approx(score, abs=1e-7)


def test_unbounded_output():
    with pytest.raises(RuntimeError, match="Unbounded"):
        undesirable_analysis(
            [[0]], [[1]], [[0]], gx=[0], gy=[1], gb=[0], frontier="CRS"
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"frontier": "bad"},
        {"inputs": [1, 1]},
        {"inputs": [[np.nan], [1]]},
        {"good_outputs": [[-1], [2]]},
        {"bad_outputs": [[np.inf], [1]]},
        {"bad_outputs": [[], []]},
        {"bad_outputs": [[0]]},
        {"good_outputs": [[0]]},
        {"gx": [1, 1]},
        {"gy": [-1]},
        {"gb": [[1]]},
        {"gb": [np.nan]},
        {"gb": [0]},
        {"gb": [[0], [1]]},
    ],
)
def test_invalid(overrides):
    with pytest.raises(ValueError):
        undesirable_analysis(
            overrides.get("inputs", [[1], [1]]),
            overrides.get("good_outputs", [[1], [1]]),
            overrides.get("bad_outputs", [[1], [1]]),
            gx=overrides.get("gx", [0]),
            gy=overrides.get("gy", [0]),
            gb=overrides.get("gb", [1]),
            frontier=overrides.get("frontier", "VRS"),
        )
