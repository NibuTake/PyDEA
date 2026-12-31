from itertools import product
from typing import Literal

import numpy as np
import pytest

from Pyfrontier.frontier_model import FDH, OrderMResult, conditional_analysis, order_m


def test_minimum_and_maximum_with_replacement():
    # (1,1), (1,3), (3,1), (3,3) are equally likely.
    assert [r.score for r in order_m([[1], [3]], [[1], [1]], 2)] == pytest.approx(
        [1.5, 0.5]
    )
    rows = order_m([[1], [1]], [[1], [3]], 2, orient="out")
    assert rows[0].score == pytest.approx(2.5)
    assert rows[1].score == pytest.approx(2.5 / 3)


@pytest.mark.parametrize("orient", ["in", "out"])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_joint_radial_factor_against_exhaustive_draws(
    orient: Literal["in", "out"], m: int
):
    x = np.array([[2, 4], [3, 2], [1, 1], [2, 4], [2, 3]], float)
    y = np.array([[3, 2], [1, 4], [4, 3], [3, 2], [3, 1]], float)
    results = order_m(x, y, m, orient=orient)
    for i, row in enumerate(results):
        if orient == "in":
            peers = tuple(j for j in range(len(x)) if all(y[j] >= y[i]))
            values = [
                min(max(x[j] / x[i]) for j in group)
                for group in product(peers, repeat=m)
            ]
        else:
            peers = tuple(j for j in range(len(x)) if all(x[j] <= x[i]))
            values = [
                max(min(y[j] / y[i]) for j in group)
                for group in product(peers, repeat=m)
            ]
        assert (row.id, row.peers) == (i, peers)
        assert row.score == pytest.approx(np.mean(values))


@pytest.mark.parametrize("orient", ["in", "out"])
def test_large_m_and_neighborhood(orient: Literal["in", "out"]):
    x, y = [[1], [2], [3], [4]], [[2], [2], [1], [4]]
    z, h = [[0, 1], [1, 1], [1, 2], [1, 1]], [1, 0]
    fdh = FDH(orient)
    fdh.fit(x, y)
    full = order_m(x, y, 10000, orient=orient)
    assert [r.score for r in full] == pytest.approx([r.score for r in fdh.results])
    local = order_m(x, y, 10**30, orient=orient, environment=z, bandwidth=h)
    expected = conditional_analysis(x, y, z, h, orient=orient, frontier="FDH")
    assert [r.score for r in local] == pytest.approx([r.result.score for r in expected])
    assert local[2] == OrderMResult(2, (2,), 1)
    assert local[1].peers == ((0, 1, 3) if orient == "in" else (0, 1))


def test_matching_precedes_draws():
    rows = order_m(
        [[1], [2], [9]], [[1]] * 3, 1, environment=[[0], [1], [2]], bandwidth=1
    )
    assert rows[0] == OrderMResult(0, (0, 1), 1.5)
    assert rows[1].score == pytest.approx(2)
    assert rows[2].score == pytest.approx(5.5 / 9)


@pytest.mark.parametrize("m", [0, -1, False, True, 1.5, 2.0, "2", None])
def test_invalid_draw_count(m):
    with pytest.raises(ValueError, match="positive integer"):
        order_m([[1]], [[1]], m)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"orient": "bad"},
        {"environment": [[1]]},
        {"bandwidth": 1},
        {"environment": [[0]], "bandwidth": -1},
        {"environment": [[0], [0]], "bandwidth": 1},
        {"environment": [[0]], "bandwidth": [0, 1]},
        {"environment": [[np.nan]], "bandwidth": 1},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        order_m([[1]], [[1]], 2, **kwargs)


@pytest.mark.parametrize("x", [[0], [[0]], [[np.inf]], [[1], [2]], []])
def test_invalid_units(x):
    with pytest.raises(ValueError):
        order_m(x, [[1]], 2)
    with pytest.raises(ValueError):
        order_m([[1]], x, 2)


def test_unrepresentable_ratio():
    with pytest.raises(ValueError, match="floating-point"):
        order_m([[1e-200], [1e200]], [[1], [1]], 1)


def test_small_probability_with_large_weight():
    x = [[1e-200], [1], [1e300], [1e300]]
    rows = order_m(
        x, [[2], [1], [1], [1]], 1100, environment=[[0], [1], [2], [2]], bandwidth=1
    )
    expected = 1e300 * 0.5**550 * 0.5**550
    assert rows[1].score == pytest.approx(expected, abs=0, rel=1e-12)
