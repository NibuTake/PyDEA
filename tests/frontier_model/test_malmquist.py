import numpy as np
import pytest

from Pyfrontier.frontier_model import MalmquistResult, malmquist_index


def test_frontier_growth_and_catch_up():
    x = np.full((2, 2, 1), 10)
    y = np.array([[[10], [5]], [[12], [9]]])
    a, b = malmquist_index(x, y, period_ids=["Q4", "Q1"], unit_ids=[100, 40])
    assert isinstance(b, MalmquistResult)
    assert (b.previous_period, b.period, b.unit) == ("Q4", "Q1", 40)
    assert a.efficiency_change == pytest.approx(1)
    assert a.technical_change == pytest.approx(1.2)
    assert a.d01 == pytest.approx(1.2)
    assert b.productivity_change == pytest.approx(1.8)
    assert b.efficiency_change == pytest.approx(1.5)
    assert b.technical_change == pytest.approx(1.2)
    assert b.technical_change_factors == pytest.approx((1.2, 1.2))
    assert (b.d00, b.d01, b.d10, b.d11) == pytest.approx((0.5, 0.9, 5 / 12, 0.75))


def test_frontier_can_retreat_and_advance_at_different_output_mixes():
    x = np.ones((2, 2, 1))
    y = np.array([[[2, 1], [4, 2]], [[1, 6], [2, 8]]])
    row = malmquist_index(x, y, period_ids=["Z", "A"], unit_ids=[12, 3])[0]
    assert (row.d00, row.d01, row.d10, row.d11) == pytest.approx((0.5, 3, 1, 0.75))
    # The maximum feasible output multipliers change from 2 to 1 at
    # the old mix and from 1/3 to 4/3 at the new mix.
    assert row.technical_change_factors == pytest.approx((0.5, 4))
    assert row.technical_change == pytest.approx(np.sqrt(2))
    reverse = malmquist_index(x, y[::-1])[0]
    assert reverse.technical_change_factors == pytest.approx((0.25, 2))


def test_single_peer_with_different_binding_dimensions():
    x = np.array([[[1.0, 2.0]], [[4.0, 1.0]]])
    y = np.array([[[3.0, 1.0]], [[2.0, 4.0]]])
    (p,) = malmquist_index(x, y)
    # Cross-period intensities are bounded by different inputs.
    assert (p.d00, p.d01, p.d10, p.d11) == pytest.approx((1, 8, 6, 1))
    assert p.efficiency_change == pytest.approx(1)
    assert p.technical_change == pytest.approx(np.sqrt(8 / 6))
    assert p.technical_change_factors == pytest.approx((1 / 6, 8))
    (reverse,) = malmquist_index(x[::-1] * [10, 1e-5], y[::-1] * [1e4, 0.1])
    assert reverse.productivity_change * p.productivity_change == pytest.approx(1)


def test_multiple_periods_changing_peers_and_decline():
    x = np.array([[1.0, 3.0, 1.0], [2.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    y = np.array([[2.0, 3.0, 0.5], [1.0, 1.0, 0.6], [1.0, 1.0, 0.6]])
    productivity = y / x
    best = productivity.max(axis=1)
    rows = malmquist_index(x[:, :, None], y[:, :, None])
    assert len(rows) == 6
    for k, p in enumerate(rows):
        t, j = divmod(k, 3)
        assert (p.previous_period, p.period, p.unit) == (t, t + 1, j)
        assert p.productivity_change == pytest.approx(
            productivity[t + 1, j] / productivity[t, j]
        )
        assert p.technical_change == pytest.approx(best[t + 1] / best[t])
        earlier, later = p.technical_change_factors
        assert np.sqrt(earlier * later) == pytest.approx(p.technical_change)
        assert p.efficiency_change * p.technical_change == pytest.approx(
            p.productivity_change
        )
    assert rows[2].efficiency_change > 1 and rows[2].technical_change < 1


def test_convex_combination_on_one_period_frontier():
    x = np.array([[[1, 3], [3, 1], [3, 3]], [[1, 3], [3, 1], [2, 2]]])
    y = np.ones((2, 3, 1))
    c = malmquist_index(x, y)[2]
    assert (c.d00, c.d11) == pytest.approx((2 / 3, 1))
    assert c.efficiency_change == pytest.approx(1.5)
    assert c.technical_change == pytest.approx(1)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((1, 2, 1)),
        np.ones((2, 1, 1)),
        np.empty((2, 2, 0)),
        np.ones((2, 2)),
        np.zeros((2, 2, 1)),
        np.full((2, 2, 1), np.inf),
        np.full((2, 2, 1), np.nan),
        -np.ones((2, 2, 1)),
    ],
)
def test_panel_validation(bad):
    with pytest.raises(ValueError):
        malmquist_index(np.ones((2, 2, 1)), bad)


def test_no_adjacent_pairs():
    with pytest.raises(ValueError, match="two periods"):
        malmquist_index([[[1]]], [[[1]]])


@pytest.mark.parametrize(
    "kwargs", [{"period_ids": [1, 1]}, {"unit_ids": ["A"]}, {"period_ids": "ab"}]
)
def test_identifiers(kwargs):
    a = np.ones((2, 2, 1))
    with pytest.raises(ValueError):
        malmquist_index(a, a, **kwargs)
