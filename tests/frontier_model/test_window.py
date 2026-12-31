import numpy as np
import pytest

from Pyfrontier.frontier_model import EnvelopDEA, WindowResult, window_analysis


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("frontier,orient", [("CRS", "in"), ("VRS", "out")])
def test_against_independent_fits(width, frontier, orient):
    x = np.array([[[1, 3], [4, 1]], [[3, 2], [4, 2]], [[1, 1], [2, 3]]])
    y = np.array([[[1], [2]], [[2], [4]], [[3], [2]]])
    dates = ["Q4", "Q1", "Q2"]
    names = [91, 37]
    results = window_analysis(
        x, y, width, orient=orient, frontier=frontier, period_ids=dates, unit_ids=names
    )
    assert len(results) == (4 - width) * width * 2
    for start in range(4 - width):
        stop = start + width
        model = EnvelopDEA(frontier, orient)
        model.fit(np.concatenate(x[start:stop]), np.concatenate(y[start:stop]))
        for k, expected in enumerate(model.result):
            row = results[start * width * 2 + k]
            assert isinstance(row, WindowResult)
            assert (row.start, row.stop) == (start, stop)
            assert row.period == dates[start + k // 2]
            assert row.unit == names[k % 2]
            assert row.result.id == k
            assert row.result.orientation == orient
            assert row.result.score == pytest.approx(expected.score)
            assert row.result.weights == pytest.approx(expected.weights)
            assert row.result.x_slack == pytest.approx(expected.x_slack)
            assert row.result.y_slack == pytest.approx(expected.y_slack)


def test_same_observation_changes_with_peers():
    x = np.array([[[2.0]], [[4.0]], [[1.0]]])
    rows = window_analysis(x, np.ones_like(x), 2)
    x[:] = 99
    assert [(r.period, r.unit) for r in rows] == [(0, 0), (1, 0), (1, 0), (2, 0)]
    first, second = rows[1:3]
    assert first.result.score == 0.5
    assert second.result.score == 0.25
    assert first.result.weights == [1, 0]
    assert second.result.weights == [0, 1]
    assert first.result.dmu.input[0] == second.result.dmu.input[0] == 4


@pytest.mark.parametrize("width", [0, 4, -1, True, 2.0])
def test_invalid_width(width):
    with pytest.raises(ValueError, match="width"):
        window_analysis(np.ones((3, 2, 1)), np.ones((3, 2, 1)), width)


@pytest.mark.parametrize(
    "kw",
    [
        {"unit_ids": ["a", "a"]},
        {"period_ids": ["x"]},
        {"unit_ids": "ab"},
        {"unit_ids": [[1], [2]]},
        {"frontier": "bad"},
        {"orient": "bad"},
    ],
)
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        window_analysis(np.ones((2, 2, 1)), np.ones((2, 2, 1)), 1, **kw)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 2)),
        np.empty((2, 2, 0)),
        np.ones((1, 2, 1)),
        np.ones((2, 1, 1)),
        np.zeros((2, 2, 1)),
        np.full((2, 2, 1), np.nan),
        np.full((2, 2, 1), np.inf),
        -np.ones((2, 2, 1)),
    ],
)
def test_invalid_data(bad):
    with pytest.raises(ValueError):
        window_analysis(np.ones((2, 2, 1)), bad, 1)
