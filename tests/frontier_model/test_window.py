from dataclasses import replace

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
            assert row.peer_position(k) == (start + k // 2, k % 2)
            assert row.result.orientation == orient
            assert row.result.score == pytest.approx(expected.score)
            assert row.result.weights == pytest.approx(expected.weights)
            assert row.result.x_slack == pytest.approx(expected.x_slack)
            assert row.result.y_slack == pytest.approx(expected.y_slack)


def test_peer_positions_in_later_window():
    panel = np.ones((3, 3, 1))
    row = window_analysis(panel, panel, 2, period_ids=["C", "B", "A"])[6]
    assert row.peer_position(0) == (1, 0)
    assert row.peer_position(2) == (1, 2)
    assert row.peer_position(np.int32(3)) == (2, 0)
    last = row.peer_position(np.uint64(5))
    assert last == (2, 2)
    assert all(type(value) is int for value in last)
    for index in (-1, 6, np.uint64(2**64 - 1)):
        with pytest.raises(IndexError):
            row.peer_position(index)
    for stop in (row.start, row.start + 4):
        with pytest.raises(ValueError):
            replace(row, stop=stop).peer_position(0)
    for invalid in (True, False, np.bool_(True), 1.0, "1", None):
        with pytest.raises(TypeError):
            row.peer_position(invalid)  # ty: ignore[invalid-argument-type]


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
    assert first.reference_weights() == {(0, 0): 1.0}
    assert second.reference_weights() == {(2, 0): 1.0}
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


@pytest.mark.parametrize(
    "width,step,starts",
    [
        (3, 2, [0, 2, 4]),
        (3, 3, [0, 3]),
        (2, np.int64(3), [0, 3, 6]),
        (1, 7, [0, 7]),
        (2, np.uint64(2**64 - 1), [0]),
        (8, 2, [0]),
    ],
)
def test_step_compares_only_complete_windows(width, step, starts):
    x = np.arange(1, 17).reshape(8, 2, 1)
    y = np.ones_like(x)
    dates = list("HGFEABCD")
    rows = window_analysis(x, y, width, step=step, period_ids=dates, unit_ids=[25, 12])
    expected = [
        r
        for r in window_analysis(x, y, width, period_ids=dates, unit_ids=[25, 12])
        if r.start in starts
    ]
    assert len(rows) == len(expected) == len(starts) * width * 2
    for row, ref in zip(rows, expected):
        assert (row.start, row.stop, row.period, row.unit) == (
            ref.start,
            ref.stop,
            ref.period,
            ref.unit,
        )
        assert row.result.id == ref.result.id
        assert row.result.score == pytest.approx(ref.result.score)
        assert row.result.weights == pytest.approx(ref.result.weights)
        assert row.peer_position(width * 2 - 1) == (ref.stop - 1, 1)


@pytest.mark.parametrize("step", [0, -1, True, False, np.bool_(True), 2.0, "1", None])
def test_invalid_step_even_for_one_window(step):
    x = np.ones((2, 1, 1))
    with pytest.raises(ValueError, match="step"):
        window_analysis(x, x, 2, step=step)


def test_reference_weights_keep_original_positions_across_gaps():
    panel = np.ones((5, 3, 1))
    row = window_analysis(
        panel, panel, 2, step=3, period_ids=list("EDCBA"), unit_ids=[91, 30, 12]
    )[6]
    weights = [0.0, 0.25, 0.5, 0.0, 0.0, 0.75]
    row = replace(row, result=replace(row.result, weights=weights))
    result = row.reference_weights(threshold=0.25)
    assert result == {(3, 2): 0.5, (4, 2): 0.75}
    result.clear()
    assert row.reference_weights() == {(3, 1): 0.25, (3, 2): 0.5, (4, 2): 0.75}
    assert row.reference_weights(threshold=0.75) == {}
    assert weights == [0.0, 0.25, 0.5, 0.0, 0.0, 0.75]
    for bad in (-1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="threshold"):
            row.reference_weights(threshold=bad)
    for invalid in ([], [0.0], [1.0, 2.0, 3.0]):
        with pytest.raises(ValueError, match="balanced"):
            replace(
                row, result=replace(row.result, weights=invalid)
            ).reference_weights()
