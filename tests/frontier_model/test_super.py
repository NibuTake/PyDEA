import numpy as np
import pytest

from Pyfrontier.frontier_model import EnvelopDEA, super_efficiency


@pytest.mark.parametrize(
    "orient,expected",
    [("in", [0.5, 2.0, 0.25]), ("out", [2.0, 0.5, 4.0])],
)
def test_leave_one_out_scores_and_row_identity(orient, expected):
    pairs = super_efficiency(
        [[2], [1], [4]],
        np.ones((3, 1)),
        orient,
        index=np.array([9, 3, 5]),
        labels=np.array(["B", "A", "C"]),
    )
    assert [rank for _, rank in pairs] == [2, 1, 3]
    rows = [r for r, _ in pairs]
    assert [row.score for row in rows] == pytest.approx(expected)
    assert [row.id for row in rows] == [0, 1, 2]
    assert [row.dmu.id for row in rows] == [9, 3, 5]
    assert [row.label for row in rows] == ["B", "A", "C"]
    assert [row.dmu.label for row in rows] == ["B", "A", "C"]
    assert all(row.orientation == orient for row in rows)
    assert rows[1].weights == pytest.approx([1 if orient == "in" else 0.5, 0])


@pytest.mark.parametrize("orient", ["in", "out"])
def test_competition_ranks_on_two_extreme_units(orient):
    pairs = super_efficiency([[1, 3], [3, 1], [2, 2], [4, 4]], np.ones((4, 1)), orient)
    assert [rank for _, rank in pairs] == [1, 1, 3, 4]
    assert [r.score for r, _ in pairs] == pytest.approx(
        [2, 2, 1, 0.5] if orient == "in" else [0.5, 0.5, 1, 2]
    )


def test_excludes_only_one_of_two_duplicates():
    pairs = super_efficiency([[1], [1], [2]], [[1], [1], [1]], frontier="VRS")
    assert [(r.score, rank) for r, rank in pairs] == [(1, 1), (1, 1), (0.5, 3)]


def test_no_ranking_if_a_vrs_target_is_infeasible():
    with pytest.raises(RuntimeError, match=r"row 1.*Infeasible"):
        super_efficiency([[1], [2]], [[1], [2]], frontier="VRS")


def test_needs_a_peer():
    with pytest.raises(ValueError, match="at least two"):
        super_efficiency([[1]], [[1]])
    with pytest.raises(ValueError, match="at least two"):
        EnvelopDEA("CRS", "in", super_efficiency=True).fit(
            np.ones((1, 1)), np.ones((1, 1))
        )


def test_invalid_arguments():
    with pytest.raises(ValueError, match="orient"):
        super_efficiency([[1], [2]], [[1], [1]], "bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="positive"):
        super_efficiency([[1], [0]], [[1], [1]])
    with pytest.raises(ValueError, match="same number"):
        super_efficiency([[1], [2]], [[1]])
