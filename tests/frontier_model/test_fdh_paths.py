import numpy as np
import pytest

from Pyfrontier.frontier_model import FDH, fdh_paths


def test_radial_score_one_with_slack_is_not_a_first_layer():
    x, y = [[1, 3], [1, 1]], [[1], [1]]
    model = FDH()
    model.fit(x, y)
    assert model.results[0].score == 1
    assert fdh_paths(x, y)[0].path == (0, 1)


def test_output_only_improvement_and_duplicate_tie():
    rows = fdh_paths([[2]] * 4, [[1, 1], [1, 2], [1, 2], [3, 2]])
    assert rows[0].path == (0, 1, 3)
    assert [r.layer for r in rows] == [3, 2, 2, 1]


def test_nondominated_tradeoffs_and_repeated_rows():
    x = [[1, 5], [4, 3], [3, 4], [4, 3]]
    assert [r.path for r in fdh_paths(x, [[1]] * 4)] == [(i,) for i in range(4)]


def test_tie_uses_original_order_instead_of_lexicographic_order():
    assert fdh_paths([[2, 1], [1, 2], [2, 2]], [[1]] * 3)[2].path == (2, 0)


def test_closest_uses_full_sample_ranges_and_is_unit_invariant():
    x = np.array([[1, 100], [3, 1], [3, 100], [1, 1000]], dtype=float)
    y = np.ones((4, 1))
    rows = fdh_paths(x, y)
    assert rows[2].path == (2, 1)
    assert rows == fdh_paths(x * [2000, 0.25], y * 100)
    np.testing.assert_array_equal(x[2], [3, 100])
    np.testing.assert_array_equal(y, 1)


def test_output_changes_enter_distance():
    # Input and output ranges are both 10, so gaining one output
    # costs less distance than reducing the input by two.
    rows = fdh_paths([[8], [10], [10], [18]], [[1], [2], [1], [11]])
    assert rows[2].path == (2, 1)


@pytest.mark.parametrize("size", [1, 3, 8, 12])
def test_independent_layer_peeling_and_nearest_peer(size):
    rng = np.random.default_rng(101 + size)
    for _ in range(8):
        x = rng.integers(1, 6, size=(size, 2))
        y = rng.integers(1, 5, size=(size, 2))
        z = np.column_stack((x, -y))
        peers = [{j for j, b in enumerate(z) if all(b <= a) and any(b < a)} for a in z]
        live = set(range(size))
        levels = []
        while live:
            front = {i for i in live if not peers[i] & live}
            assert front
            levels.append(front)
            live -= front

        rows = fdh_paths(x, y)
        ranges = np.maximum(np.ptp(z, axis=0), 1)
        for depth, group in enumerate(levels):
            for i in group:
                r = rows[i]
                assert r.layer == len(r.path) == depth + 1
                assert r.path[0] == i
                if depth:
                    candidates = peers[i] & levels[depth - 1]
                    distance = np.abs(z - z[i]) / ranges
                    best = min((sum(distance[j]), j) for j in candidates)[1]
                    assert r.path[1:] == rows[best].path


@pytest.mark.parametrize(
    "bad", [[], [[]], [1], [[0]], [[-1]], [[np.nan]], [[np.inf]], [[1], [2]]]
)
def test_invalid_data_on_either_side(bad):
    with pytest.raises(ValueError):
        fdh_paths(bad, [[1]])
    with pytest.raises(ValueError):
        fdh_paths([[1]], bad)


def test_ineligible_outlier_does_not_change_normalization():
    x = [[1, 100], [3, 1], [3, 100], [1, 1000]]
    y = [[2], [2], [2], [1]]
    assert fdh_paths(x, y)[2].path == (2, 1)
    assert fdh_paths(x, y, min_outputs=[2])[2].path == (2, 0)


@pytest.mark.parametrize("limit", [[], 1, [[1]], [1, 2], [np.inf], [np.nan], [-1]])
def test_invalid_min_outputs(limit):
    with pytest.raises(ValueError, match="min_outputs"):
        fdh_paths([[1]], [[1]], min_outputs=limit)


def test_output_floor_never_hides_invalid_data():
    with pytest.raises(ValueError, match="inputs"):
        fdh_paths([[0]], [[1]], min_outputs=[2])


def test_input_limits_intersect_floors_before_building_paths():
    x = np.array([[5, 1], [3, 4], [1, 8], [1, 2], [4, 5], [1, 1]])
    y = np.array([[4], [3], [5], [5], [2], [1]])
    cap = np.array([4, 5])
    rows = fdh_paths(x, y, max_inputs=cap, min_outputs=[2])
    assert [(r.id, r.path) for r in rows] == [(1, (1, 3)), (3, (3,)), (4, (4, 1, 3))]
    np.testing.assert_array_equal(cap, [4, 5])
    assert fdh_paths(x, y, max_inputs=[0, 5]) == []
    assert fdh_paths(x, y, max_inputs=[5, 8]) == fdh_paths(x, y)


def test_input_limit_changes_distance_ranges():
    x = [[1, 100], [3, 1], [3, 100], [1, 1000]]
    y = [[1]] * 4
    assert fdh_paths(x, y)[2].path == (2, 1)
    assert fdh_paths(x, y, max_inputs=[3, 100])[2].path == (2, 0)


@pytest.mark.parametrize(
    "bad", [[], 1, [[1]], [1, 2], [np.inf], [np.nan], [-1], [1j], [10**400]]
)
def test_invalid_input_cap_even_when_floor_excludes_all_rows(bad):
    with pytest.raises(ValueError, match="max_inputs"):
        fdh_paths([[1]], [[1]], max_inputs=bad, min_outputs=[2])


def test_zero_budget_still_validates_floor_and_data():
    with pytest.raises(ValueError, match="min_outputs"):
        fdh_paths([[1]], [[1]], max_inputs=[0], min_outputs=[-1])
    with pytest.raises(ValueError, match="outputs"):
        fdh_paths([[1]], [[np.nan]], max_inputs=[0])
