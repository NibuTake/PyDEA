import numpy as np
import pytest

from Pyfrontier.frontier_model import FDHPath, fdh_paths


def test_real_steps_use_original_positions_and_skip_no_layers():
    rows = fdh_paths([[5], [1], [3], [2]], [[1]] * 4)
    assert rows == [
        FDHPath(0, 4, (0, 2, 3, 1)),
        FDHPath(1, 1, (1,)),
        FDHPath(2, 3, (2, 3, 1)),
        FDHPath(3, 2, (3, 1)),
    ]


def test_min_outputs_filters_each_column_and_preserves_original_positions():
    x = [[1], [5], [2], [3], [3]]
    y = [[3, 1], [2, 2], [1, 3], [2, 3], [2, 3]]
    assert fdh_paths(x, y, min_outputs=[2, 2]) == [
        FDHPath(1, 2, (1, 3)),
        FDHPath(3, 1, (3,)),
        FDHPath(4, 1, (4,)),
    ]
    assert fdh_paths(x, y, min_outputs=[3, 3]) == []
    assert fdh_paths(x, y, min_outputs=[0, 1]) == fdh_paths(x, y)


def test_floor_agrees_with_independent_subset_and_id_mapping():
    rng = np.random.default_rng(22)
    for _ in range(25):
        x = rng.integers(1, 5, size=(16, 2))
        y = rng.integers(1, 5, size=(16, 2))
        ids = [i for i, (a, b) in enumerate(y) if a >= 2 and b >= 3]
        expected = []
        if ids:
            for row in fdh_paths(x[ids], y[ids]):
                path = tuple(ids[j] for j in row.path)
                expected.append(FDHPath(ids[row.id], row.layer, path))
        assert fdh_paths(x, y, min_outputs=[2, 3]) == expected


def test_peer_at_uses_absolute_layer_and_original_row_after_filtering():
    rows = fdh_paths(
        [[1], [5], [2], [3], [4]], [[1], [2], [2], [2], [2]], min_outputs=[2]
    )
    row = rows[0]
    assert row.path == (1, 4, 3, 2)
    assert row.peer_at(4) == 1
    assert row.peer_at(3) == 4
    assert row.peer_at(np.int64(2)) == 3
    assert row.peer_at(np.uint64(1)) == 2
    assert rows[1].peer_at(1) == 2


@pytest.mark.parametrize("layer", [-1, 0, 3, np.uint64(2**64 - 1)])
def test_peer_at_rejects_layers_outside_the_observed_path(layer):
    with pytest.raises(ValueError, match="layer"):
        FDHPath(6, 2, (6, 4)).peer_at(layer)


@pytest.mark.parametrize("layer", [True, False, np.bool_(True), 1.0, "1", None])
def test_peer_at_rejects_non_integer_layers(layer):
    with pytest.raises(TypeError, match="layer"):
        FDHPath(6, 2, (6, 4)).peer_at(layer)
