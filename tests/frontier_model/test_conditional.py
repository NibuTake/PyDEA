import numpy as np
import pytest

from Pyfrontier.frontier_model import (
    FDH,
    ConditionalResult,
    EnvelopDEA,
    conditional_analysis,
)

X = np.array([[1, 3], [2, 2], [3, 1], [4, 4]], dtype=float)
Y = np.array([[1], [2], [1], [1]], dtype=float)
Z = np.array([[-1, 5], [0, 4], [1, 5], [0, 5]])
GROUPS = [(0, 3), (1,), (2, 3), (0, 2, 3)]


@pytest.mark.parametrize("frontier", ["CRS", "VRS", "NIRS", "NDRS", "FDH"])
@pytest.mark.parametrize("orient", ["in", "out"])
def test_fits_only_inclusive_neighbors_in_every_coordinate(frontier, orient):
    rows = conditional_analysis(X, Y, Z, [1, 0], frontier=frontier, orient=orient)
    assert len(rows) == len(GROUPS)
    for i, (row, peers) in enumerate(zip(rows, GROUPS)):
        model = FDH(orient) if frontier == "FDH" else EnvelopDEA(frontier, orient)
        model.fit(X[list(peers)], Y[list(peers)])
        local = peers.index(i)
        expected = model.result[local]
        assert isinstance(row, ConditionalResult)
        assert (row.id, row.peers, row.result.id) == (i, peers, local)
        assert row.result.orientation == orient
        assert row.result.score == pytest.approx(expected.score)
        assert row.result.weights == pytest.approx(expected.weights)
        assert row.result.x_slack == pytest.approx(expected.x_slack)
        assert row.result.y_slack == pytest.approx(expected.y_slack)
        np.testing.assert_array_equal(row.result.dmu.input, X[i])


def test_distinguishes_observed_peers_from_mixtures():
    vrs = conditional_analysis(X, Y, Z, [1, 0])[-1]
    fdh = conditional_analysis(X, Y, Z, [1, 0], frontier="FDH")[-1]
    assert vrs.result.score == pytest.approx(0.5)
    assert vrs.result.weights == pytest.approx([0.5, 0.5, 0])
    assert fdh.result.score == pytest.approx(0.75)
    assert fdh.result.weights == pytest.approx([1, 0, 0])


def test_reference_weights_use_original_rows_and_omit_zero_weights():
    row = conditional_analysis(X, Y, Z, [1, 0])[-1]
    assert row.peers == (0, 2, 3)
    weights = row.reference_weights()
    assert weights == pytest.approx({0: 0.5, 2: 0.5})
    assert row.reference_weights(threshold=0.5) == {}
    weights.clear()
    assert row.reference_weights() == pytest.approx({0: 0.5, 2: 0.5})


def test_reference_weights_keep_self_and_do_not_normalize_crs():
    isolated = conditional_analysis(X, Y, Z, [1, 0], frontier="FDH")[1]
    assert isolated.reference_weights() == {1: 1.0}
    row = conditional_analysis([[1], [2]], [[1], [4]], [[0], [0]], 0, frontier="CRS")[0]
    assert row.reference_weights() == pytest.approx({1: 0.25})
    assert row.reference_weights(threshold=0.25) == {}


@pytest.mark.parametrize("threshold", [-0.01, np.nan, np.inf, -np.inf])
def test_reference_weights_reject_invalid_thresholds(threshold):
    row = conditional_analysis(X, Y, Z, 0, frontier="FDH")[0]
    with pytest.raises(ValueError, match="threshold"):
        row.reference_weights(threshold=threshold)


def test_reference_weights_require_one_weight_per_peer():
    row = conditional_analysis(X, Y, Z, 0, frontier="FDH")[0]
    row.result.weights.clear()
    with pytest.raises(ValueError, match="weight"):
        row.reference_weights()


def test_width_changes_score_and_preserves_local_positions():
    x, y, z = [[1], [4], [2]], [[1], [1], [1]], [[0], [5], [5]]
    local = conditional_analysis(x, y, z, 0)
    global_fit = conditional_analysis(x, y, z, 5)
    assert local[1].peers == (1, 2)
    assert local[1].result.score == pytest.approx(0.5)
    assert global_fit[1].peers == (0, 1, 2)
    assert global_fit[1].result.score == pytest.approx(0.25)


def test_full_support_matches_pooled_frontier_and_owns_data():
    x = X.copy()
    model = EnvelopDEA("CRS", "out")
    model.fit(X, Y)
    rows = conditional_analysis(x, Y, Z, 2, frontier="CRS", orient="out")
    x[:] = 99
    for i, r in enumerate(rows):
        assert r.peers == tuple(range(4))
        np.testing.assert_array_equal(r.result.dmu.input, X[i])
        assert r.result.score == pytest.approx(model.result[i].score)


@pytest.mark.parametrize(
    "invalid", [[-1, 0], np.nan, np.inf, [0], [1, 2, 3], [[1, 1]], [1, np.nan]]
)
def test_invalid_bandwidth(invalid):
    with pytest.raises(ValueError, match="bandwidth"):
        conditional_analysis(X, Y, Z, invalid)


@pytest.mark.parametrize("bad", [Z[1:], Z[:, 0], Z[:, :0], Z * np.nan])
def test_invalid_environment(bad):
    with pytest.raises(ValueError, match="environment"):
        conditional_analysis(X, Y, bad, 0)


@pytest.mark.parametrize("x,y", [(X[1:], Y), (X, Y * 0), (-X, Y), (X, Y * np.inf)])
def test_invalid_data(x, y):
    with pytest.raises(ValueError):
        conditional_analysis(x, y, Z, 0)


@pytest.mark.parametrize("kwargs", [{"orient": "up"}, {"frontier": "wrong"}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        conditional_analysis(X, Y, Z, 0, **kwargs)
