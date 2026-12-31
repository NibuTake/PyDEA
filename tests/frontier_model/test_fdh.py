import numpy as np
import pytest

from Pyfrontier.domain import EnvelopResult
from Pyfrontier.frontier_model import FDH, EnvelopDEA


def test_convex_mix_can_improve_when_no_individual_peer_can():
    x = np.array([[3, 3], [1, 4], [4, 1]])
    y = np.ones((3, 1))
    convex = EnvelopDEA("VRS", "in")
    convex.fit(x, y)
    fdh = FDH()
    fdh.fit(x, y)
    assert convex.result[0].score == pytest.approx(5 / 6, abs=1e-6)
    assert fdh.result[0].score == 1
    assert fdh.result[0].is_efficient
    assert fdh.result[0].weights == [1, 0, 0]


@pytest.mark.parametrize(
    "orient, score, sx, sy",
    [("in", 0.5, [0, 2], [1, 5]), ("out", 2, [2, 6], [0, 3])],
)
def test_scores_slacks_and_reference(orient, score, sx, sy):
    model = FDH(orient)
    x = [[4, 8], [2, 2], [1, 1], [5, 4]]
    y = [[1, 2], [2, 7], [4, 1], [10, 12]]
    model.fit(x, y, index=[10, 20, 30, 40], labels=["a", "b", "c", "d"])
    r = model.result[0]
    assert isinstance(r, EnvelopResult)
    assert (r.id, r.dmu.id, r.dmu.label, r.label) == (0, 10, "a", "a")
    assert r.orientation == orient
    assert r.score == score
    assert r.weights == [0, 1, 0, 0]
    assert r.x_slack == sx and r.y_slack == sy
    np.testing.assert_allclose(r.virtual_dmu.input, x[1])
    np.testing.assert_allclose(r.virtual_dmu.output, y[1])


@pytest.mark.parametrize("orient", ["in", "out"])
def test_tie_with_slack_prefers_undominated_peer_then_first_duplicate(orient):
    model = FDH(orient)
    model.fit([[2, 4], [2, 2], [2, 2]], [[1, 1], [1, 3], [1, 3]])
    r = model.result[0]
    assert r.score == 1 and r.has_slack and not r.is_efficient
    assert r.weights == [0, 1, 0]
    assert model.result[2].weights == [0, 1, 0]
    assert model.result[2].is_efficient


def test_repeated_fit_and_input_ownership():
    x = np.array([[4.0], [1.0]])
    f = FDH()
    f.fit(x, [[1], [1]])
    x[0, 0] = 99
    assert f.result[0].dmu.input[0] == 4
    f.fit([[1]], [[1]])
    assert len(f.result) == 1 and f.result[0].weights == [1]


@pytest.mark.parametrize(
    "bad",
    [
        dict(inputs=[[0]]),
        dict(inputs=[[-1]]),
        dict(outputs=[[np.inf]]),
        dict(outputs=[[np.nan]]),
        dict(inputs=[1]),
        dict(outputs=[[]]),
        dict(inputs=[[1], [2]]),
        dict(index=["a"]),
        dict(labels=[]),
    ],
)
def test_invalid_data(bad):
    with pytest.raises(ValueError):
        FDH().fit(**{**dict(inputs=[[1]], outputs=[[1]]), **bad})


def test_invalid_orientation():
    with pytest.raises(ValueError):
        FDH("other")  # ty: ignore[invalid-argument-type]
