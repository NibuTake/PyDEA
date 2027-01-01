import numpy as np
import pytest

from Pyfrontier.frontier_model import LinkedResult


def test_original_positions_and_unscaled_weights():
    weights = np.array([[0.0, 2.0, 0.0], [0.25, 0.0, 1.25]], dtype=np.float32)
    plan = LinkedResult(0, 1.0, weights, ())
    assert plan.reference_weights(0) == {1: 2.0}
    peers = plan.reference_weights(np.int64(1))
    assert peers == {0: 0.25, 2: 1.25}
    assert all(type(i) is int and type(w) is float for i, w in peers.items())
    peers.clear()
    assert plan.reference_weights(np.uint64(1)) == {0: 0.25, 2: 1.25}
    assert plan.reference_weights(1, threshold=0.25) == {2: 1.25}
    assert plan.reference_weights(1, threshold=1.25) == {}


@pytest.mark.parametrize("bad", [True, np.bool_(False), "1", 0.0, None])
def test_invalid_node_type(bad):
    plan = LinkedResult(0, 1.0, np.ones((2, 3)), ())
    with pytest.raises(TypeError):
        plan.reference_weights(bad)


@pytest.mark.parametrize("bad", [-1, 2, np.uint64(2**64 - 1)])
def test_node_outside_plan(bad):
    plan = LinkedResult(0, 1.0, np.ones((2, 3)), ())
    with pytest.raises(IndexError):
        plan.reference_weights(bad)


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf, -np.inf])
def test_threshold_must_be_finite_and_nonnegative(bad):
    plan = LinkedResult(0, 1.0, np.ones((2, 3)), ())
    with pytest.raises(ValueError):
        plan.reference_weights(0, threshold=bad)
