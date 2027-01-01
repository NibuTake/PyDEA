from dataclasses import replace

import numpy as np
import pytest

from Pyfrontier.frontier_model import AdditiveDEA, EnvelopDEA


@pytest.fixture(params=["radial", "additive"])
def row(request):
    model = EnvelopDEA("VRS", "in") if request.param == "radial" else AdditiveDEA("VRS")
    model.fit(
        np.array([[5.0, 4.0], [3.0, 3.0]]),
        np.array([[1.0], [2.0]]),
        index=np.array([71, 93]),
        labels=np.array(["A", "B"]),
    )
    return model.result[0]


def test_reference_weights_use_positions_and_return_a_fresh_mapping(row):
    weights = row.reference_weights()
    assert weights == {1: 1.0}
    weights.clear()
    assert row.reference_weights() == {1: 1.0}


def test_reference_weights_preserve_gaps_scale_and_self_references(row):
    sparse = replace(row, weights=[0.5, 0.25, 0.0, 0.75])
    assert sparse.reference_weights(threshold=0.25) == {0: 0.5, 3: 0.75}
    assert sparse.reference_weights(threshold=0.75) == {}


@pytest.mark.parametrize("threshold", [-0.1, np.inf, -np.inf, np.nan])
def test_reference_weights_validate_threshold_even_for_empty_weights(row, threshold):
    with pytest.raises(ValueError, match="threshold"):
        replace(row, weights=[]).reference_weights(threshold=threshold)


def test_super_efficiency_keys_index_the_reduced_weight_vector():
    model = EnvelopDEA("CRS", "in", super_efficiency=True)
    model.fit(np.array([[2.0], [1.0], [3.0]]), np.array([[1.0], [2.0], [1.0]]))
    first = model.result[0]
    assert first.weights == pytest.approx([0.5, 0.0])
    assert first.reference_weights() == pytest.approx({0: 0.5})
