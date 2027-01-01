import numpy as np
import pytest

from Pyfrontier.frontier_model import AdditiveDEA, EnvelopDEA, MultipleDEA

X = [[2, 4], [3, 2], [5, 6], [4, 4]]
Y = [[1, 2], [2, 1], [2, 2], [1, 1]]


@pytest.mark.parametrize("dtype", [np.int64, np.int8, np.float32, object])
@pytest.mark.parametrize("frontier", ["CRS", "VRS"])
@pytest.mark.parametrize(
    "build",
    [
        lambda f: EnvelopDEA(f, "in"),
        lambda f: EnvelopDEA(f, "out"),
        lambda f: MultipleDEA(f, "in"),
        lambda f: MultipleDEA(f, "out"),
        AdditiveDEA,
    ],
)
def test_result_does_not_depend_on_the_number_type(build, frontier, dtype):
    def fit(number_type):
        model = build(frontier)
        model.fit(np.array(X, dtype=number_type), np.array(Y, dtype=number_type))
        return model.result

    for actual, expected in zip(fit(dtype), fit(float)):
        assert actual.score == pytest.approx(expected.score, nan_ok=True)
        assert actual.is_efficient == expected.is_efficient


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_weights_and_regions_accept_numpy_numbers(dtype):
    x, y = np.array(X, dtype=dtype), np.array(Y, dtype=dtype)
    additive = AdditiveDEA("VRS")
    additive.fit(x, y, x_weight=dtype([1, 2]), y_weight=dtype([2, 1]))
    plain = AdditiveDEA("VRS")
    plain.fit(x, y, x_weight=np.array([1.0, 2.0]), y_weight=np.array([2.0, 1.0]))
    assert [r.x_slack for r in additive.result] == [r.x_slack for r in plain.result]

    multiplier = MultipleDEA("CRS", "in")
    multiplier.add_assurance_region("in", 0, 1, dtype(2), "<=")
    multiplier.fit(x, y)
    for r in multiplier.result:
        assert r.x_weight[0] <= 2 * r.x_weight[1] + 1e-6
