import numpy as np
import pytest

from Pyfrontier.frontier_model import NetworkSavings, nonradial_network_analysis

X = np.array([[10, 10], [2, 9], [9, 2]])
Y = np.ones((3, 1))
Z = np.array([[1], [0], [2]])


@pytest.mark.parametrize("unit", [1e-10, 1, 1e10])
def test_separate_optima_conflict(unit):
    r = nonradial_network_analysis(unit * X, [Y, Y], [Z / unit], target=0)
    assert isinstance(r, NetworkSavings)
    assert r.id == 0
    np.testing.assert_allclose(np.array(r.stage_savings) / unit, [8, 8])
    assert r.savings_against(unit * X[0]).sum() / unit == pytest.approx(9)
    assert r.total_saving / unit == pytest.approx(9)
    np.testing.assert_allclose(r.weights.sum(axis=1), 1)
    assert np.min(r.weights) >= 0
    np.testing.assert_allclose(r.projected_costs, (r.weights * X.T).sum(axis=1) * unit)
    assert r.projected_costs.sum() / unit == pytest.approx(11)
    for w in r.weights:
        np.testing.assert_allclose(w @ Z, r.targets[0] * unit, atol=1e-7)


def test_output_floors_and_cost_caps_across_three_stages():
    x = [[5, 4, 0], [1, 5, 0], [2, 2, 0]]
    quality = np.array([[1, 1], [1, 1], [1, 0]])
    r = nonradial_network_analysis(
        x, [quality] * 3, [np.hstack([Z * 0, Z]), Z], target=0
    )
    assert r.stage_savings == (0, 0, 0)
    assert r.total_saving == 0
    r = nonradial_network_analysis(x, [Y] * 3, [Z, Z], target=0)
    assert r.total_saving == pytest.approx(5)
    assert r.stage_savings == pytest.approx((11 / 3, 2, 0))
    assert len(r.targets) == 2


def test_free_links_and_zero_costs():
    z = Z * 0
    r = nonradial_network_analysis(X, [Y, Y], [z], target=0)
    assert r.total_saving == 16
    r = nonradial_network_analysis(X * 0, [z, z], [z], target=np.int64(1))
    assert r.total_saving == 0
    np.testing.assert_allclose(r.weights.sum(axis=1), 1)


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan])
@pytest.mark.parametrize("part", ["costs", "outputs", "links"])
def test_nonnegative_finite(part, bad):
    args = {"costs": X, "outputs": [Y, Y], "links": [Z]}
    args[part] = {"costs": X * bad, "outputs": [Y, Y * bad], "links": [Y * bad]}[part]
    with pytest.raises(ValueError):
        nonradial_network_analysis(**args, target=0)


@pytest.mark.parametrize(
    "x,y,z",
    [
        (X, [Y], [Z]),
        (X, [Y, Y], []),
        (Y, [Y], []),
        (X, [Y, Y[:2]], [Z]),
        (X, [Y, Y], [Z[:2]]),
        (X, [Y.ravel(), Y], [Z]),
        (X, [Y, Y], [[]]),
        ([], [], []),
    ],
)
def test_shapes(x, y, z):
    with pytest.raises(ValueError):
        nonradial_network_analysis(x, y, z, target=0)


@pytest.mark.parametrize("bad", [True, np.bool_(False), 0.5, -1, 3])
def test_target_position(bad):
    with pytest.raises(IndexError if bad in (-1, 3) else TypeError):
        nonradial_network_analysis(X, [Y, Y], [Z], target=bad)


def example_plan():
    return NetworkSavings(
        0, (9.0, 8.0), 7.0, np.array([2.0, 4.0]), np.eye(2), (np.ones(1),)
    )


def test_joint_savings_against_alternative_baseline():
    plan = example_plan()
    base = np.array([1.0, 8.0])
    assert plan.savings_against([1, 8]).dtype == float
    absolute = plan.savings_against(base)
    np.testing.assert_array_equal(absolute, [-1.0, 4.0])
    np.testing.assert_array_equal(
        plan.savings_against(base, relative=True), [-1.0, 0.5]
    )
    absolute[:] = 0
    np.testing.assert_array_equal(plan.projected_costs, [2.0, 4.0])
    np.testing.assert_array_equal(base, [1.0, 8.0])
    np.testing.assert_array_equal(plan.savings_against([0.0, 4.0]), [-2.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        plan.savings_against([0.0, 4.0], relative=True)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [1],
        [[1, 2]],
        [1, 2, 3],
        3,
        [1, -1],
        [np.inf, 2],
        [1, np.nan],
        [1, 2j],
        [1, None],
        ["cost", 2],
        [10**400, 1],
    ],
)
def test_joint_savings_baseline_validation(bad):
    with pytest.raises(ValueError):
        example_plan().savings_against(bad)


def test_reference_weights_reconstruct_joint_costs_and_flows():
    plan = nonradial_network_analysis(X, [Y, Y], [Z], target=0)
    for stage in range(2):
        shares = plan.reference_weights(stage)
        assert sum(shares.values()) == pytest.approx(1)
        cost = sum(X[i, stage] * w for i, w in shares.items())
        assert cost == pytest.approx(plan.projected_costs[stage])
        flow = sum(Z[i, 0] * w for i, w in shares.items())
        assert flow == pytest.approx(plan.targets[0][0])


def test_reference_weights_preserve_positions_and_scale():
    plan = NetworkSavings(
        2,
        (0.0, 0.0),
        0.0,
        np.ones(2),
        np.array([[1, 0, 0], [0, 0.25, 0.75]], dtype=np.float32),
        (np.ones(1),),
    )
    assert plan.reference_weights(0) == {0: 1.0}
    shares = plan.reference_weights(np.int64(1), threshold=0.25)
    assert shares == {2: 0.75}
    assert all(type(i) is int and type(w) is float for i, w in shares.items())
    shares.clear()
    assert plan.reference_weights(1) == {1: 0.25, 2: 0.75}
    assert plan.reference_weights(1, threshold=0.75) == {}


@pytest.mark.parametrize("stage", [True, np.bool_(False), 1.0, "0", None])
def test_reference_weights_reject_invalid_stage_types(stage):
    with pytest.raises(TypeError, match="stage"):
        example_plan().reference_weights(stage)


@pytest.mark.parametrize("stage", [-1, 2, np.uint64(2**64 - 1)])
def test_reference_weights_reject_stages_outside_plan(stage):
    with pytest.raises(IndexError, match="stage"):
        example_plan().reference_weights(stage)


@pytest.mark.parametrize("threshold", [-0.1, np.nan, np.inf, -np.inf])
def test_reference_weights_reject_invalid_cutoffs(threshold):
    with pytest.raises(ValueError, match="threshold"):
        example_plan().reference_weights(0, threshold=threshold)
