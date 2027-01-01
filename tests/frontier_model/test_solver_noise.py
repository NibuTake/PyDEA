"""Efficiency must not depend on the rounding noise of the LP solver."""

import numpy as np
import pytest

from Pyfrontier.domain import DMUSet
from Pyfrontier.frontier_model import SBMDEA, AdditiveDEA, EnvelopDEA, MultipleDEA
from Pyfrontier.solver._envelope_solver import SlackSolver


def sample(seed, n=12, unit=1.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 100, (n, 2)).round(2)
    y = rng.uniform(1, 100, (n, 2)).round(2)
    return x * unit, y * unit


def fitted(model, x, y, **options):
    model.fit(x, y, **options)
    return model.result


@pytest.mark.parametrize("unit", [1e-2, 1.0, 1e4])
@pytest.mark.parametrize("frontier", ["CRS", "VRS"])
def test_models_agree_on_who_is_efficient(frontier, unit):
    x, y = sample(3, unit=unit)
    expected = [r.is_efficient for r in fitted(SBMDEA(frontier), x, y)]
    assert any(expected) and not all(expected)
    for model in (
        EnvelopDEA(frontier, "in"),
        EnvelopDEA(frontier, "out"),
        AdditiveDEA(frontier),
    ):
        assert [r.is_efficient for r in fitted(model, x, y)] == expected


@pytest.mark.parametrize("orient", ["in", "out"])
def test_slacks_are_nonnegative_and_scale_with_the_data(orient):
    def slacks(unit):
        rows = fitted(EnvelopDEA("VRS", orient), *sample(0, unit=unit))
        return np.array([[*r.x_slack, *r.y_slack] for r in rows]) / unit

    base = slacks(1.0)
    assert (base >= 0).all() and (base > 1).any()
    # CBC reports eight significant digits, which the second stage amplifies.
    np.testing.assert_allclose(slacks(1e4), base, atol=1e-3)


@pytest.mark.parametrize("orient", ["in", "out"])
def test_projection_matches_the_weighted_peers(orient):
    x, y = sample(0)
    for r in fitted(EnvelopDEA("CRS", orient), x, y):
        target = r.virtual_dmu
        np.testing.assert_allclose(target.input, np.array(r.weights) @ x, atol=1e-2)
        np.testing.assert_allclose(target.output, np.array(r.weights) @ y, atol=1e-2)


def test_small_but_real_slack_is_kept():
    x = np.array([[1.0, 1.0], [1.0, 1.0001]])
    y = np.ones((2, 1))
    first, second = fitted(EnvelopDEA("CRS", "in"), x, y)
    assert first.is_efficient
    assert second.score == 1 and second.has_slack and not second.is_efficient
    assert second.x_slack == pytest.approx([0, 1e-4], abs=1e-9)


def test_zero_values_have_a_second_stage():
    x = np.array([[1.0, 0.0], [1.0, 2.0]])
    y = np.array([[1.0, 0.0], [1.0, 3.0]])
    first, second = fitted(EnvelopDEA("VRS", "in"), x, y)
    assert first.is_efficient and second.is_efficient


def test_uncontrollable_input_keeps_its_own_level():
    x = np.array([[4.0, 4.0], [3.0, 2.0]])
    y = np.ones((2, 1))
    r = fitted(EnvelopDEA("CRS", "in"), x, y, uncontrollable_index=[0])[0]
    assert r.score == pytest.approx(0.5)
    assert r.x_slack == pytest.approx([1, 0], abs=1e-6)
    assert r.virtual_dmu.input == pytest.approx([3, 2])


def test_uncontrollable_output_keeps_its_own_level():
    x = np.ones((2, 1))
    y = np.array([[2.0, 2.0], [3.0, 4.0]])
    r = fitted(EnvelopDEA("CRS", "out"), x, y, uncontrollable_index=[0])[0]
    assert r.score == pytest.approx(2)
    assert r.y_slack == pytest.approx([1, 0], abs=1e-6)
    assert r.virtual_dmu.output == pytest.approx([3, 4])


@pytest.mark.parametrize("orient", ["in", "out"])
def test_vrs_multipliers_reach_the_envelope_score(orient):
    x, y = sample(3)
    envelope = fitted(EnvelopDEA("VRS", orient), x, y)
    for e, m in zip(envelope, fitted(MultipleDEA("VRS", orient), x, y)):
        assert m.score == pytest.approx(e.score, abs=1e-5)
        # Unbounded multipliers lose the score in CBC's eight digits.
        assert max(*m.x_weight, *m.y_weight, abs(m.bias)) < 1e4


def test_contradictory_assurance_regions_are_reported():
    model = MultipleDEA("CRS", "in")
    model.add_assurance_region("in", 0, 1, 2.0, ">=")
    model.add_assurance_region("in", 0, 1, 1.0, "<=")
    model.add_assurance_region("in", 1, 0, 2.0, ">=")
    with pytest.raises(RuntimeError, match="row 0"):
        model.fit(*sample(0))


@pytest.mark.parametrize("orient, shortfall", [("in", -5e-7), ("out", 5e-7)])
def test_score_just_short_of_the_frontier_still_has_slacks(orient, shortfall):
    units = DMUSet(np.array([[2.0, 4.0], [3.0, 2.0]]), np.array([[1.0], [1.0]]))
    solver = SlackSolver(orient, "VRS", units, [])
    assert solver.apply(0, 1 + shortfall) == ([0, 0], [0])
    with pytest.raises(RuntimeError, match="row 0: Infeasible"):
        solver.apply(0, 1 + 1e5 * shortfall)
