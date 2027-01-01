"""Scores must not depend on the units in which the data are recorded."""

import numpy as np
import pytest

from Pyfrontier.frontier_model import (
    DirectionalDEA,
    EnvelopDEA,
    MultipleDEA,
    undesirable_analysis,
)

# Factors for the two inputs, then for the two outputs.
UNITS = {
    "small": ([1e-3, 1e-3], [1e-3, 1e-3]),
    "1e5": ([1e5, 1e5], [1e5, 1e5]),
    "1e7": ([1e7, 1e7], [1e7, 1e7]),
    "uneven": ([1e6, 1e-3], [1.0, 1e7]),
}
MODELS = [(f, o) for f in ("CRS", "VRS") for o in ("in", "out")]


def sample(seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(1, 100, (12, 2)), rng.uniform(1, 100, (12, 2))


def fit(model, *data):
    model.fit(*data)
    return model.result


def scores(results):
    return [r.score for r in results]


@pytest.mark.parametrize("units", UNITS)
@pytest.mark.parametrize("frontier, orient", MODELS)
@pytest.mark.parametrize("model", [EnvelopDEA, MultipleDEA])
def test_radial_scores(model, frontier, orient, units):
    x, y = sample()
    x_unit, y_unit = UNITS[units]
    expected = scores(fit(EnvelopDEA(frontier, orient), x, y))
    actual = scores(fit(model(frontier, orient), x * x_unit, y * y_unit))
    assert actual == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("units", UNITS)
@pytest.mark.parametrize("seed", [0, 1])
def test_directional_scores(seed, units):
    x, y = sample(seed)
    x_unit, y_unit = UNITS[units]
    expected = scores(fit(DirectionalDEA("CRS"), x, y, x, y))
    x, y = x * x_unit, y * y_unit
    actual = scores(fit(DirectionalDEA("CRS"), x, y, x, y))
    assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("units", UNITS)
def test_undesirable_scores(units):
    x, outputs = sample()
    x_unit, y_unit = UNITS[units]

    def analyze(x, outputs):
        good, bad = outputs[:, :1], outputs[:, 1:]
        return scores(undesirable_analysis(x, good, bad, gx=x, gy=good, gb=bad))

    actual = analyze(x * x_unit, outputs * y_unit)
    assert actual == pytest.approx(analyze(x, outputs), abs=1e-6)


@pytest.mark.parametrize("units", UNITS)
@pytest.mark.parametrize("frontier, orient", MODELS)
def test_weights_reproduce_the_score(frontier, orient, units):
    x, y = sample()
    x_unit, y_unit = UNITS[units]
    for r in fit(MultipleDEA(frontier, orient), x * x_unit, y * y_unit):
        virtual_input = np.dot(r.x_weight, r.dmu.input)
        virtual_output = np.dot(r.y_weight, r.dmu.output)
        fixed, scored = (
            (virtual_input, virtual_output)
            if orient == "in"
            else (virtual_output, virtual_input)
        )
        assert fixed == pytest.approx(1, abs=1e-5)
        assert scored + r.bias == pytest.approx(r.score, abs=1e-5)


@pytest.mark.parametrize("operator", ["<=", ">="])
def test_assurance_region_bounds_weights_in_data_units(operator):
    x, y = sample()
    x_unit, y_unit = np.array([1e6, 1e-3]), np.array([1.0, 1e3])

    def solve(x, y, x_ratio, y_ratio):
        model = MultipleDEA("CRS", "in")
        model.add_assurance_region("in", 0, 1, x_ratio, operator)
        model.add_assurance_region("out", 0, 1, y_ratio, operator)
        return fit(model, x, y)

    expected = solve(x, y, 2.0, 0.5)
    # Weights scale inversely with their column, and so do their ratios.
    actual = solve(
        x * x_unit,
        y * y_unit,
        2.0 * x_unit[1] / x_unit[0],
        0.5 * y_unit[1] / y_unit[0],
    )
    assert scores(actual) == pytest.approx(scores(expected), abs=1e-5)
    assert scores(actual) != pytest.approx(
        scores(fit(MultipleDEA("CRS", "in"), x, y)), abs=1e-3
    )
