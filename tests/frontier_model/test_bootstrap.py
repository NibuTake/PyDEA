from typing import Any, Dict

import numpy as np
import pytest

from Pyfrontier.frontier_model import bootstrap_analysis
from Pyfrontier.frontier_model._bootstrap import _estimates

X = np.array([[1.0], [2.0], [4.0]])
Y = np.ones_like(X)


def test_reciprocal_bias_and_basic_interval_benchmark():
    scores = np.array([1.0, 0.5, 0.25])
    draws = scores[None, :] / np.array([1.0, 0.9, 0.8, 0.7, 0.6])[:, None]
    for i, row in enumerate(_estimates(scores, draws, 0.8)):
        assert row.id == i
        assert row.score == scores[i]
        assert row.bias == pytest.approx(scores[i] / 6)
        assert row.corrected == pytest.approx(scores[i] * 5 / 6)
        assert row.lower == pytest.approx(scores[i] * 25 / 34)
        assert row.upper == pytest.approx(scores[i] * 25 / 26)
        np.testing.assert_array_equal(row.replicates, draws[:, i])


def test_crs_against_closed_form_frontier_with_unequal_outputs():
    y = np.array([[2.0], [3.0], [5.0]])
    x = X * y
    plans = bootstrap_analysis(
        x, y, n_resamples=31, seed=14, frontier="CRS", bandwidth=0.5
    )
    rng = np.random.default_rng(14)
    values = []
    # Observed cost per unit output is 1, 2, 4. Each pseudo frontier
    # is determined by the smallest of three smoothed unit costs.
    for _ in range(31):
        offsets = rng.choice([0.0, 1.0, 3.0], size=3)
        shocks = rng.standard_normal(3)
        ratio = 1 + min(abs(offsets + 0.5 * shocks)) / np.sqrt(1 + 0.25 / (10 / 3))
        values.append(ratio)
    for i, row in enumerate(plans):
        np.testing.assert_allclose(row.replicates, np.array(values) / X[i, 0])
        assert row.score == pytest.approx(1 / X[i, 0])
        assert row.lower <= row.upper <= row.score + 1e-8
        assert row.corrected < row.score
    assert max(plans[0].replicates) > 1


def test_vrs_uses_the_original_units_as_evaluation_points():
    # With identical outputs VRS also uses the minimum scalar input.
    crs = bootstrap_analysis(X, Y, n_resamples=5, seed=11, frontier="CRS")
    vrs = bootstrap_analysis(X, Y, n_resamples=5, seed=11)
    for a, b in zip(crs, vrs):
        np.testing.assert_allclose(a.replicates, b.replicates, rtol=1e-6)
        assert a.corrected == pytest.approx(b.corrected)


def test_multivariate_vrs_reproducibility_and_units():
    x = np.column_stack((X, X[::-1]))
    x[1] = [3, 3]
    y = np.column_stack((Y, Y))
    p = bootstrap_analysis(x, y, n_resamples=4, seed=25)
    q = bootstrap_analysis(x * [3, 0.001], y * [0.05, 1e6], n_resamples=4, seed=25)
    assert [r.score for r in p] == pytest.approx([1, 5 / 6, 1])
    for a, b in zip(p, q):
        np.testing.assert_allclose(a.replicates, b.replicates, rtol=1e-6)
        assert 0 < a.lower <= a.upper <= 1 + 1e-6
    np.testing.assert_array_equal(x, [[1, 4], [3, 3], [4, 1]])


def test_seed_changes_draws_not_input_efficiencies():
    a, b = [
        bootstrap_analysis(X, Y, n_resamples=12, seed=i, frontier="CRS")
        for i in (22, 23)
    ]
    assert a[0].score == b[0].score
    assert not np.allclose(a[0].replicates, b[0].replicates)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_resamples": True},
        {"n_resamples": 1},
        {"n_resamples": 2.5},
        {"seed": False},
        {"seed": -1},
        {"seed": 0.5},
        {"confidence": 0},
        {"confidence": 1},
        {"confidence": np.nan},
        {"bandwidth": np.inf},
        {"bandwidth": -1},
        {"bandwidth": 0},
        {"bandwidth": True},
        {"frontier": "bad"},
    ],
)
def test_invalid_options(kwargs):
    args: Dict[str, Any] = {"n_resamples": 2, "seed": 0, "frontier": "CRS"}
    args.update(kwargs)
    with pytest.raises(ValueError):
        bootstrap_analysis(X, Y, **args)


@pytest.mark.parametrize(
    "x,y",
    [(X, X), (X[:1], Y[:1]), (X[:2], Y), (X * 0, Y), (X, Y * np.inf), (X[:, 0], Y)],
)
def test_invalid_or_degenerate_sample(x, y):
    with pytest.raises(ValueError):
        bootstrap_analysis(x, y, n_resamples=2, seed=1, frontier="CRS")
