import pulp
import pytest

from Pyfrontier.solver import _lp
from Pyfrontier.solver._models import Bias

LIMIT = 7


def reachable_range(frontier, orient):
    """Smallest and largest bias the model allows within [-LIMIT, LIMIT]."""
    found = []
    for sense in (pulp.LpMinimize, pulp.LpMaximize):
        problem = pulp.LpProblem("bias", sense)
        bias = Bias(frontier, orient).add_to(problem)
        problem += bias
        problem += bias <= LIMIT
        problem += bias >= -LIMIT
        assert _lp.solve(problem) == _lp.OPTIMAL
        found.append(pulp.value(bias))
    return found


@pytest.mark.parametrize(
    "frontier, orient, expected",
    [
        ("NDRS", "in", [0, LIMIT]),
        ("NDRS", "out", [-LIMIT, 0]),
        ("NIRS", "in", [-LIMIT, 0]),
        ("NIRS", "out", [0, LIMIT]),
        ("VRS", "in", [-LIMIT, LIMIT]),
        ("VRS", "out", [-LIMIT, LIMIT]),
    ],
)
def test_bias_sign_follows_returns_to_scale(frontier, orient, expected):
    assert reachable_range(frontier, orient) == pytest.approx(expected)


@pytest.mark.parametrize("orient", ["in", "out"])
def test_crs_has_no_bias(orient):
    assert Bias("CRS", orient).add_to(pulp.LpProblem("bias", pulp.LpMinimize)) == 0
