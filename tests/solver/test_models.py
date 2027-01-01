import pulp
import pytest

from Pyfrontier.solver._lp import solve
from Pyfrontier.solver._models import Bias


class TestMultipleBias:
    def test_input_oriented_NDRS_bias(self):
        bias = Bias("NDRS", "in").value
        assert isinstance(bias, pulp.LpVariable)
        assert bias.lowBound == 0
        assert bias.upBound is None

    def test_output_oriented_NDRS_bias(self):
        bias = Bias("NDRS", "out").value
        assert isinstance(bias, pulp.LpVariable)
        assert bias.lowBound is None
        assert bias.upBound == 0

    def test_input_oriented_NIRS_bias(self):
        bias = Bias("NIRS", "in").value
        assert isinstance(bias, pulp.LpVariable)
        assert bias.lowBound is None
        assert bias.upBound == 0

    def test_output_oriented_NIRS_bias(self):
        bias = Bias("NIRS", "out").value
        assert isinstance(bias, pulp.LpVariable)
        assert bias.lowBound == 0
        assert bias.upBound is None

    @pytest.mark.parametrize(
        "orient",
        ["in", "out"],
    )
    def test_CRS_bias(self, orient):
        bias = Bias("CRS", orient).value
        assert bias == 0

    @pytest.mark.parametrize(
        "orient",
        ["in", "out"],
    )
    def test_VRS_bias(self, orient):
        bias = Bias("VRS", orient).value
        for sense, expected in ((pulp.LpMinimize, -7), (pulp.LpMaximize, 7)):
            problem = pulp.LpProblem("free", sense)
            problem += bias
            problem += bias <= 7
            problem += bias >= -7
            assert solve(problem) == pulp.LpStatusOptimal
            assert pulp.value(bias) == pytest.approx(expected)
