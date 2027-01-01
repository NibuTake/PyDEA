from dataclasses import dataclass
from typing import Literal, Union

import pulp

from Pyfrontier.domain.type import FrontierType
from Pyfrontier.solver._lp import add_variable


@dataclass
class Bias:
    frontier: FrontierType
    orient: Literal["in", "out"]

    def add_to(
        self, problem: pulp.LpProblem
    ) -> Union[pulp.LpVariable, pulp.LpAffineExpression, int]:
        if self.frontier == "CRS":
            return 0
        if self.frontier == "VRS":
            # A free variable leaves no vertex to stop at when the optimal
            # multipliers are unbounded, and CBC then returns values around 1e10.
            plus = add_variable(problem, "bias_plus")
            return plus - add_variable(problem, "bias_minus")
        if (self.frontier == "NDRS") == (self.orient == "in"):
            return add_variable(problem, "bias")
        return add_variable(problem, "bias", low=None, up=0.0)
