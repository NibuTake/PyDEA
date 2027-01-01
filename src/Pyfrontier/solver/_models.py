from dataclasses import dataclass
from typing import Literal, Union

import pulp

from Pyfrontier.domain.type import FrontierType


@dataclass
class Bias:
    frontier: FrontierType
    orient: Literal["in", "out"]

    @property
    def value(self) -> Union[pulp.LpVariable, pulp.LpAffineExpression, int]:
        if self.frontier == "VRS":
            # A free variable leaves no vertex to stop at when the optimal
            # multipliers are unbounded, and CBC then returns values around 1e10.
            return pulp.LpVariable("bias_plus", lowBound=0) - pulp.LpVariable(
                "bias_minus", lowBound=0
            )
        elif self.frontier == "NDRS":
            return (
                pulp.LpVariable("bias", lowBound=0)
                if self.orient == "in"
                else pulp.LpVariable("bias", upBound=0)
            )
        elif self.frontier == "NIRS":
            return (
                pulp.LpVariable("bias", upBound=0)
                if self.orient == "in"
                else pulp.LpVariable("bias", lowBound=0)
            )
        else:
            return 0
