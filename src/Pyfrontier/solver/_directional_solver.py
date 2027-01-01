from typing import List

import numpy as np
import pulp

from Pyfrontier.domain import (
    DMU,
    DirectionalResult,
    DMUSet,
    FrontierType,
    MultiProcessor,
)
from Pyfrontier.solver._base import BaseSolver
from Pyfrontier.solver._lp import solve


class DirectionalSolver(BaseSolver):
    def __init__(
        self,
        frontier: FrontierType,
        DMUs: DMUSet,
        gx: np.ndarray,
        gy: np.ndarray,
        n_jobs: int,
    ) -> None:
        self.frontier = frontier
        self.DMUs = DMUs
        self.gx = gx
        self.gy = gy
        self.n_jobs = n_jobs

    def apply(self) -> List[DirectionalResult]:
        return MultiProcessor(self._solve_problem, self.DMUs.N).solve(self.n_jobs)

    def _solve_problem(self, o: int) -> DirectionalResult:
        units = self.DMUs
        problem = pulp.LpProblem(f"directional_{o}", pulp.LpMaximize)
        beta = pulp.LpVariable("beta", lowBound=0)
        weights = [pulp.LpVariable(f"lambda_{j}", lowBound=0) for j in range(units.N)]
        problem += beta
        for j in range(units.m):
            problem += pulp.lpDot(weights, units.inputs[:, j]) <= (
                units.inputs[o, j] - beta * self.gx[o, j]
            )
        for j in range(units.s):
            problem += pulp.lpDot(weights, units.outputs[:, j]) >= (
                units.outputs[o, j] + beta * self.gy[o, j]
            )

        if self.frontier == "VRS":
            problem += pulp.lpSum(weights) == 1
        elif self.frontier == "NIRS":
            problem += pulp.lpSum(weights) <= 1
        elif self.frontier == "NDRS":
            problem += pulp.lpSum(weights) >= 1

        status = solve(problem)
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(f"Directional DEA for row {o}: {pulp.LpStatus[status]}")

        label = units.get_label(o)
        return DirectionalResult(
            score=max(0.0, beta.value()),
            id=o,
            dmu=DMU(units.inputs[o], units.outputs[o], units.get_id(o), label),
            weights=[w.value() or 0.0 for w in weights],
            gx=self.gx[o],
            gy=self.gy[o],
            label=label,
        )
