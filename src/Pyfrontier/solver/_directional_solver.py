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
from Pyfrontier.solver._base import BaseSolver, _column_scale
from Pyfrontier.solver._lp import add_variable, add_variables, require_optimal, solve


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
        beta = add_variable(problem, "beta")
        weights = add_variables(problem, "lambda", range(units.N))
        problem += beta
        x_scale, y_scale = _column_scale(units.inputs), _column_scale(units.outputs)
        x, gx = units.inputs / x_scale, self.gx[o] / x_scale
        y, gy = units.outputs / y_scale, self.gy[o] / y_scale
        for j in range(units.m):
            problem += pulp.lpDot(weights, x[:, j]) <= x[o, j] - beta * gx[j]
        for j in range(units.s):
            problem += pulp.lpDot(weights, y[:, j]) >= y[o, j] + beta * gy[j]

        if self.frontier == "VRS":
            problem += pulp.lpSum(weights) == 1
        elif self.frontier == "NIRS":
            problem += pulp.lpSum(weights) <= 1
        elif self.frontier == "NDRS":
            problem += pulp.lpSum(weights) >= 1

        require_optimal(solve(problem), "Directional DEA", o)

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
