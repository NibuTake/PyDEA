from typing import List

import numpy as np
import pulp

from Pyfrontier.domain import (
    DMU,
    AdditiveResult,
    DMUSet,
    FrontierType,
    MultiProcessor,
    SlackWeight,
)
from Pyfrontier.solver._base import BaseSolver, _own_scale, _without_noise
from Pyfrontier.solver._lp import solve


class AdditiveSolver(BaseSolver):
    def __init__(
        self,
        frontier: FrontierType,
        DMUs: DMUSet,
        x_weight: np.ndarray,
        y_weight: np.ndarray,
        n_jobs: int = 1,
    ) -> None:
        self.x_weight = x_weight
        self.y_weight = y_weight
        self.frontier = frontier
        self.DMUs = DMUs
        self.n_jobs = n_jobs

    def apply(self) -> List[AdditiveResult]:
        processor = MultiProcessor(self._solve_problem, self.DMUs.N)
        return processor.solve(self.n_jobs)

    def _define_problem(
        self, o: int, lambda_N: list, sx: list, sy: list
    ) -> pulp.LpProblem:
        x_weight = SlackWeight(self.x_weight, self.DMUs.m)
        y_weight = SlackWeight(self.y_weight, self.DMUs.s)

        problem = pulp.LpProblem("additive" + str(o), pulp.LpMaximize)
        problem += np.sum(np.array(sx) * x_weight.value) + np.sum(
            np.array(sy) * y_weight.value
        )

        # X
        for i in range(self.DMUs.m):
            problem += (
                pulp.lpDot(lambda_N, self.DMUs.inputs[:, i]) + sx[i]
                <= self.DMUs.inputs[o, i]
            )

        # Y
        for r in range(self.DMUs.s):
            problem += (
                pulp.lpDot(lambda_N, self.DMUs.outputs[:, r]) - sy[r]
                >= self.DMUs.outputs[o, r]
            )

        if self.frontier == "VRS":
            problem += np.sum(lambda_N) == 1
        elif self.frontier == "NDRS":
            problem += np.sum(lambda_N) >= 1
        elif self.frontier == "NIRS":
            problem += np.sum(lambda_N) <= 1

        return problem

    def _solve_problem(self, o: int) -> AdditiveResult:
        # Define variables.
        sx = self._dict_to_list(
            pulp.LpVariable.dicts(
                "sx", range(self.DMUs.m), lowBound=0, cat="Continuous"
            )
        )
        sy = self._dict_to_list(
            pulp.LpVariable.dicts(
                "sy", range(self.DMUs.s), lowBound=0, cat="Continuous"
            )
        )
        lambda_N = self._dict_to_list(
            pulp.LpVariable.dicts(
                "Lambda", range(self.DMUs.N), lowBound=0, cat="Continuous"
            )
        )
        problem = self._define_problem(o, lambda_N, sx, sy)
        status = solve(problem, msg=True, gap=1e-10, cbc_options=["revised"])
        self._require_optimal(status, "Additive DEA", o)

        return AdditiveResult(
            score=np.nan,
            id=o,
            dmu=DMU(
                self.DMUs.inputs[o],
                self.DMUs.outputs[o],
                self.DMUs.get_id(o),
                self.DMUs.get_label(o),
            ),
            x_slack=_without_noise(
                [self._rounder(i.value()) for i in sx], _own_scale(self.DMUs.inputs, o)
            ),
            y_slack=_without_noise(
                [self._rounder(r.value()) for r in sy], _own_scale(self.DMUs.outputs, o)
            ),
            weights=[self._rounder(n.value()) for n in lambda_N],
            label=self.DMUs.get_label(o),
        )
