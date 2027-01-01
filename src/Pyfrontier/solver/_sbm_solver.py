from typing import List

import numpy as np
import pulp

from Pyfrontier.domain import DMU, DMUSet, FrontierType, MultiProcessor, SBMResult
from Pyfrontier.solver._base import BaseSolver
from Pyfrontier.solver._lp import solve


class SBMSolver(BaseSolver):
    """Charnes-Cooper formulation with slacks relative to each evaluated unit."""

    def __init__(self, frontier: FrontierType, DMUs: DMUSet, n_jobs: int) -> None:
        self.frontier = frontier
        self.DMUs = DMUs
        self.n_jobs = n_jobs

    def apply(self) -> List[SBMResult]:
        return MultiProcessor(self._solve_problem, self.DMUs.N).solve(self.n_jobs)

    def _solve_problem(self, o: int) -> SBMResult:
        units = self.DMUs
        x, y = units.inputs[o], units.outputs[o]
        problem = pulp.LpProblem(f"sbm_{o}", pulp.LpMinimize)
        t = pulp.LpVariable("t", lowBound=0)
        peers = [pulp.LpVariable(f"peer_{j}", lowBound=0) for j in range(units.N)]
        sx = [pulp.LpVariable(f"sx_{j}", lowBound=0) for j in range(units.m)]
        sy = [pulp.LpVariable(f"sy_{j}", lowBound=0) for j in range(units.s)]

        problem += t - pulp.lpSum(sx) / units.m
        problem += t + pulp.lpSum(sy) / units.s == 1
        for j in range(units.m):
            problem += pulp.lpDot(peers, units.inputs[:, j] / x[j]) + sx[j] == t
        for j in range(units.s):
            problem += pulp.lpDot(peers, units.outputs[:, j] / y[j]) - sy[j] == t

        if self.frontier == "VRS":
            problem += pulp.lpSum(peers) == t
        elif self.frontier == "NIRS":
            problem += pulp.lpSum(peers) <= t
        elif self.frontier == "NDRS":
            problem += pulp.lpSum(peers) >= t

        status = solve(problem)
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(f"SBM for row {o}: {pulp.LpStatus[status]}")
        scale = t.value()
        if scale is None or not np.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"Invalid SBM scale for row {o}")

        label = units.get_label(o)
        return SBMResult(
            score=pulp.value(problem.objective),
            id=o,
            dmu=DMU(x, y, units.get_id(o), label),
            x_slack=[v.value() / scale * x[j] for j, v in enumerate(sx)],
            y_slack=[v.value() / scale * y[j] for j, v in enumerate(sy)],
            weights=[v.value() / scale for v in peers],
            label=label,
        )
