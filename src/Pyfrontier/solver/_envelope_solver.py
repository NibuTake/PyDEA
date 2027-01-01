from typing import List, Literal, Optional, Tuple, Union

import numpy as np
import pulp

from Pyfrontier.domain import DMU, DMUSet, EnvelopResult, FrontierType, MultiProcessor
from Pyfrontier.solver._base import (
    BaseSolver,
    SolverTools,
    _own_scale,
    _without_noise,
)
from Pyfrontier.solver._lp import solve


class EnvelopeSolver(BaseSolver):
    """AI is creating summary for __init__

    Args:
        orient (str): [description]
        frontier (str): [description]
        DMUs ([type]): [description]
    """

    def __init__(
        self,
        orient: Literal["in", "out"],
        frontier: FrontierType,
        DMUs: DMUSet,
        uncontrollable_index: Optional[List[int]] = None,
        is_super_efficiency: bool = False,
        n_jobs: int = 1,
    ) -> None:
        self.orient = orient
        self.DMUs = DMUs
        self.frontier = frontier
        self._uncontrollable_index = (
            [] if uncontrollable_index is None else uncontrollable_index
        )
        self._is_super_efficiency = is_super_efficiency
        self.n_jobs = n_jobs

    def apply(self) -> List[EnvelopResult]:
        if self._is_super_efficiency and self.DMUs.N < 2:
            raise ValueError("super-efficiency needs at least two rows")
        processor = MultiProcessor(self._solve_problem, self.DMUs.N)
        return processor.solve(self.n_jobs)

    def _redefine_theta_i(
        self, i: int, theta: pulp.LpVariable
    ) -> Union[int, pulp.LpVariable]:
        if i in self._uncontrollable_index:
            return 1
        else:
            return theta

    def _index_of_dmu(self, o: int) -> List[int]:
        if self._is_super_efficiency:
            return [i for i in range(self.DMUs.N) if i != o]
        else:
            return list(range(self.DMUs.N))

    def _define_input_orient_problem(
        self, o: int, lambda_N: list, theta: pulp.LpVariable
    ) -> pulp.LpProblem:
        problem = pulp.LpProblem(
            self.orient + str(o), pulp.LpMinimize
        )  # avoid repeated name
        problem += theta

        # X
        for i in range(self.DMUs.m):
            theta_i = self._redefine_theta_i(i, theta)
            problem += (
                pulp.lpDot(lambda_N, self.DMUs.inputs[self._index_of_dmu(o), i])
                <= theta_i * self.DMUs.inputs[o, i]
            )

        # Y
        for i in range(self.DMUs.s):
            problem += (
                pulp.lpDot(lambda_N, self.DMUs.outputs[self._index_of_dmu(o), i])
                >= 1 * self.DMUs.outputs[o, i]
            )
        return problem

    def _define_output_orient_problem(
        self, o: int, lambda_N: list, theta: pulp.LpVariable
    ) -> pulp.LpProblem:
        problem = pulp.LpProblem(
            self.orient + str(o), pulp.LpMaximize
        )  # avoid repeated name
        problem += theta

        # X
        for i in range(self.DMUs.m):
            problem += (
                pulp.lpDot(lambda_N, self.DMUs.inputs[self._index_of_dmu(o), i])
                <= 1 * self.DMUs.inputs[o, i]
            )
        # Y
        for i in range(self.DMUs.s):
            theta_i = self._redefine_theta_i(i, theta)
            problem += (
                pulp.lpDot(lambda_N, self.DMUs.outputs[self._index_of_dmu(o), i])
                >= theta_i * self.DMUs.outputs[o, i]
            )

        return problem

    def _solve_problem(self, o: int) -> EnvelopResult:
        # Define variables.
        theta = pulp.LpVariable("theta", lowBound=0)
        lambda_N = self._dict_to_list(
            pulp.LpVariable.dicts(
                "Lambda", self._index_of_dmu(o), lowBound=0, cat="Continuous"
            )
        )

        # Define problem.
        if self.orient == "in":
            problem = self._define_input_orient_problem(o, lambda_N, theta)
        else:
            problem = self._define_output_orient_problem(o, lambda_N, theta)

        if self.frontier == "VRS":
            problem += np.sum(lambda_N) == 1
        elif self.frontier == "NDRS":
            problem += np.sum(lambda_N) >= 1
        elif self.frontier == "NIRS":
            problem += np.sum(lambda_N) <= 1

        # Use high-precision solver parameters for better numerical accuracy
        # gapRel: relative gap tolerance for optimality
        # ratioGap: primal-dual gap ratio (1e-12 for very high precision)
        status = solve(problem, gap=1e-12, cbc_options=["ratio 1e-12"])

        self._require_optimal(status, "Envelope DEA", o)
        score = self._rounder(theta.value())
        # At a reported score of 1 the unit itself is feasible, so any slack is real.
        sx, sy = self._optimize_slack(1.0 if score == 1 else theta.value(), o)

        return EnvelopResult(
            score=score,
            id=o,
            dmu=DMU(
                self.DMUs.inputs[o],
                self.DMUs.outputs[o],
                self.DMUs.get_id(o),
                self.DMUs.get_label(o),
            ),
            weights=[self._rounder(n.value()) for n in lambda_N],
            x_slack=sx,
            y_slack=sy,
            orientation=self.orient,
            label=self.DMUs.get_label(o),
            uncontrollable_index=tuple(self._uncontrollable_index),
        )

    def _optimize_slack(self, theta: float, o: int) -> Tuple[list, list]:
        if self._is_super_efficiency:
            return ([], [])
        else:
            slack_solver = SlackSolver(
                self.orient, self.frontier, self.DMUs, self._uncontrollable_index
            )
        return slack_solver.apply(o, theta)


# CBC returns the score with eight significant digits, which can fall just short
# of the frontier. Loosen it only then, by no more than the rounding of the score.
_SCORE_RELAXATIONS = (0.0, 1e-8, 1e-7, 1e-6)


class SlackSolver(SolverTools):
    def __init__(
        self,
        orient: str,
        frontier: FrontierType,
        DMUs: DMUSet,
        uncontrollable_index: list,
    ) -> None:
        self.orient = orient
        self.frontier = frontier
        self.DMUs = DMUs
        self._uncontrollable_index = (
            [] if uncontrollable_index is None else uncontrollable_index
        )

    def apply(self, o: int, theta: float) -> Tuple[list, list]:
        """Largest slacks left at the unrounded first-stage score.

        Rounding the score first can make this problem infeasible.
        """
        toward_feasible = 1 if self.orient == "in" else -1
        status, sx, sy = pulp.LpStatusNotSolved, [], []
        for relaxation in _SCORE_RELAXATIONS:
            status, sx, sy = self._solve_problem(
                o, theta * (1 + toward_feasible * relaxation)
            )
            if status != pulp.LpStatusInfeasible:
                break
        self._require_optimal(status, "Envelope DEA slacks", o)
        return sx, sy

    def _levels(self, theta: float, size: int, scored: bool) -> List[float]:
        """Share of the unit's own value to reach in each column."""
        return [
            theta if scored and i not in self._uncontrollable_index else 1.0
            for i in range(size)
        ]

    def _solve_problem(self, o: int, theta: float) -> Tuple[int, list, list]:
        x, y = self.DMUs.inputs, self.DMUs.outputs
        # Slacks are shares of the unit's own values, so that the solver's
        # absolute tolerances do not depend on the units of the data.
        x_scale, y_scale = _own_scale(x, o), _own_scale(y, o)
        sx = self._dict_to_list(
            pulp.LpVariable.dicts("sx", range(self.DMUs.m), lowBound=0)
        )
        sy = self._dict_to_list(
            pulp.LpVariable.dicts("sy", range(self.DMUs.s), lowBound=0)
        )
        lambda_N = self._dict_to_list(
            pulp.LpVariable.dicts("Lambda", range(self.DMUs.N), lowBound=0)
        )

        problem = pulp.LpProblem(self.orient, pulp.LpMaximize)
        # Same optimum as the sum of slacks in the original units.
        largest = max(x_scale.max(), y_scale.max())
        problem += pulp.lpDot(sx, x_scale / largest) + pulp.lpDot(sy, y_scale / largest)

        x_levels = self._levels(theta, self.DMUs.m, self.orient == "in")
        for i, level in enumerate(x_levels):
            problem += (
                pulp.lpDot(lambda_N, x[:, i] / x_scale[i]) + sx[i]
                == level * x[o, i] / x_scale[i]
            )
        y_levels = self._levels(theta, self.DMUs.s, self.orient == "out")
        for r, level in enumerate(y_levels):
            problem += (
                pulp.lpDot(lambda_N, y[:, r] / y_scale[r]) - sy[r]
                == level * y[o, r] / y_scale[r]
            )

        # Apply frontier constraint (same as EnvelopeSolver)
        if self.frontier == "VRS":
            problem += np.sum(lambda_N) == 1
        elif self.frontier == "NDRS":
            problem += np.sum(lambda_N) >= 1
        elif self.frontier == "NIRS":
            problem += np.sum(lambda_N) <= 1
        # CRS: No constraint on sum(lambda)

        # Use high-precision solver parameters for better numerical accuracy
        # gapRel: relative gap tolerance for optimality
        # ratio: primal-dual gap ratio (1e-12 for very high precision)
        # revised: use revised simplex method for better numerical stability
        status = solve(problem, gap=1e-12, cbc_options=["revised", "ratio 1e-12"])
        return (
            status,
            _without_noise([v.value() for v in sx] * x_scale, x_scale),
            _without_noise([v.value() for v in sy] * y_scale, y_scale),
        )
