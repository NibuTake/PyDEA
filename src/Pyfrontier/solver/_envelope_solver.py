from typing import List, Literal, Optional, Tuple, Union

import pulp

from Pyfrontier.domain import DMU, DMUSet, EnvelopResult, FrontierType, MultiProcessor
from Pyfrontier.solver._base import (
    BaseSolver,
    SolverTools,
    _column_scale,
    _own_scale,
    _without_noise,
)
from Pyfrontier.solver._lp import (
    INFEASIBLE,
    add_variable,
    add_variables,
    coefficients,
    require_optimal,
    solve,
)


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
        # Dividing both sides of a constraint leaves the solution unchanged.
        self._x = coefficients(DMUs.inputs) / _column_scale(DMUs.inputs)
        self._y = coefficients(DMUs.outputs) / _column_scale(DMUs.outputs)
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
        self,
        problem: pulp.LpProblem,
        o: int,
        lambda_N: list,
        theta: pulp.LpVariable,
    ) -> None:
        problem += theta

        # X
        for i in range(self.DMUs.m):
            theta_i = self._redefine_theta_i(i, theta)
            problem += (
                pulp.lpDot(lambda_N, self._x[self._index_of_dmu(o), i])
                <= theta_i * self._x[o, i]
            )

        # Y
        for i in range(self.DMUs.s):
            problem += (
                pulp.lpDot(lambda_N, self._y[self._index_of_dmu(o), i])
                >= 1 * self._y[o, i]
            )

    def _define_output_orient_problem(
        self,
        problem: pulp.LpProblem,
        o: int,
        lambda_N: list,
        theta: pulp.LpVariable,
    ) -> None:
        problem += theta

        # X
        for i in range(self.DMUs.m):
            problem += (
                pulp.lpDot(lambda_N, self._x[self._index_of_dmu(o), i])
                <= 1 * self._x[o, i]
            )
        # Y
        for i in range(self.DMUs.s):
            theta_i = self._redefine_theta_i(i, theta)
            problem += (
                pulp.lpDot(lambda_N, self._y[self._index_of_dmu(o), i])
                >= theta_i * self._y[o, i]
            )

    def _solve_problem(self, o: int) -> EnvelopResult:
        problem = pulp.LpProblem(
            self.orient + str(o),
            pulp.LpMinimize if self.orient == "in" else pulp.LpMaximize,
        )
        theta = add_variable(problem, "theta")
        lambda_N = add_variables(problem, "Lambda", self._index_of_dmu(o))

        if self.orient == "in":
            self._define_input_orient_problem(problem, o, lambda_N, theta)
        else:
            self._define_output_orient_problem(problem, o, lambda_N, theta)

        if self.frontier == "VRS":
            problem += pulp.lpSum(lambda_N) == 1
        elif self.frontier == "NDRS":
            problem += pulp.lpSum(lambda_N) >= 1
        elif self.frontier == "NIRS":
            problem += pulp.lpSum(lambda_N) <= 1

        # Use high-precision solver parameters for better numerical accuracy
        # gapRel: relative gap tolerance for optimality
        # ratioGap: primal-dual gap ratio (1e-12 for very high precision)
        status = solve(problem, gap=1e-12, cbc_options=["ratio 1e-12"])

        require_optimal(status, "Envelope DEA", o)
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
        status, sx, sy = INFEASIBLE, [], []
        for relaxation in _SCORE_RELAXATIONS:
            status, sx, sy = self._solve_problem(
                o, theta * (1 + toward_feasible * relaxation)
            )
            if status != INFEASIBLE:
                break
        require_optimal(status, "Envelope DEA slacks", o)
        return sx, sy

    def _levels(self, theta: float, size: int, scored: bool) -> List[float]:
        """Share of the unit's own value to reach in each column."""
        return [
            theta if scored and i not in self._uncontrollable_index else 1.0
            for i in range(size)
        ]

    def _solve_problem(self, o: int, theta: float) -> Tuple[int, list, list]:
        x, y = coefficients(self.DMUs.inputs), coefficients(self.DMUs.outputs)
        # Slacks are shares of the unit's own values, so that the solver's
        # absolute tolerances do not depend on the units of the data.
        x_scale, y_scale = _own_scale(x, o), _own_scale(y, o)
        problem = pulp.LpProblem(self.orient, pulp.LpMaximize)
        sx = add_variables(problem, "sx", range(self.DMUs.m))
        sy = add_variables(problem, "sy", range(self.DMUs.s))
        lambda_N = add_variables(problem, "Lambda", range(self.DMUs.N))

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
            problem += pulp.lpSum(lambda_N) == 1
        elif self.frontier == "NDRS":
            problem += pulp.lpSum(lambda_N) >= 1
        elif self.frontier == "NIRS":
            problem += pulp.lpSum(lambda_N) <= 1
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
