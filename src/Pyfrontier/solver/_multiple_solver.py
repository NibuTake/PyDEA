from typing import List, Literal, Union

import numpy as np
import pulp

from Pyfrontier.domain import (
    AssuranceRegion,
    DMUSet,
    FrontierType,
    MultipleResult,
    MultiProcessor,
)
from Pyfrontier.domain.dmu import DMU
from Pyfrontier.solver._base import BaseSolver, _column_scale
from Pyfrontier.solver._lp import add_variable, coefficients, require_optimal, solve
from Pyfrontier.solver._models import Bias


class MultipleSolver(BaseSolver):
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
        assurance_region: List[AssuranceRegion],
        bound: float = 0.0,
        n_jobs: int = 1,
    ) -> None:
        self.orient = orient
        self.DMUs = DMUs
        # Variables are weights times the scale of their column. Weights on large
        # data would otherwise fall below the solver's tolerances.
        self._x_scale = _column_scale(DMUs.inputs)
        self._y_scale = _column_scale(DMUs.outputs)
        self._x = coefficients(DMUs.inputs) / self._x_scale
        self._y = coefficients(DMUs.outputs) / self._y_scale
        self.frontier = frontier
        self.assurance_region = assurance_region
        self.bound = bound
        self.n_jobs = n_jobs

    def apply(self) -> List[MultipleResult]:
        processor = MultiProcessor(self._solve_problem, self.DMUs.N)
        return processor.solve(self.n_jobs)

    def _define_input_oriented_problem(
        self,
        problem: pulp.LpProblem,
        bias: Union[pulp.LpVariable, pulp.LpAffineExpression, int],
        mu: list,
        nu: list,
        o: int,
    ) -> None:
        problem += pulp.lpDot(mu, self._y[o, :]) + bias

        for j in range(self.DMUs.N):
            problem += (
                pulp.lpDot(mu, self._y[j, :]) - pulp.lpDot(nu, self._x[j, :]) + bias
                <= 0
            )
        problem += pulp.lpDot(nu, self._x[o, :]) == 1

    def _define_output_oriented_problem(
        self,
        problem: pulp.LpProblem,
        bias: Union[pulp.LpVariable, pulp.LpAffineExpression, int],
        mu: list,
        nu: list,
        o: int,
    ) -> None:
        problem += pulp.lpDot(nu, self._x[o, :]) + bias

        for j in range(self.DMUs.N):
            problem += (
                pulp.lpDot(nu, self._x[j, :]) - pulp.lpDot(mu, self._y[j, :]) + bias
                >= 0
            )
        problem += pulp.lpDot(mu, self._y[o, :]) == 1

    def _solve_problem(self, o: int) -> MultipleResult:
        problem = pulp.LpProblem(
            self.orient + str(o),
            pulp.LpMaximize if self.orient == "in" else pulp.LpMinimize,
        )
        mu = [
            add_variable(problem, f"Mu_{r}", low=self.bound * scale)
            for r, scale in enumerate(self._y_scale)
        ]
        nu = [
            add_variable(problem, f"Nu_{i}", low=self.bound * scale)
            for i, scale in enumerate(self._x_scale)
        ]
        bias = Bias(self.frontier, self.orient).add_to(problem)

        if self.orient == "in":
            self._define_input_oriented_problem(problem, bias, mu, nu, o)
        else:
            self._define_output_oriented_problem(problem, bias, mu, nu, o)
        problem = self._apply_assurance_region(problem, mu, nu)

        status = solve(problem, msg=True, gap=1e-10, cbc_options=["revised"])
        require_optimal(status, "Multiplier DEA", o)

        if problem.objective is None:
            raise RuntimeError("Missing multiplier objective")
        return MultipleResult(
            score=self._rounder(problem.objective.value()),
            id=o,
            dmu=DMU(
                self.DMUs.inputs[o],
                self.DMUs.outputs[o],
                self.DMUs.get_id(o),
                self.DMUs.get_label(o),
            ),
            x_weight=self._weights(nu, self._x_scale),
            y_weight=self._weights(mu, self._y_scale),
            bias=self._derive_value_from_bias(bias),
            label=self.DMUs.get_label(o),
        )

    def _weights(self, scaled: List[pulp.LpVariable], scale: np.ndarray) -> List[float]:
        """Weights in the units of the data, accurate to 1e-6 in weight times scale."""
        decimals = 6 + np.ceil(np.log10(np.maximum(scale, 1))).astype(int)
        return [
            self._rounder(v.value() / float(s), int(d))
            for v, s, d in zip(scaled, scale, decimals)
        ]

    def _apply_assurance_region(
        self,
        problem: pulp.LpProblem,
        mu: List[pulp.LpVariable],
        nu: List[pulp.LpVariable],
    ) -> pulp.LpProblem:
        for region in self.assurance_region:
            eta, scale = (
                (nu, self._x_scale) if region.type == "in" else (mu, self._y_scale)
            )
            problem = self._add_an_assurance_region(problem, eta, scale, region)
        return problem

    def _add_an_assurance_region(
        self,
        problem: pulp.LpProblem,
        eta: List[pulp.LpVariable],
        scale: np.ndarray,
        region: AssuranceRegion,
    ) -> pulp.LpProblem:
        a, b = region.index_a, region.index_b
        coefficient = float(region.coefficient * scale[a] / scale[b])
        if region.operator == "<=":
            problem += eta[a] <= coefficient * eta[b]
        else:
            problem += coefficient * eta[b] <= eta[a]
        return problem

    def _derive_value_from_bias(
        self, bias: Union[pulp.LpVariable, pulp.LpAffineExpression, int]
    ) -> float:
        if isinstance(bias, int):
            return 0.0
        else:
            return self._rounder(bias.value())
