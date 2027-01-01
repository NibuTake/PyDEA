from typing import List, Literal, Union

import pulp

from Pyfrontier.domain import (
    AssuranceRegion,
    DMUSet,
    FrontierType,
    MultipleResult,
    MultiProcessor,
)
from Pyfrontier.domain.dmu import DMU
from Pyfrontier.solver._base import BaseSolver
from Pyfrontier.solver._lp import add_variables, coefficients, require_optimal, solve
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
        self._x = coefficients(DMUs.inputs)
        self._y = coefficients(DMUs.outputs)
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
        mu = add_variables(problem, "Mu", range(self.DMUs.s), low=self.bound)
        nu = add_variables(problem, "Nu", range(self.DMUs.m), low=self.bound)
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
            x_weight=[self._rounder(i.value()) for i in nu],
            y_weight=[self._rounder(r.value()) for r in mu],
            bias=self._derive_value_from_bias(bias),
            label=self.DMUs.get_label(o),
        )

    def _apply_assurance_region(
        self,
        problem: pulp.LpProblem,
        mu: List[pulp.LpVariable],
        nu: List[pulp.LpVariable],
    ) -> pulp.LpProblem:
        for region in self.assurance_region:
            problem = self._add_an_assurance_region(problem, mu, nu, region)
        return problem

    def _add_an_assurance_region(
        self,
        problem: pulp.LpProblem,
        mu: List[pulp.LpVariable],
        nu: List[pulp.LpVariable],
        region: AssuranceRegion,
    ) -> pulp.LpProblem:
        if region.type == "in":
            eta = nu
        else:
            eta = mu

        if region.operator == "<=":
            problem += eta[region.index_a] <= region.coefficient * eta[region.index_b]
        else:
            problem += region.coefficient * eta[region.index_b] <= eta[region.index_a]
        return problem

    def _derive_value_from_bias(
        self, bias: Union[pulp.LpVariable, pulp.LpAffineExpression, int]
    ) -> float:
        if isinstance(bias, int):
            return 0.0
        else:
            return self._rounder(bias.value())
