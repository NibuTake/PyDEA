"""Solve linear programs with a solver that runs on this machine."""

from functools import lru_cache
from typing import Callable, Optional, Sequence

import pulp

SolverFactory = Callable[[bool, Optional[float], Sequence[str]], pulp.LpSolver]


def _bundled_cbc(
    msg: bool, gap: Optional[float], cbc_options: Sequence[str]
) -> pulp.LpSolver:
    return pulp.PULP_CBC_CMD(msg=msg, gapRel=gap, options=list(cbc_options))


def _highs(
    msg: bool, gap: Optional[float], cbc_options: Sequence[str]
) -> pulp.LpSolver:
    return pulp.HiGHS(msg=msg, gapRel=gap)


def _check(factory: SolverFactory) -> None:
    problem = pulp.LpProblem("probe", pulp.LpMaximize)
    x = pulp.LpVariable("x", lowBound=0)
    problem += x
    problem += x <= 1
    status = problem.solve(factory(False, None, ()))
    if status != pulp.LpStatusOptimal:
        raise pulp.PulpSolverError(f"probe ended as {pulp.LpStatus[status]}")


@lru_cache(maxsize=None)
def _working_solver() -> SolverFactory:
    # PuLP's available() only checks the executable bit, so it accepts the
    # x86_64 CBC on Apple Silicon without Rosetta. Solving is the only real check.
    failures = []
    for name, factory in (("CBC", _bundled_cbc), ("HiGHS", _highs)):
        try:
            _check(factory)
        except (AttributeError, OSError, pulp.PulpSolverError) as error:
            failures.append(f"{name}: {error}")
        else:
            return factory
    raise RuntimeError(
        "No LP solver runs on this machine. "
        "Try: pip install 'pulp>=2.8,<4' highspy. " + "; ".join(failures)
    )


def solve(
    problem: pulp.LpProblem,
    *,
    msg: bool = False,
    gap: Optional[float] = None,
    cbc_options: Sequence[str] = (),
) -> int:
    """Solve in place and return the PuLP status.

    The CBC bundled with PuLP is used where it runs and HiGHS elsewhere.
    ``cbc_options`` has no effect on HiGHS.
    """
    return problem.solve(_working_solver()(msg, gap, cbc_options))
