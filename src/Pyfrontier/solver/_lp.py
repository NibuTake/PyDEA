"""Build and solve linear programs with PuLP 3 or 4 and a solver that runs here.

Every difference between the PuLP versions is handled in this module.
"""

from functools import lru_cache
from typing import Any, Callable, Iterable, List, Optional, Sequence

import numpy as np
import pulp

# PuLP 4 renamed the status constants but kept these values.
OPTIMAL = 1
INFEASIBLE = -1

SolverFactory = Callable[[bool, Optional[float], Sequence[str]], pulp.LpSolver]


def coefficients(data: np.ndarray) -> np.ndarray:
    """Data as floats. PuLP 4 rejects NumPy integers and float32 in constraints."""
    return np.asarray(data, dtype=float)


def add_variable(
    problem: pulp.LpProblem,
    name: str,
    low: Optional[float] = 0.0,
    up: Optional[float] = None,
) -> pulp.LpVariable:
    """Create a variable for the problem, nonnegative unless told otherwise."""
    create: Any = getattr(problem, "add_variable", None)
    if create is None:  # PuLP before 3.3.1
        create = pulp.LpVariable
    return create(name, low, up)


def add_variables(
    problem: pulp.LpProblem,
    prefix: str,
    indices: Iterable[int],
    low: Optional[float] = 0.0,
) -> List[pulp.LpVariable]:
    """Create one variable per index, named prefix_index."""
    return [add_variable(problem, f"{prefix}_{i}", low) for i in indices]


def status_name(status: int) -> str:
    if hasattr(pulp, "LpStatus"):
        return pulp.LpStatus[status]
    return pulp.LpSolveStatus(status).name


def require_optimal(status: int, model: str, row: int) -> None:
    if status != OPTIMAL:
        raise RuntimeError(f"{model} for row {row}: {status_name(status)}")


def _bundled_cbc(
    msg: bool, gap: Optional[float], cbc_options: Sequence[str]
) -> pulp.LpSolver:
    return pulp.PULP_CBC_CMD(msg=msg, gapRel=gap, options=list(cbc_options))


def _highs(
    msg: bool, gap: Optional[float], cbc_options: Sequence[str]
) -> pulp.LpSolver:
    return pulp.HiGHS(msg=msg, gapRel=gap)


def _probe() -> pulp.LpProblem:
    problem = pulp.LpProblem("probe", pulp.LpMaximize)
    x = add_variable(problem, "x")
    problem += x
    problem += x <= 1
    return problem


def _run(problem: pulp.LpProblem, solver: pulp.LpSolver) -> int:
    result = problem.solve(solver)
    # PuLP 4 returns statistics that hold the status.
    return int(getattr(result, "status", result))


@lru_cache(maxsize=None)
def _working_solver() -> SolverFactory:
    # PuLP's available() only checks the executable bit, so it accepts the
    # x86_64 CBC on Apple Silicon without Rosetta. Solving is the only real check.
    failures = []
    for name, factory in (("CBC", _bundled_cbc), ("HiGHS", _highs)):
        try:
            status = _run(_probe(), factory(False, None, ()))
        except (AttributeError, OSError, pulp.PulpSolverError) as error:
            failures.append(f"{name}: {error}")
            continue
        if status == OPTIMAL:
            return factory
        failures.append(f"{name}: {status_name(status)}")
    raise RuntimeError(
        "No LP solver runs on this machine. "
        "Try: pip install --upgrade pulp highspy. " + "; ".join(failures)
    )


def solve(
    problem: pulp.LpProblem,
    *,
    msg: bool = False,
    gap: Optional[float] = None,
    cbc_options: Sequence[str] = (),
) -> int:
    """Solve in place and return the status.

    The CBC bundled with PuLP 3 is used where it runs and HiGHS elsewhere.
    ``cbc_options`` has no effect on HiGHS.
    """
    return _run(problem, _working_solver()(msg, gap, cbc_options))
