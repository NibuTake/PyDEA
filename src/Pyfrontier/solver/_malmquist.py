import numpy as np
import pulp

from Pyfrontier.solver._lp import add_variable, add_variables, require_optimal, solve


def output_distances(
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """CRS output distances relative to a possibly different period."""
    distances = np.empty(len(x))
    for i, (inputs, outputs) in enumerate(zip(x, y)):
        problem = pulp.LpProblem(f"distance_{i}", pulp.LpMaximize)
        scale = add_variable(problem, "scale")
        peers = add_variables(problem, "w", range(len(reference_x)))
        problem += scale
        for column in (reference_x / inputs).T:
            problem += pulp.lpDot(peers, column) <= 1
        for column in (reference_y / outputs).T:
            problem += pulp.lpDot(peers, column) >= scale
        require_optimal(solve(problem), "Malmquist distance", i)
        expansion = scale.value()
        if expansion is None or not np.isfinite(expansion) or expansion <= 0:
            raise RuntimeError(f"Invalid output expansion for row {i}")
        # A unit evaluated against another period can lie beyond its frontier.
        distances[i] = 1.0 / expansion
    return distances
