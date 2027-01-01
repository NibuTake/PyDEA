from dataclasses import dataclass
from typing import Sequence, Tuple, Union

import numpy as np
import pulp
from numpy.typing import ArrayLike

from Pyfrontier.domain.network_link import Link
from Pyfrontier.solver._links import _balance_links


@dataclass(frozen=True)
class NetworkSavings:
    """Absolute input reductions and one joint optimum, in original cost units."""

    id: int
    stage_savings: Tuple[float, ...]
    total_saving: float
    projected_costs: np.ndarray
    weights: np.ndarray
    targets: Tuple[np.ndarray, ...]


def _matrix(values: ArrayLike, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not x.size:
        raise ValueError(f"{name} needs a nonempty matrix")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return x


def nonradial_network_analysis(
    costs: ArrayLike,
    outputs: Sequence[ArrayLike],
    links: Sequence[ArrayLike],
    *,
    target: Union[int, np.integer],
) -> NetworkSavings:
    """Find input savings for one DMU on a serial VRS network.

    Supply an (n, k) matrix with one cost per stage in a common unit,
    k output matrices and k - 1 intermediate matrices, all in the same
    row order. All data must be finite and nonnegative. Every row,
    including the zero-based target, is eligible as a peer. To freeze
    a benchmark, pass just the target and its reference rows.

    Each stage uses its own convex peer mixture. Its cost cannot increase
    and each of its outputs must be maintained. Projections of intermediate
    quantities must agree across adjacent stages but may differ from the
    observed flow. Each stage_savings entry maximizes the reduction at
    that stage alone. These bounds need not be simultaneously attainable.

    total_saving maximizes the sum of reductions. Only this joint solution
    supplies projected_costs, weights[stage, peer] and targets[link].
    Optimal weights and the allocation of savings need not be unique.
    """
    x = _matrix(costs, "costs")
    n, k = x.shape
    if k < 2 or len(outputs) != k or len(links) != k - 1:
        raise ValueError("need k >= 2 stages, k output matrices and k - 1 links")
    if isinstance(target, (bool, np.bool_)) or not isinstance(
        target, (int, np.integer)
    ):
        raise TypeError("target must be an integer")
    row = int(target)
    if not 0 <= row < n:
        raise IndexError("target is outside the supplied rows")
    y = [_matrix(v, "outputs") for v in outputs]
    z = [_matrix(v, "links") for v in links]
    if any(len(v) != n for v in (*y, *z)):
        raise ValueError("all matrices must have the same number of rows")
    flows = [Link(s, s + 1, v, False) for s, v in enumerate(z)]
    problem = pulp.LpProblem("network_savings", pulp.LpMinimize)
    peers = [
        [pulp.LpVariable(f"w_{s}_{j}", lowBound=0) for j in range(n)] for s in range(k)
    ]
    for s, weights in enumerate(peers):
        problem += pulp.lpSum(weights) == 1
        scale = x[:, s].max()
        if scale:
            problem += pulp.lpDot(weights, x[:, s] / scale) <= float(x[row, s] / scale)
        for column in y[s].T:
            scale = column.max()
            if scale:
                problem += pulp.lpDot(weights, column / scale) >= float(
                    column[row] / scale
                )
    _balance_links(problem, peers, flows, row)

    def optimize(stages: Sequence[int]) -> np.ndarray:
        scale = x[:, stages].max() or 1.0
        problem.setObjective(
            pulp.lpSum(pulp.lpDot(peers[s], x[:, s] / scale) for s in stages)
        )
        status = problem.solve(pulp.PULP_CBC_CMD(msg=False))
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(
                f"Network savings for row {row}: {pulp.LpStatus[status]}"
            )
        w = np.array([[v.value() for v in ws] for ws in peers], dtype=float)
        if not np.isfinite(w).all():
            raise RuntimeError(f"Invalid network solution for row {row}")
        return w

    bounds = tuple(
        max(0.0, float(x[row, s] - optimize([s])[s] @ x[:, s])) if x[row, s] else 0.0
        for s in range(k)
    )
    joint = optimize(range(k))
    projected = np.sum(joint * x.T, axis=1)
    total = max(0.0, float((x[row] - projected).sum()))
    targets = tuple(joint[e.source] @ e.values for e in flows)
    return NetworkSavings(row, bounds, total, projected, joint, targets)
