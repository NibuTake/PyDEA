from dataclasses import dataclass
from typing import List, Literal, Mapping, Sequence, Tuple

import numpy as np
import pulp

from Pyfrontier.domain import Frontier, FrontierType


@dataclass(frozen=True)
class Link:
    source: int
    target: int
    values: np.ndarray
    fixed: bool


@dataclass(frozen=True)
class LinkedResult:
    """One system-wide radial factor and a feasible reference plan.

    id is the row position. weights[node, peer] gives the intensity at
    each node. targets holds the projected flows in link order, in their
    original units. Optimal plans need not be unique.
    """

    id: int
    score: float
    weights: np.ndarray
    targets: Tuple[np.ndarray, ...]


def solve_linked(
    nodes: int,
    inputs: Mapping[int, np.ndarray],
    outputs: Mapping[int, np.ndarray],
    links: Sequence[Link],
    frontier: FrontierType,
    orient: Literal["in", "out"],
) -> List[LinkedResult]:
    Frontier(frontier)
    if orient not in ("in", "out"):
        raise ValueError("orient must be 'in' or 'out'")
    n = len(next(iter(inputs.values())))
    results = []
    for i in range(n):
        problem = pulp.LpProblem(
            f"linked_{i}", pulp.LpMinimize if orient == "in" else pulp.LpMaximize
        )
        factor = pulp.LpVariable("factor", lowBound=0)
        problem += factor
        peers = [
            [pulp.LpVariable(f"w_{k}_{j}", lowBound=0) for j in range(n)]
            for k in range(nodes)
        ]
        for row in peers:
            if frontier == "VRS":
                problem += pulp.lpSum(row) == 1
            elif frontier == "NIRS":
                problem += pulp.lpSum(row) <= 1
            elif frontier == "NDRS":
                problem += pulp.lpSum(row) >= 1
        for k, x in inputs.items():
            for column in x.T:
                problem += pulp.lpDot(peers[k], column / column[i]) <= (
                    factor if orient == "in" else 1
                )
        for k, y in outputs.items():
            for column in y.T:
                problem += pulp.lpDot(peers[k], column / column[i]) >= (
                    factor if orient == "out" else 1
                )
        for link in links:
            for column in link.values.T:
                scale = column.max()
                if scale == 0:
                    continue
                unit = column / scale
                source = pulp.lpDot(peers[link.source], unit)
                target = pulp.lpDot(peers[link.target], unit)
                problem += source == target
                if link.fixed:
                    problem += source == float(unit[i])

        status = problem.solve(pulp.PULP_CBC_CMD(msg=False))
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(f"Linked DEA for row {i}: {pulp.LpStatus[status]}")
        weights = np.array([[v.value() for v in row] for row in peers], dtype=float)
        score = factor.value()
        if score is None or not np.isfinite(score) or not np.isfinite(weights).all():
            raise RuntimeError(f"Invalid linked DEA solution for row {i}")
        targets = tuple(weights[e.source] @ e.values for e in links)
        results.append(LinkedResult(i, score, weights, targets))
    return results
