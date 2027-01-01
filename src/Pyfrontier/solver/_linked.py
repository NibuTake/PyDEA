from typing import List, Literal, Mapping, Sequence

import numpy as np
import pulp

from Pyfrontier.domain import Frontier, FrontierType
from Pyfrontier.domain.linked_result import LinkedResult as LinkedResult
from Pyfrontier.domain.network_link import Link as Link
from Pyfrontier.solver._links import _balance_links
from Pyfrontier.solver._lp import solve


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
        _balance_links(problem, peers, links, i)

        status = solve(problem)
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(f"Linked DEA for row {i}: {pulp.LpStatus[status]}")
        weights = np.array([[v.value() for v in row] for row in peers], dtype=float)
        score = factor.value()
        if score is None or not np.isfinite(score) or not np.isfinite(weights).all():
            raise RuntimeError(f"Invalid linked DEA solution for row {i}")
        targets = tuple(weights[e.source] @ e.values for e in links)
        results.append(LinkedResult(i, score, weights, targets))
    return results
