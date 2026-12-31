from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.frontier_model._conditional import _environment
from Pyfrontier.frontier_model._data import positive_units


@dataclass(frozen=True)
class OrderMResult:
    """Original row position, eligible draw pool and expected radial factor."""

    id: int
    peers: Tuple[int, ...]
    score: float


def _expected_best(ratios: np.ndarray, m: int, minimize: bool) -> float:
    ordered = np.sort(ratios)
    if minimize:
        ordered = ordered[::-1]
    n = len(ordered)
    # Worst to best: P(best rank <= k) = (k/n)**m, including duplicate rows.
    # Split the powers so a tiny probability times a large factor survives.
    if m > 1500 * n:
        return float(ordered[-1])
    ranks = np.arange(1, n + 1, dtype=float)
    base = ranks / n
    with np.errstate(under="ignore"):
        weights = np.ones(n)
        weights[1:] = -np.expm1(m * np.log1p(-1 / ranks[1:]))
        terms = (ordered * (base ** (m // 2))) * (base ** (m - m // 2))
        return float(np.dot(terms, weights))


def order_m(
    inputs: ArrayLike,
    outputs: ArrayLike,
    m: int,
    *,
    orient: Literal["in", "out"] = "in",
    environment: Optional[ArrayLike] = None,
    bandwidth: Optional[ArrayLike] = None,
) -> List[OrderMResult]:
    """Exact empirical order-m efficiency with uniform draws and replacement.

    Use strictly positive finite 2D data and a positive integer m. Inputs are
    contracted against rows producing at least as much in every output.
    Outputs are expanded against rows using no more of any input. The row
    being evaluated is always eligible. Optionally restrict both pools to
    the same closed rectangular neighborhoods as conditional_analysis.

    Return the expectation of the best radial factor in m draws, integrating
    over the empirical distribution without simulation. Input scores can be
    above one and output scores below one. As m grows, the score approaches
    that of the corresponding FDH frontier.
    """
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("m must be a positive integer")
    if orient not in ("in", "out"):
        raise ValueError("orient must be 'in' or 'out'")
    if (environment is None) != (bandwidth is None):
        raise ValueError("provide environment and bandwidth together")
    units = positive_units(inputs, outputs, None, None)
    neighborhood = (
        _environment(environment, bandwidth, units.N)
        if environment is not None and bandwidth is not None
        else None
    )
    minimize = orient == "in"
    values, constraints = (
        (units.inputs, units.outputs) if minimize else (units.outputs, units.inputs)
    )
    rows: List[OrderMResult] = []
    for i in range(units.N):
        eligible = (
            constraints >= constraints[i] if minimize else constraints <= constraints[i]
        ).all(axis=1)
        if neighborhood is not None:
            z, h = neighborhood
            with np.errstate(over="ignore"):
                eligible &= np.all(np.abs(z - z[i]) <= h, axis=1)
        indices = np.flatnonzero(eligible)
        with np.errstate(over="ignore", under="ignore"):
            factors = values[indices] / values[i]
        ratios = factors.max(axis=1) if minimize else factors.min(axis=1)
        if not np.isfinite(ratios).all() or (ratios <= 0).any():
            raise ValueError("radial factors outside floating-point range")
        rows.append(
            OrderMResult(
                i,
                tuple(int(j) for j in indices),
                _expected_best(ratios, int(m), minimize),
            )
        )
    return rows
