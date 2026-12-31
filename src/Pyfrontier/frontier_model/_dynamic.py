from typing import List, Literal, Optional

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import FrontierType
from Pyfrontier.frontier_model._window import _panel
from Pyfrontier.solver._linked import Link, LinkedResult, solve_linked


def _boundaries(carry: Optional[ArrayLike], periods: int, units: int) -> np.ndarray:
    if carry is None:
        if periods > 1:
            raise ValueError("carry is required for more than one period")
        return np.empty((0, units, 0))
    stock = np.asarray(carry, dtype=float)
    if (
        stock.ndim != 3
        or stock.shape[:2] != (periods - 1, units)
        or stock.shape[2] == 0
    ):
        raise ValueError("carry must have shape (periods - 1, units, features)")
    if not np.isfinite(stock).all() or (stock < 0).any():
        raise ValueError("carry must be finite and nonnegative")
    return stock


def dynamic_analysis(
    inputs: ArrayLike,
    outputs: ArrayLike,
    carry: Optional[ArrayLike] = None,
    *,
    frontier: FrontierType = "VRS",
    orient: Literal["in", "out"] = "in",
    boundary: Literal["free", "fixed"] = "free",
) -> List[LinkedResult]:
    """Estimate a common radial factor across periods with stock continuity.

    inputs and outputs are strictly positive finite (T, N, features) panels,
    with the same N units in the same order for all T periods. carry[t] is
    the nonnegative (N, stocks) matrix observed between t and t + 1. Supply
    T - 1 boundaries. A single period needs no carry.

    Each period has its own peer weights and returns-to-scale restriction.
    Both adjacent reference plans must imply the same stock at a boundary.
    With boundary="fixed" that stock must equal the evaluated unit's stock.

    One result per unit. weights[t] contains its period t intensities and
    targets[t] the common stock at boundary t. The input contraction or
    output expansion applies simultaneously in all periods. The objective
    gives no reward or penalty for stock size.
    """
    x = _panel(inputs, "inputs")
    y = _panel(outputs, "outputs")
    if x.shape[:2] != y.shape[:2]:
        raise ValueError("inputs and outputs must have the same periods and units")
    periods, units = x.shape[:2]
    stock = _boundaries(carry, periods, units)
    if boundary not in ("free", "fixed"):
        raise ValueError("boundary must be 'free' or 'fixed'")
    links = [
        Link(t, t + 1, values, boundary == "fixed") for t, values in enumerate(stock)
    ]
    return solve_linked(
        periods, dict(enumerate(x)), dict(enumerate(y)), links, frontier, orient
    )
