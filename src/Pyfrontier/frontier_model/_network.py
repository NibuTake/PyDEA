from typing import List, Literal

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import FrontierType
from Pyfrontier.solver._linked import Link, LinkedResult, solve_linked


def _positive(values: ArrayLike, name: str) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"{name} must have nonempty (unit, feature) axes")
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError(f"{name} must be finite and strictly positive")
    return data


def network_analysis(
    inputs: ArrayLike,
    intermediates: ArrayLike,
    outputs: ArrayLike,
    *,
    frontier: FrontierType = "VRS",
    orient: Literal["in", "out"] = "in",
    link: Literal["free", "fixed"] = "free",
) -> List[LinkedResult]:
    """Evaluate a serial two-stage network with exact flow balance.

    Supply three finite, strictly positive matrices in the same unit order.
    Stage 0 uses inputs to produce intermediates. Stage 1 consumes those
    intermediates to produce outputs. Returns to scale apply per stage.

    Each stage has its own nonnegative peer weights. Both projections of
    every intermediate must agree. A fixed link also requires the observed
    intermediate quantities. A free link chooses the common quantities.

    The score minimizes the input factor at maintained final outputs, or
    maximizes the output factor at bounded initial inputs. No second slack
    optimization is performed. targets[0] gives the shared flow vector.
    """
    x = _positive(inputs, "inputs")
    z = _positive(intermediates, "intermediates")
    y = _positive(outputs, "outputs")
    if not len(x) == len(z) == len(y):
        raise ValueError("inputs, intermediates and outputs must have the same rows")
    if link not in ("free", "fixed"):
        raise ValueError("link must be 'free' or 'fixed'")
    return solve_linked(
        2, {0: x}, {1: y}, [Link(0, 1, z, link == "fixed")], frontier, orient
    )
