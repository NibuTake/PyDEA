from typing import List, Literal, Optional

from numpy.typing import ArrayLike

from Pyfrontier.domain import FrontierType
from Pyfrontier.frontier_model._dynamic import _boundaries, dynamic_analysis
from Pyfrontier.frontier_model._window import _panel
from Pyfrontier.solver._linked import Link, LinkedResult, solve_linked


def dynamic_network_analysis(
    inputs: ArrayLike,
    outputs: ArrayLike,
    *,
    intermediates: Optional[ArrayLike] = None,
    carry: Optional[ArrayLike] = None,
    final_carry: Optional[ArrayLike] = None,
    frontier: FrontierType = "VRS",
    orient: Literal["in", "out"] = "in",
    link: Literal["free", "fixed"] = "free",
    boundary: Literal["free", "fixed"] = "free",
) -> List[LinkedResult]:
    """Link stages within periods and stocks across consecutive periods.

    inputs, intermediates and outputs are positive (T, N, features) panels.
    Without intermediates this reduces to single-stage dynamic_analysis.
    carry and final_carry are nonnegative (T - 1, N, stocks) panels at
    the first and second stages respectively. For T > 1 supply at least
    one. Omit a stock panel to leave that stage unlinked across time.

    All peer weights are nonnegative, with returns to scale per stage
    and period. One radial factor bounds the first-stage inputs or expands
    the second-stage outputs in every period. Projected intermediate flows
    and boundary stocks must match at both ends. A fixed link or boundary
    additionally preserves the observed quantities of that kind.

    With two stages, weights[2*t + s] refers to period t and stage s,
    both zero-based. targets contains T intermediate vectors, followed
    by T - 1 stocks per supplied panel, first carry then final_carry,
    in time order within each panel.
    """
    if link not in ("free", "fixed"):
        raise ValueError("link must be 'free' or 'fixed'")
    if intermediates is None:
        if final_carry is not None:
            raise ValueError("final_carry requires intermediates")
        return dynamic_analysis(
            inputs, outputs, carry, frontier=frontier, orient=orient, boundary=boundary
        )
    if boundary not in ("free", "fixed"):
        raise ValueError("boundary must be 'free' or 'fixed'")
    x = _panel(inputs, "inputs")
    z = _panel(intermediates, "intermediates")
    y = _panel(outputs, "outputs")
    if not x.shape[:2] == z.shape[:2] == y.shape[:2]:
        raise ValueError("all panels must have the same periods and units")
    periods, units = x.shape[:2]
    if periods > 1 and carry is None and final_carry is None:
        raise ValueError("supply carry or final_carry for more than one period")
    links = [
        Link(2 * t, 2 * t + 1, values, link == "fixed") for t, values in enumerate(z)
    ]
    for stage, panel in enumerate((carry, final_carry)):
        if panel is None:
            continue
        for t, values in enumerate(_boundaries(panel, periods, units)):
            node = 2 * t + stage
            links.append(Link(node, node + 2, values, boundary == "fixed"))
    return solve_linked(
        periods * 2,
        {2 * t: values for t, values in enumerate(x)},
        {2 * t + 1: values for t, values in enumerate(y)},
        links,
        frontier,
        orient,
    )
