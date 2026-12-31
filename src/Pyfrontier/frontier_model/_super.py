from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import EnvelopResult, FrontierType
from Pyfrontier.frontier_model._data import positive_units
from Pyfrontier.frontier_model._dea import EnvelopDEA


def super_efficiency(
    inputs: ArrayLike,
    outputs: ArrayLike,
    orient: Literal["in", "out"] = "in",
    *,
    frontier: FrontierType = "CRS",
    index: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
) -> List[Tuple[EnvelopResult, int]]:
    """Rank observations using radial leave-one-out DEA.

    Return (result, rank) pairs in input order. Larger input factors and
    smaller output factors rank first. Equal reported scores share a rank,
    and the next rank skips the tied positions (1, 1, 3). Each result's
    weights follow the original row order with the evaluated row omitted.

    Raises:
        ValueError: Invalid orientation, frontier, IDs, labels or data.
            Provide positive finite matrices with at least two rows.
        RuntimeError: A row has no optimal leave-one-out solution. This
            can happen under VRS even when ordinary DEA is feasible.
    """
    if orient not in ("in", "out"):
        raise ValueError("orient must be 'in' or 'out'")
    units = positive_units(inputs, outputs, index, labels)
    model = EnvelopDEA(frontier, orient, super_efficiency=True)
    model.fit(units.inputs, units.outputs, index=units.index, labels=units.labels)

    scores = sorted((row.score for row in model.result), reverse=orient == "in")
    ranks: Dict[float, int] = {}
    for position, score in enumerate(scores, start=1):
        ranks.setdefault(score, position)
    return [(row, ranks[row.score]) for row in model.result]
