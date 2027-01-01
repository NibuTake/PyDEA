from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import EnvelopResult, FrontierType
from Pyfrontier.domain._weights import active_weights
from Pyfrontier.frontier_model._dea import EnvelopDEA
from Pyfrontier.frontier_model._panel import Identifier, _ids, _panel


@dataclass(frozen=True)
class WindowResult:
    """One observation compared with the peers in positions [start, stop).

    period and unit are the original identifiers. The underlying result
    uses local, period-major row numbers. Its weight at index k refers to
    period position start + k // N and unit position k % N. The number
    of units per period is N = len(result.weights) // (stop - start).
    """

    start: int
    stop: int
    period: Identifier
    unit: Identifier
    result: EnvelopResult

    def reference_weights(
        self, *, threshold: float = 0.0
    ) -> Dict[Tuple[int, int], float]:
        """Map original (period, unit) positions to peer intensities.

        Positions are zero-based, even with custom IDs. Each call returns a
        new dictionary. Keep weights strictly above the finite, nonnegative
        threshold without rescaling them.
        """
        weights = active_weights(self.result.weights, threshold)
        self._unit_count()
        return {self.peer_position(k): value for k, value in weights}

    def _unit_count(self) -> int:
        width = self.stop - self.start
        count = len(self.result.weights)
        if width <= 0 or not count or count % width:
            raise ValueError("weights must form a balanced window")
        return count // width

    def peer_position(self, index: Union[int, np.integer]) -> Tuple[int, int]:
        """Return the zero-based panel positions of a local weight.

        Labels are not used. Non-integers and booleans raise TypeError.
        Negative indices and indices past the last weight raise IndexError.
        """
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("index must be an integer")
        k = int(index)
        count = len(self.result.weights)
        if not 0 <= k < count:
            raise IndexError("index outside window weights")
        offset, unit = divmod(k, self._unit_count())
        return self.start + offset, unit


def window_analysis(
    inputs: ArrayLike,
    outputs: ArrayLike,
    width: int,
    *,
    step: int = 1,
    frontier: FrontierType = "CRS",
    orient: Literal["in", "out"] = "in",
    period_ids: Optional[Sequence[Identifier]] = None,
    unit_ids: Optional[Sequence[Identifier]] = None,
    n_jobs: int = 1,
) -> List[WindowResult]:
    """Fit a separate radial DEA frontier to each rolling window.

    Use a balanced panel with axes (period, unit, feature). Both arrays
    must be finite and strictly positive. Periods follow the input order,
    even when their IDs are not sorted. Width counts observations in time,
    not calendar intervals. IDs default to the original axis positions.

    Step is the positive number of periods between successive starts.
    Only full windows starting at 0, step, 2 * step, ... are included.
    A step equal to width gives disjoint windows. Larger steps leave gaps.
    Returns one row per window, period and unit, in that order. For T
    periods and N units this gives ((T - width) // step + 1) * width * N rows.
    Retaining overlapping observations exposes changes in the peer set.
    """
    x = _panel(inputs, "inputs")
    y = _panel(outputs, "outputs")
    periods, units = x.shape[:2]
    if x.shape[:2] != y.shape[:2]:
        raise ValueError("inputs and outputs must have the same periods and units")
    if (
        isinstance(width, bool)
        or not isinstance(width, (int, np.integer))
        or not 1 <= width <= periods
    ):
        raise ValueError("width must be an integer between 1 and the period count")
    width = int(width)
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError("step must be a positive integer")
    step = int(step)
    if orient not in ("in", "out"):
        raise ValueError("orient must be 'in' or 'out'")
    dates = _ids(period_ids, periods, "period_ids")
    names = _ids(unit_ids, units, "unit_ids")

    model = EnvelopDEA(frontier, orient, n_jobs=n_jobs)
    rows: List[WindowResult] = []
    for start in range(0, periods - width + 1, step):
        stop = start + width
        model.fit(
            x[start:stop].reshape(width * units, -1),
            y[start:stop].reshape(width * units, -1),
        )
        for row in model.result:
            offset, unit = divmod(row.id, units)
            rows.append(
                WindowResult(start, stop, dates[start + offset], names[unit], row)
            )
    return rows
