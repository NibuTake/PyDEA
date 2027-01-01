from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.frontier_model._panel import Identifier, _ids, _panel
from Pyfrontier.solver._malmquist import output_distances


@dataclass(frozen=True)
class MalmquistResult:
    """One unit's productivity change between adjacent periods.

    d01 evaluates period 1 data against period 0 technology. In all four
    output distances, the first digit denotes the reference period and the
    second the observation period, with 0 earlier and 1 later.
    """

    previous_period: Identifier
    period: Identifier
    unit: Identifier
    productivity_change: float
    efficiency_change: float
    technical_change: float
    d00: float
    d01: float
    d10: float
    d11: float

    @property
    def technical_change_factors(self) -> Tuple[float, float]:
        """Frontier shifts at the previous and current observations, in order.

        Hold the observation fixed and divide its output distance under the
        old technology by that under the new technology. The two ratios are
        d00 / d10 and d01 / d11. Values above one indicate progress at the
        corresponding observation. Their geometric mean is technical_change.
        """
        return self.d00 / self.d10, self.d01 / self.d11


def malmquist_index(
    inputs: ArrayLike,
    outputs: ArrayLike,
    *,
    period_ids: Optional[Sequence[Identifier]] = None,
    unit_ids: Optional[Sequence[Identifier]] = None,
) -> List[MalmquistResult]:
    """Output-oriented Malmquist productivity index with constant returns.

    Supply balanced, finite and strictly positive (period, unit, feature)
    panels in time order. Units and feature definitions must correspond
    between periods. IDs default to the original axis positions.

    Output distances are reciprocals of radial expansion factors. The
    index is the geometric mean of d01/d00 and d11/d10. Efficiency change
    is d11/d00 and technical change is the remaining multiplicative factor.
    Values above one indicate growth, catch-up and frontier progress,
    respectively. Returns one row per adjacent pair and unit in that order.
    """
    x = _panel(inputs, "inputs")
    y = _panel(outputs, "outputs")
    if x.shape[:2] != y.shape[:2]:
        raise ValueError("inputs and outputs must have the same periods and units")
    periods, units = x.shape[:2]
    if periods < 2:
        raise ValueError("Malmquist analysis requires at least two periods")
    dates = _ids(period_ids, periods, "period_ids")
    labels = _ids(unit_ids, units, "unit_ids")
    results = []
    d00 = output_distances(x[0], y[0], x[0], y[0])
    for t in range(1, periods):
        d01 = output_distances(x[t - 1], y[t - 1], x[t], y[t])
        d10 = output_distances(x[t], y[t], x[t - 1], y[t - 1])
        d11 = output_distances(x[t], y[t], x[t], y[t])
        efficiency = d11 / d00
        growth = np.sqrt(d01 / d00) * np.sqrt(d11 / d10)
        for i, unit in enumerate(labels):
            results.append(
                MalmquistResult(
                    previous_period=dates[t - 1],
                    period=dates[t],
                    unit=unit,
                    productivity_change=float(growth[i]),
                    efficiency_change=float(efficiency[i]),
                    technical_change=float(growth[i] / efficiency[i]),
                    d00=float(d00[i]),
                    d01=float(d01[i]),
                    d10=float(d10[i]),
                    d11=float(d11[i]),
                )
            )
        d00 = d11
    return results
