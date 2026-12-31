from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import EnvelopResult, FrontierType
from Pyfrontier.frontier_model._dea import EnvelopDEA

Identifier = Union[int, str]


@dataclass(frozen=True)
class WindowResult:
    """One observation compared with the peers in positions [start, stop).

    period and unit are the original identifiers. The underlying result
    uses local, period-major row numbers. Its weight at index k refers to
    period position start + k // N and unit position k % N.
    """

    start: int
    stop: int
    period: Identifier
    unit: Identifier
    result: EnvelopResult


def _panel(values: ArrayLike, name: str) -> np.ndarray:
    panel = np.array(values, dtype=float, copy=True)
    if panel.ndim != 3 or not panel.size:
        raise ValueError(f"{name} must have nonempty (period, unit, feature) axes")
    if not np.isfinite(panel).all() or (panel <= 0).any():
        raise ValueError(f"{name} must be finite and strictly positive")
    return panel


def _ids(
    ids: Optional[Sequence[Identifier]], length: int, name: str
) -> Sequence[Identifier]:
    if ids is None:
        return range(length)
    if isinstance(ids, (str, bytes)) or len(ids) != length:
        raise ValueError(f"{name} must have length {length}")
    values: List[Identifier] = []
    for value in ids:
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            values.append(int(value))
        else:
            raise ValueError(f"{name} must contain integers or strings")
    if len(set(values)) != length:
        raise ValueError(f"{name} must be unique")
    return values


def window_analysis(
    inputs: ArrayLike,
    outputs: ArrayLike,
    width: int,
    *,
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

    Returns one row per window, period and unit, in that order. For T
    periods and N units this gives (T - width + 1) * width * N rows.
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
    if orient not in ("in", "out"):
        raise ValueError("orient must be 'in' or 'out'")
    dates = _ids(period_ids, periods, "period_ids")
    names = _ids(unit_ids, units, "unit_ids")

    model = EnvelopDEA(frontier, orient, n_jobs=n_jobs)
    rows: List[WindowResult] = []
    for start in range(periods - width + 1):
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
