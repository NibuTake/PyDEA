from dataclasses import dataclass
from typing import Dict, List, Tuple

import pulp
from numpy.typing import ArrayLike

from Pyfrontier.domain import Frontier, FrontierType
from Pyfrontier.domain._weights import active_weights
from Pyfrontier.frontier_model._directional_dea import _direction, _matrix
from Pyfrontier.solver._lp import solve


@dataclass(frozen=True)
class UndesirableResult:
    """Directional targets and one feasible reference plan in original order.

    Active and inactive weights both consume inputs. Only active weights
    produce outputs. Targets are points on the direction ray and may have
    input or desirable-output slack. Optimal weights need not be unique.
    """

    id: int
    score: float
    active: Tuple[float, ...]
    inactive: Tuple[float, ...]
    input_target: Tuple[float, ...]
    good_target: Tuple[float, ...]
    bad_target: Tuple[float, ...]

    def reference_weights(self, *, threshold: float = 0.0) -> Dict[int, float]:
        """Map zero-based input row positions to total input intensities.

        Add each peer's active and inactive weights before retaining totals
        strictly above the finite nonnegative threshold. Totals are not
        rescaled. Use active alone to reconstruct outputs.
        """
        if len(self.active) != len(self.inactive):
            raise ValueError("expected one inactive weight per active weight")
        totals = (a + d for a, d in zip(self.active, self.inactive))
        return dict(active_weights(totals, threshold))


def undesirable_analysis(
    inputs: ArrayLike,
    good_outputs: ArrayLike,
    bad_outputs: ArrayLike,
    *,
    gx: ArrayLike,
    gy: ArrayLike,
    gb: ArrayLike,
    frontier: FrontierType = "VRS",
) -> List[UndesirableResult]:
    """Maximize beta for (x - beta gx, y + beta gy, b - beta gb).

    Kuosmanen's weak disposability formulation permits a different level of
    abatement at each peer. Bad outputs must match the target exactly. No
    null-jointness assumption is added. Provide finite nonnegative matrices
    of inputs x, desirable outputs y and undesirable outputs b.

    Each direction is a nonnegative vector shared by all observations or a
    matrix the same shape as its data. At least one direction per row must
    be positive. A zero score rules out improvement along this direction
    only. Nonoptimal LPs (e.g. unbounded under CRS) raise RuntimeError.
    """
    Frontier(frontier)
    x = _matrix(inputs, "inputs")
    y = _matrix(good_outputs, "good_outputs")
    b = _matrix(bad_outputs, "bad_outputs")
    n = len(x)
    if len(y) != n or len(b) != n:
        raise ValueError("all data matrices must have the same number of rows")
    dx = _direction(gx, x.shape, "gx")
    dy = _direction(gy, y.shape, "gy")
    db = _direction(gb, b.shape, "gb")
    if not (dx.any(axis=1) | dy.any(axis=1) | db.any(axis=1)).all():
        raise ValueError("each row needs at least one positive direction component")

    rows: List[UndesirableResult] = []
    for i in range(n):
        lp = pulp.LpProblem(f"abatement_{i}", pulp.LpMaximize)
        beta = pulp.LpVariable("beta", lowBound=0)
        active = [pulp.LpVariable(f"a_{j}", lowBound=0) for j in range(n)]
        inactive = [pulp.LpVariable(f"d_{j}", lowBound=0) for j in range(n)]
        total = [a + d for a, d in zip(active, inactive)]
        lp += beta
        for k in range(x.shape[1]):
            lp += pulp.lpDot(total, x[:, k]) <= x[i, k] - beta * dx[i, k]
        for k in range(y.shape[1]):
            lp += pulp.lpDot(active, y[:, k]) >= y[i, k] + beta * dy[i, k]
        for k in range(b.shape[1]):
            lp += pulp.lpDot(active, b[:, k]) == b[i, k] - beta * db[i, k]
        if frontier == "VRS":
            lp += pulp.lpSum(total) == 1
        elif frontier == "NIRS":
            lp += pulp.lpSum(total) <= 1
        elif frontier == "NDRS":
            lp += pulp.lpSum(total) >= 1
        status = solve(lp)
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(f"Undesirable DEA for row {i}: {pulp.LpStatus[status]}")
        score = max(0.0, beta.value())
        rows.append(
            UndesirableResult(
                i,
                score,
                tuple(w.value() or 0.0 for w in active),
                tuple(w.value() or 0.0 for w in inactive),
                tuple((x[i] - score * dx[i]).tolist()),
                tuple((y[i] + score * dy[i]).tolist()),
                tuple((b[i] - score * db[i]).tolist()),
            )
        )
    return rows
