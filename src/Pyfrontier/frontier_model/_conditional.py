from dataclasses import dataclass
from typing import List, Literal, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import DMUSet, EnvelopResult, Frontier, FrontierType
from Pyfrontier.frontier_model._data import positive_units
from Pyfrontier.frontier_model._fdh import FDH, _peer_order
from Pyfrontier.solver import EnvelopeSolver


@dataclass(frozen=True)
class ConditionalResult:
    """One observation and its fit within its environmental neighborhood.

    id is the original position. peers lists all eligible positions, including
    the evaluated row. result.id and result.weights refer to that local list.
    """

    id: int
    peers: Tuple[int, ...]
    result: EnvelopResult


def _environment(
    environment: ArrayLike, bandwidth: ArrayLike, n: int
) -> Tuple[np.ndarray, np.ndarray]:
    z = np.asarray(environment, dtype=float)
    h = np.asarray(bandwidth, dtype=float)
    if z.ndim != 2 or z.shape[0] != n or not z.size or not np.isfinite(z).all():
        raise ValueError("environment must be a finite matrix with one row per unit")
    if h.ndim == 0:
        h = np.full(z.shape[1], float(h))
    if h.shape != (z.shape[1],) or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError(
            "bandwidth must be finite and nonnegative, scalar or one per covariate"
        )
    return z, h


def conditional_analysis(
    inputs: ArrayLike,
    outputs: ArrayLike,
    environment: ArrayLike,
    bandwidth: ArrayLike,
    *,
    frontier: Union[FrontierType, Literal["FDH"]] = "VRS",
    orient: Literal["in", "out"] = "in",
) -> List[ConditionalResult]:
    """Fit local DEA or FDH frontiers within closed rectangular neighborhoods.

    Use finite, strictly positive 2D inputs and outputs. Environment is a
    finite (units, covariates) matrix. Each peer must differ from the evaluated
    unit by at most the specified bandwidth in every column. A scalar applies
    to all columns. Zero enforces exact matching in the supplied units.

    Environmental variables control membership before constructing each
    frontier. They do not enter the radial objective. FDH uses an observed
    peer. The other frontiers allow linear combinations of local peers under
    the selected returns to scale. No bandwidth selection is performed.

    Check the number of peers before interpreting a high score. Isolated
    observations necessarily receive a score of one.
    """
    units = positive_units(inputs, outputs, None, None)
    z, h = _environment(environment, bandwidth, units.N)
    if orient not in ("in", "out"):
        raise ValueError("orient must be 'in' or 'out'")
    if frontier != "FDH":
        Frontier(frontier)

    rows: List[ConditionalResult] = []
    for i in range(units.N):
        with np.errstate(over="ignore"):
            mask = np.all(np.abs(z - z[i]) <= h, axis=1)
        indices = np.flatnonzero(mask)
        peers = tuple(int(j) for j in indices)
        local = DMUSet(units.inputs[indices], units.outputs[indices])
        pos = int(np.searchsorted(indices, i))
        if frontier == "FDH":
            result = FDH(orient)._evaluate(local, _peer_order(local), pos)
        else:
            result = EnvelopeSolver(orient, frontier, local)._solve_problem(pos)
        rows.append(ConditionalResult(i, peers, result))
    return rows
