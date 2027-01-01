from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.frontier_model._data import positive_units


@dataclass(frozen=True)
class FDHPath:
    """An observed benchmark chain, starting at the evaluated row.

    Positions are zero-based in the original data. Layer one is the
    strongly efficient frontier. An efficient row has a one-element path.
    """

    id: int
    layer: int
    path: Tuple[int, ...]

    def peer_at(self, layer: Union[int, np.integer]) -> int:
        """Return the original row position at an absolute layer on this path.

        Layer one is the frontier. The starting layer returns this row's
        own position. Only integer layers from one to self.layer are valid.
        """
        if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
            raise TypeError("layer must be an integer")
        level = int(layer)
        if not 1 <= level <= self.layer:
            raise ValueError(f"layer must be between 1 and {self.layer}")
        return self.path[self.layer - level]


def _bounds(values: ArrayLike, size: int, name: str) -> np.ndarray:
    message = f"{name} must have {size} finite nonnegative bounds in a vector"
    try:
        if np.iscomplexobj(values):
            raise ValueError(message)
        bounds = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if bounds.shape != (size,) or not np.isfinite(bounds).all() or (bounds < 0).any():
        raise ValueError(message)
    return bounds


def fdh_paths(
    inputs: ArrayLike,
    outputs: ArrayLike,
    *,
    min_outputs: Optional[ArrayLike] = None,
    max_inputs: Optional[ArrayLike] = None,
) -> List[FDHPath]:
    """Choose the nearest dominating observation one FDH layer at a time.

    Use strictly positive, finite, nonempty 2D matrices. A row dominates
    another when no input is larger, no output is smaller, and at least
    one inequality is strict. Repeatedly removing all undominated rows
    defines the successive layers. Duplicates share a layer.

    For each step, minimize the sum of absolute changes divided by each
    column's range over the eligible sample. Constant columns contribute
    zero. Ties favor the earliest original row. Distances are local to a
    step. The final peer need not be the closest on the first frontier.

    Optionally cap each input with max_inputs or require minimum outputs
    with min_outputs, or supply both. Use a finite nonnegative 1D vector
    on each specified side. Only rows satisfying every bound, including
    equality, enter the layers and distance calculation. A zero output
    floor is unrestricted. A zero input cap excludes every row because
    inputs are strictly positive. Validate all data before filtering.

    Returns eligible rows in original order, or an empty list if none
    qualify. Both id and path retain original row positions. The algorithm
    compares each pair of rows, without building a full distance matrix.
    """
    units = positive_units(inputs, outputs, None, None)
    eligible = np.ones(units.N, dtype=bool)
    if min_outputs is not None:
        floor = _bounds(min_outputs, units.outputs.shape[1], "min_outputs")
        eligible &= (units.outputs >= floor).all(axis=1)
    if max_inputs is not None:
        ceiling = _bounds(max_inputs, units.inputs.shape[1], "max_inputs")
        eligible &= (units.inputs <= ceiling).all(axis=1)
    ids = np.flatnonzero(eligible).tolist()
    if not ids:
        return []
    costs = np.column_stack((units.inputs[eligible], -units.outputs[eligible]))

    ranges = np.ptp(costs, axis=0)
    ranges[ranges == 0] = 1.0

    # Lexicographic order puts every strict dominator before its descendants.
    order = np.lexsort(costs.T[::-1])
    levels = np.zeros(len(ids), dtype=int)
    paths: List[Tuple[int, ...]] = [()] * len(ids)
    for row in order:
        i = int(row)
        better = (costs <= costs[i]).all(axis=1) & (costs < costs[i]).any(axis=1)
        previous = int(levels[better].max()) if better.any() else 0
        levels[i] = previous + 1
        paths[i] = (ids[i],)
        if previous:
            peers = np.flatnonzero(better & (levels == previous))
            distances = ((costs[i] - costs[peers]) / ranges).sum(axis=1)
            parent = int(peers[distances.argmin()])
            paths[i] += paths[parent]

    return [FDHPath(ids[i], int(levels[i]), path) for i, path in enumerate(paths)]
