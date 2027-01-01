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


def fdh_paths(
    inputs: ArrayLike, outputs: ArrayLike, *, min_outputs: Optional[ArrayLike] = None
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

    Optionally supply a 1D min_outputs vector with one finite nonnegative
    lower bound per output. Only observations meeting every bound (including
    equality) enter the layers and distance calculation. Zero leaves a
    column unrestricted. All data are validated before filtering.

    Returns eligible rows in original order, or an empty list if none
    qualify. Both id and path retain original row positions. The algorithm
    compares each pair of rows, without building a full distance matrix.
    """
    units = positive_units(inputs, outputs, None, None)
    costs = np.column_stack((units.inputs, -units.outputs))
    ids = list(range(units.N))
    if min_outputs is not None:
        floor = np.asarray(min_outputs, dtype=float)
        if (
            floor.shape != (units.outputs.shape[1],)
            or not np.isfinite(floor).all()
            or (floor < 0).any()
        ):
            raise ValueError(
                "min_outputs must have one finite nonnegative bound per output"
            )
        ids = np.flatnonzero((units.outputs >= floor).all(axis=1)).tolist()
        if not ids:
            return []
        costs = costs[ids]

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
