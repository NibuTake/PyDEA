from dataclasses import dataclass
from typing import List, Tuple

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


def fdh_paths(inputs: ArrayLike, outputs: ArrayLike) -> List[FDHPath]:
    """Choose the nearest dominating observation one FDH layer at a time.

    Use strictly positive, finite, nonempty 2D matrices. A row dominates
    another when no input is larger, no output is smaller, and at least
    one inequality is strict. Repeatedly removing all undominated rows
    defines the successive layers. Duplicates share a layer.

    For each step, minimize the sum of absolute changes divided by each
    column's range over the original sample. Constant columns contribute
    zero. Ties favor the earliest original row. Distances are local to a
    step. The final peer need not be the closest on the first frontier.

    Returns one path per input row in the original order. The algorithm
    compares each pair of rows, without building a full distance matrix.
    """
    units = positive_units(inputs, outputs, None, None)
    costs = np.column_stack((units.inputs, -units.outputs))
    ranges = np.ptp(costs, axis=0)
    ranges[ranges == 0] = 1.0

    # Lexicographic order puts every strict dominator before its descendants.
    order = np.lexsort(costs.T[::-1])
    levels = np.zeros(units.N, dtype=int)
    paths: List[Tuple[int, ...]] = [()] * units.N
    for row in order:
        i = int(row)
        better = (costs <= costs[i]).all(axis=1) & (costs < costs[i]).any(axis=1)
        previous = int(levels[better].max()) if better.any() else 0
        levels[i] = previous + 1
        paths[i] = (i,)
        if previous:
            peers = np.flatnonzero(better & (levels == previous))
            distances = ((costs[i] - costs[peers]) / ranges).sum(axis=1)
            parent = int(peers[distances.argmin()])
            paths[i] += paths[parent]

    return [FDHPath(i, int(levels[i]), path) for i, path in enumerate(paths)]
