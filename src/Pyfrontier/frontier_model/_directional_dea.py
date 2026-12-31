from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import DirectionalResult, DMUSet, Frontier, FrontierType
from Pyfrontier.domain.parallel import NumberOfJobs
from Pyfrontier.frontier_model._data import row_index, row_labels
from Pyfrontier.solver._directional_solver import DirectionalSolver


def _matrix(values: ArrayLike, name: str) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"{name} must be a nonempty 2D matrix")
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return data


def _direction(values: ArrayLike, shape: Tuple[int, ...], name: str) -> np.ndarray:
    direction = np.asarray(values, dtype=float)
    if direction.shape == (shape[1],):
        direction = np.broadcast_to(direction, shape)
    if direction.shape != shape:
        raise ValueError(f"{name} must have shape ({shape[1]},) or {shape}")
    return _matrix(direction, name).copy()


class DirectionalDEA:
    """Directional distance function on the observed production set.

    The score is the largest nonnegative beta such that the observed unit
    can reduce its inputs by beta * gx and expand its outputs by beta * gy
    simultaneously. A zero score excludes improvement along this direction
    only. The model does not perform a second slack optimization.

    Args:
        frontier: Returns to scale (VRS, CRS, NIRS or NDRS).
        n_jobs: Number of worker processes.
    """

    def __init__(self, frontier: FrontierType = "VRS", n_jobs: int = 1) -> None:
        self.frontier = Frontier(frontier).value
        self.n_jobs = NumberOfJobs(n_jobs).value
        self.DMUs: Optional[DMUSet] = None
        self._result: List[DirectionalResult] = []

    def fit(
        self,
        inputs: ArrayLike,
        outputs: ArrayLike,
        gx: ArrayLike,
        gy: ArrayLike,
        index: ArrayLike = np.nan,
        labels: Optional[ArrayLike] = None,
    ) -> None:
        """Evaluate every row relative to all rows, including itself.

        Inputs and outputs are finite nonnegative 2D arrays with one row
        per unit. Each direction is a nonnegative vector shared across
        units or a matrix with the shape of the corresponding data. At
        least one direction component per unit must be positive.

        Raises:
            ValueError: For invalid data or directions.
            RuntimeError: When the LP has no optimal solution, e.g. an
                unbounded output direction under constant returns to scale.
        """
        x = _matrix(inputs, "inputs")
        y = _matrix(outputs, "outputs")
        if x.shape[0] != y.shape[0]:
            raise ValueError("inputs and outputs must have the same number of rows")
        gx = _direction(gx, x.shape, "gx")
        gy = _direction(gy, y.shape, "gy")
        if not (gx.any(axis=1) | gy.any(axis=1)).all():
            raise ValueError("Each DMU needs a nonzero direction")
        units = DMUSet(
            x.copy(),
            y.copy(),
            row_index(index, len(x)),
            labels=row_labels(labels, len(x)),
        )
        solver = DirectionalSolver(self.frontier, units, gx, gy, self.n_jobs)
        self._result = solver.apply()
        self.DMUs = units

    @property
    def result(self) -> List[DirectionalResult]:
        """Results in the original row order."""
        return self._result

    @property
    def results(self) -> List[DirectionalResult]:
        """Alias for result, consistent with the other fitted models."""
        return self.result
