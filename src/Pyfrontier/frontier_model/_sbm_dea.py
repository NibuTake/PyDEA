from typing import List, Optional

import numpy as np

from Pyfrontier.domain import DMUSet, Frontier, FrontierType, SBMResult
from Pyfrontier.domain.parallel import NumberOfJobs
from Pyfrontier.solver._sbm_solver import SBMSolver


def _positive_matrix(values, name):
    data = np.array(values, dtype=float, copy=True)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"{name} must be a nonempty 2D matrix")
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError(f"{name} must be finite and strictly positive")
    return data


class SBMDEA:
    """Tone's non-oriented slacks-based measure (SBM) of efficiency.

    Minimize the ratio of one minus mean relative input excess to one
    plus mean relative output shortfall, with equal weights within each
    group. A score of one indicates efficiency.

    Args:
        frontier: Returns to scale (VRS, CRS, NIRS or NDRS).
        n_jobs: Number of worker processes.
    """

    def __init__(self, frontier: FrontierType = "VRS", n_jobs: int = 1):
        self.frontier = Frontier(frontier).value
        self.n_jobs = NumberOfJobs(n_jobs).value
        self.DMUs: Optional[DMUSet] = None
        self._result: List[SBMResult] = []

    def fit(
        self,
        inputs: np.ndarray,
        outputs: np.ndarray,
        index: np.ndarray = np.nan,
        labels: Optional[np.ndarray] = None,
    ) -> None:
        """Evaluate each row against the entire data set, including itself.

        Inputs and outputs must be finite, strictly positive matrices
        with one row per unit. Optional integer IDs and labels follow
        the same row order.

        Raises:
            ValueError: For invalid data, IDs or labels.
            RuntimeError: If the transformed LP has no valid optimum.
        """
        x = _positive_matrix(inputs, "inputs")
        y = _positive_matrix(outputs, "outputs")
        if len(x) != len(y):
            raise ValueError("inputs and outputs must have the same number of rows")
        if not (isinstance(index, (float, np.floating)) and np.isnan(index)):
            index = np.asarray(index)
            if index.shape != (len(x),) or not np.issubdtype(index.dtype, np.integer):
                raise ValueError("index must contain one integer per DMU")
        if labels is not None and np.shape(labels) != (len(x),):
            raise ValueError("labels must contain one label per DMU")

        units = DMUSet(x, y, index, labels=labels)
        self._result = SBMSolver(self.frontier, units, self.n_jobs).apply()
        self.DMUs = units

    @property
    def result(self) -> List[SBMResult]:
        """Results in original row order, including slacks in original units."""
        return self._result
