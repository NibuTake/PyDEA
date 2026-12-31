from typing import List, Optional

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import DMUSet, Frontier, FrontierType, SBMResult
from Pyfrontier.domain.parallel import NumberOfJobs
from Pyfrontier.frontier_model._data import positive_units
from Pyfrontier.solver._sbm_solver import SBMSolver


class SBMDEA:
    """Tone's non-oriented slacks-based measure (SBM) of efficiency.

    Minimize the ratio of one minus mean relative input excess to one
    plus mean relative output shortfall, with equal weights within each
    group. A score of one indicates efficiency.

    Args:
        frontier: Returns to scale (VRS, CRS, NIRS or NDRS).
        n_jobs: Number of worker processes.
    """

    def __init__(self, frontier: FrontierType = "VRS", n_jobs: int = 1) -> None:
        self.frontier = Frontier(frontier).value
        self.n_jobs = NumberOfJobs(n_jobs).value
        self.DMUs: Optional[DMUSet] = None
        self._result: List[SBMResult] = []

    def fit(
        self,
        inputs: ArrayLike,
        outputs: ArrayLike,
        index: ArrayLike = np.nan,
        labels: Optional[ArrayLike] = None,
    ) -> None:
        """Evaluate each row against the entire data set, including itself.

        Inputs and outputs must be finite, strictly positive matrices
        with one row per unit. Optional integer IDs and labels follow
        the same row order.

        Raises:
            ValueError: For invalid data, IDs or labels.
            RuntimeError: If the transformed LP has no valid optimum.
        """
        units = positive_units(inputs, outputs, index, labels)
        self._result = SBMSolver(self.frontier, units, self.n_jobs).apply()
        self.DMUs = units

    @property
    def result(self) -> List[SBMResult]:
        """Results in original row order, including slacks in original units."""
        return self._result

    @property
    def results(self) -> List[SBMResult]:
        """Alias for result, consistent with the other fitted models."""
        return self.result
