from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

from Pyfrontier.domain.result import BaseResult

# Slacks below this share of the unit's own value are solver noise. CBC returns
# eight significant digits. Noise on efficient units stays below 1e-7 unless a
# column spans several orders of magnitude, where CBC can exceed this limit.
_SLACK_TOLERANCE = 1e-6


def _column_scale(data: np.ndarray) -> np.ndarray:
    """Largest value of each column, or 1 for a column of zeros.

    Solver tolerances are absolute. Dividing by this scale keeps the units of
    the data from deciding whether an error is small.
    """
    largest = data.max(axis=0)
    return np.where(largest > 0, largest, 1.0).astype(float)


def _own_scale(data: np.ndarray, o: int) -> np.ndarray:
    """Values of row o, with the column's scale in place of zeros."""
    return np.where(data[o] > 0, data[o], _column_scale(data)).astype(float)


def _without_noise(slacks: Sequence[float], scale: np.ndarray) -> List[float]:
    values = np.asarray(slacks, dtype=float)
    return np.where(values > _SLACK_TOLERANCE * scale, values, 0.0).tolist()


class SolverTools:
    def _rounder(self, v: Optional[float], decimals: int = 6) -> float:
        if v is None:
            raise RuntimeError("Solver did not return a numeric value")
        return round(v, decimals)


class BaseSolver(SolverTools, ABC):
    @abstractmethod
    def apply(self) -> Sequence[BaseResult]:
        pass

    @abstractmethod
    def _solve_problem(self, o: int) -> BaseResult:
        pass
