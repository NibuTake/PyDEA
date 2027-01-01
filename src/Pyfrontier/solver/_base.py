from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np
import pulp

from Pyfrontier.domain.result import BaseResult

# Slacks below this share of the unit's own value are solver noise. CBC returns
# eight significant digits, and noise on efficient units stays below 1e-7.
_SLACK_TOLERANCE = 1e-6


def _own_scale(data: np.ndarray, o: int) -> np.ndarray:
    """Positive per-column scale of row o. A zero entry uses its column's maximum."""
    column_max = data.max(axis=0)
    return np.where(
        data[o] > 0, data[o], np.where(column_max > 0, column_max, 1.0)
    ).astype(float)


def _without_noise(slacks: Sequence[float], scale: np.ndarray) -> List[float]:
    values = np.asarray(slacks, dtype=float)
    return np.where(values > _SLACK_TOLERANCE * scale, values, 0.0).tolist()


class SolverTools:
    def _dict_to_list(self, _dict: dict) -> list:
        return list(_dict.values())

    def _rounder(self, v: Optional[float]) -> float:
        if v is None:
            raise RuntimeError("Solver did not return a numeric value")
        return round(v, 6)

    def _require_optimal(self, status: int, model: str, o: int) -> None:
        if status != pulp.LpStatusOptimal:
            raise RuntimeError(f"{model} for row {o}: {pulp.LpStatus[status]}")


class BaseSolver(SolverTools, ABC):
    @abstractmethod
    def apply(self) -> Sequence[BaseResult]:
        pass

    @abstractmethod
    def _solve_problem(self, o: int) -> BaseResult:
        pass
