from abc import ABC, abstractmethod
from typing import Optional, Sequence

from Pyfrontier.domain.result import BaseResult


class SolverTools:
    def _dict_to_list(self, _dict: dict) -> list:
        return list(_dict.values())

    def _rounder(self, v: Optional[float]) -> float:
        if v is None:
            raise RuntimeError("Solver did not return a numeric value")
        return round(v, 6)


class BaseSolver(SolverTools, ABC):
    @abstractmethod
    def apply(self) -> Sequence[BaseResult]:
        pass

    @abstractmethod
    def _solve_problem(self, o: int) -> BaseResult:
        pass
