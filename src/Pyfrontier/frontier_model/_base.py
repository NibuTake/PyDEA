from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

from Pyfrontier.domain import DMUSet
from Pyfrontier.domain.result import BaseResult


class BaseDataEnvelopmentAnalysis(ABC):
    DMUs: Optional[DMUSet]

    @property
    @abstractmethod
    def results(self) -> Sequence[BaseResult]:
        """Rows in the same order as the fitted inputs."""

    @property
    def _units(self) -> DMUSet:
        if self.DMUs is None:
            raise RuntimeError("Call fit() before accessing data")
        return self.DMUs

    def _get_dmu(self, score: int = 1) -> List[BaseResult]:
        if score == 1:
            return [r for r in self.results if r.score == 1]
        else:
            return [r for r in self.results if r.score != 1]

    def _get_inputs(self, score: int) -> np.ndarray:
        ids = [r.id for r in self._get_dmu(score)]
        return self._units.inputs[ids]

    def _get_outputs(self, score: int) -> np.ndarray:
        ids = [r.id for r in self._get_dmu(score)]
        return self._units.outputs[ids]

    def _get_index(self, score: int) -> np.ndarray:
        return np.asarray([r.dmu.id for r in self._get_dmu(score)])
