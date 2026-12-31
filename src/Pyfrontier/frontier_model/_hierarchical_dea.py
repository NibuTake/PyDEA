from typing import List, Union

import numpy as np

from Pyfrontier.domain.result import BaseResult
from Pyfrontier.frontier_model import EnvelopDEA


class HierarchalDEA:
    def __init__(self, dea_model: EnvelopDEA) -> None:
        self.dea = dea_model
        self.result: List[List[BaseResult]] = []

    def fit(
        self,
        inputs: np.ndarray,
        outputs: np.ndarray,
        index: Union[np.ndarray, float] = np.nan,
    ) -> None:
        while True:
            self.dea.fit(inputs, outputs, index)
            self.result.append([r for r in self.dea.result if r.score == 1])

            if len(self.dea._get_dmu(False)) == 0:
                break

            inputs = self.dea._get_inputs(False)
            outputs = self.dea._get_outputs(False)
            index = self.dea._get_index(False)

    @property
    def results(self) -> List[List[BaseResult]]:
        """Alias for result, consistent with the other fitted models."""
        return self.result
