from typing import List, Literal, Optional, Union

import numpy as np

from Pyfrontier.domain import (
    AssuranceRegion,
    DMUSet,
    EnvelopResult,
    Frontier,
    FrontierType,
    MultipleResult,
)
from Pyfrontier.domain.dmu import BooleanInput
from Pyfrontier.domain.parallel import NumberOfJobs
from Pyfrontier.frontier_model._base import BaseDataEnvelopmentAnalysis
from Pyfrontier.solver import EnvelopeSolver, MultipleSolver


class EnvelopDEA(BaseDataEnvelopmentAnalysis):
    """This is a envelop dea model.

    Args:
        frontier (FrontierType):
            - CRS: Constant Returns to Scale
            - VRS: Variable Returns to Scale
            - NDRS: Non-Decreasing Returns to Scale
            - NIRS: Non-Increasing Returns to Scale
        orient (Literal["in", "out"]): Input or output oriented model.
        super_efficiency (bool, optional): Whether to use super-efficiency. Defaults to False.
        n_jobs (int, optional): The number of parallel jobs to solve DMU programming.
    """

    def __init__(
        self,
        frontier: FrontierType,
        orient: Literal["in", "out"],
        super_efficiency: bool = False,
        n_jobs: int = 1,
    ) -> None:
        self.frontier = Frontier(frontier).value
        self.orient = orient
        self.super_efficiency = BooleanInput(super_efficiency).value
        self.DMUs = None
        self.result: List[EnvelopResult] = []
        self.n_jobs = NumberOfJobs(n_jobs).value

    def fit(
        self,
        inputs: np.ndarray,
        outputs: np.ndarray,
        index: Union[np.ndarray, float] = np.nan,
        uncontrollable_index: Optional[List[int]] = None,
        labels: Optional[np.ndarray] = None,
    ) -> None:
        """Fit envelop model.

        Args:
            inputs (np.ndarray): Inputs of DMUs.
            outputs (np.ndarray): Outputs of DMUs.
            index (np.ndarray, optional): This is ID to identify the DMU. The default is generated as a sequential number.
            uncontrollable_index (List[int], optional): Specifies the index of the variable that will not be improved in DEA. In the case of input-oriented, this means how many columns of input or output are used in the case of output-oriented.
            labels (np.ndarray, optional): String labels for DMUs. Defaults to None.
        """
        # Define data.
        self.DMUs = DMUSet(inputs, outputs, index, labels=labels)
        self._uncontrollable_index = (
            [] if uncontrollable_index is None else uncontrollable_index
        )

        # call solver.
        solver = EnvelopeSolver(
            self.orient,
            self.frontier,
            self.DMUs,
            self._uncontrollable_index,
            is_super_efficiency=self.super_efficiency,
            n_jobs=self.n_jobs,
        )
        self.result = solver.apply()

    @property
    def results(self) -> List[EnvelopResult]:
        """The return value is a list of objects.

        Returns:
            List[EnvelopResult]: [description]
        """
        return self.result


class MultipleDEA(BaseDataEnvelopmentAnalysis):
    """This is a multiplier dea model.

    Args:
        frontier (FrontierType):
            - CRS: Constant Returns to Scale
            - VRS: Variable Returns to Scale
            - NDRS: Non-Decreasing Returns to Scale
            - NIRS: Non-Increasing Returns to Scale
        orient (Literal["in", "out"]): Input or output oriented model.
        n_jobs (int, optional): The number of parallel jobs to solve DMU programming.
    """

    def __init__(
        self,
        frontier: FrontierType,
        orient: Literal["in", "out"],
        n_jobs: int = 1,
    ) -> None:
        self.frontier = Frontier(frontier).value
        self.orient = orient
        self.DMUs = None
        self.result: List[MultipleResult] = []
        self._assurance_region: List[AssuranceRegion] = []
        self.n_jobs = NumberOfJobs(n_jobs).value

    def fit(
        self,
        inputs: np.ndarray,
        outputs: np.ndarray,
        index: Union[np.ndarray, float] = np.nan,
        labels: Optional[np.ndarray] = None,
    ) -> None:
        """Fit multiplier model.

        Args:
            inputs (np.ndarray): Input of DMUs.
            outputs (np.ndarray): Output of DMUs.
            index (np.ndarray, optional): This is ID to identify the DMU. The default is generated as a sequential number.
            labels (np.ndarray, optional): String labels for DMUs. Defaults to None.
        """
        # Define data.
        self.DMUs = DMUSet(inputs, outputs, index, labels=labels)

        # call solver.
        solver = MultipleSolver(
            self.orient,
            self.frontier,
            self.DMUs,
            self._assurance_region,
            n_jobs=self.n_jobs,
        )
        self.result = solver.apply()

    @property
    def results(self) -> List[MultipleResult]:
        """The return value is a list of objects.

        Returns:
            List[MultipleResult]: []
        """
        return self.result

    @property
    def cross_efficiency(self) -> List[float]:
        """This kind of efficiency can rank DMUs with peer evaluation instead of a self-evaluation.

        Returns:
            List[float]: Each values are always less than 1
        """
        n = self._units.N
        matrix = self._cross_efficiency_matrix()
        return [self._get_cross_efficiency(i, matrix) for i in range(n)]

    def _cross_efficiency_matrix(self) -> np.ndarray:
        cross_matrix_list = []
        for r in self.result:
            x_weights = np.vstack([r.x_weight for r in self.result])
            y_weights = np.vstack([r.y_weight for r in self.result])
            input = (r.dmu.input * x_weights).sum(axis=1)
            output = (r.dmu.output * y_weights).sum(axis=1)
            cross_matrix_list.append(output / input)

        return np.vstack(cross_matrix_list)

    def _get_cross_efficiency(self, i: int, cross_matrix: np.ndarray) -> float:
        return np.delete(cross_matrix[i], i).mean()

    def add_assurance_region(
        self,
        type: Literal["in", "out"],
        index_a: int,
        index_b: int,
        coefficient: float,
        operator: Literal["<=", ">="],
    ) -> None:
        """Add additional constrains in the form of ratio multiplier bound.
        - x_a/x_b =< coefficient
        - coefficient <= x_a/x_b

        Args:
            type (Literal["in", "out"]): This indicates whether constraints are imposed on inputs or outputs; it is not related to orient.
            index_a (int): [description]
            index_b (int): [description]
            coefficient (float): [description]
            operator (Literal["<=", ">="], optional): [description]
        """
        self._assurance_region.append(
            AssuranceRegion(type, index_a, index_b, coefficient, operator)
        )

    def _dmu(self, is_eff: bool = True) -> List[MultipleResult]:
        return [r for r in self.result if r.is_efficient == is_eff]

    def _inputs(self, is_eff: bool) -> np.ndarray:
        ids = [r.id for r in self._dmu(is_eff)]
        return self._units.inputs[ids]

    def _outputs(self, is_eff: bool) -> np.ndarray:
        ids = [r.id for r in self._dmu(is_eff)]
        return self._units.outputs[ids]

    def _index(self, is_eff: bool) -> np.ndarray:
        return np.vstack([r.dmu.id for r in self._dmu(is_eff)])
