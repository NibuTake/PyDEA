from typing import List, Literal, Optional

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import DMU, DMUSet, EnvelopResult
from Pyfrontier.frontier_model._data import positive_units


def _peer_order(units: DMUSet) -> np.ndarray:
    return np.array(
        sorted(
            range(units.N),
            key=lambda j: (tuple(units.inputs[j]), tuple(-units.outputs[j])),
        )
    )


class FDH:
    """Radial Free Disposal Hull against single observed reference units.

    Input scores are contraction factors (at most one). Output scores
    are expansion factors (at least one). A score of one can still have
    slack. Use the result's is_efficient property to check both.

    Args:
        orient: "in" to contract inputs or "out" to expand outputs.
    """

    def __init__(self, orient: Literal["in", "out"] = "in") -> None:
        if orient not in ("in", "out"):
            raise ValueError("orient must be 'in' or 'out'")
        self.orient = orient
        self.DMUs: Optional[DMUSet] = None
        self.result: List[EnvelopResult] = []

    def fit(
        self,
        inputs: ArrayLike,
        outputs: ArrayLike,
        index: Optional[ArrayLike] = None,
        labels: Optional[ArrayLike] = None,
    ) -> None:
        """Evaluate rows of strictly positive finite input and output matrices.

        Each observation is eligible as its own peer. Ties favor smaller
        inputs in column order, then larger outputs in column order, then
        the earliest row. Each result has one unit weight in original row
        order. Optional integer IDs and labels identify the evaluated row.
        """
        units = positive_units(inputs, outputs, index, labels)
        order = _peer_order(units)
        self.result = [self._evaluate(units, order, i) for i in range(units.N)]
        self.DMUs = units

    def _evaluate(self, units: DMUSet, order: np.ndarray, i: int) -> EnvelopResult:
        x, y = units.inputs[i], units.outputs[i]
        # Self-reference makes any peer worse in even one dimension unnecessary.
        feasible = (units.inputs <= x).all(axis=1) & (units.outputs >= y).all(axis=1)
        peers = order[np.asarray(feasible)[order]]
        if self.orient == "in":
            scores = (units.inputs[peers] / x).max(axis=1)
            best = scores.argmin()
            target_x, target_y = scores[best] * x, y
        else:
            scores = (units.outputs[peers] / y).min(axis=1)
            best = scores.argmax()
            target_x, target_y = x, scores[best] * y

        peer = peers[best]
        weights = [0.0] * units.N
        weights[peer] = 1.0
        label = units.get_label(i)
        return EnvelopResult(
            score=float(scores[best]),
            id=i,
            dmu=DMU(x, y, units.get_id(i), label),
            weights=weights,
            x_slack=np.maximum(0, target_x - units.inputs[peer]).tolist(),
            y_slack=np.maximum(0, units.outputs[peer] - target_y).tolist(),
            orientation=self.orient,
            label=label,
        )

    @property
    def results(self) -> List[EnvelopResult]:
        """Alias for result, consistent with the other fitted models."""
        return self.result
