from dataclasses import dataclass
from typing import Dict, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain._weights import active_weights


@dataclass(frozen=True)
class NetworkSavings:
    """Absolute input reductions and one joint optimum, in original cost units."""

    id: int
    stage_savings: Tuple[float, ...]
    total_saving: float
    projected_costs: np.ndarray
    weights: np.ndarray
    targets: Tuple[np.ndarray, ...]

    def reference_weights(
        self, stage: Union[int, np.integer], *, threshold: float = 0.0
    ) -> Dict[int, float]:
        """Return peer shares for a zero-based stage of the joint optimum.

        Keys are positions in the supplied rows, including the target when
        it is a peer. Each call returns a new dictionary. Keep shares
        strictly above the finite, nonnegative threshold without rescaling.
        The separate stage savings may require different peer mixtures.
        """
        if isinstance(stage, bool) or not isinstance(stage, (int, np.integer)):
            raise TypeError("stage must be an integer")
        index = int(stage)
        if not 0 <= index < self.weights.shape[0]:
            raise IndexError("stage outside the joint plan")
        return dict(active_weights(self.weights[index], threshold))

    def savings_against(
        self, baseline: ArrayLike, *, relative: bool = False
    ) -> np.ndarray:
        """Compare the joint plan to one baseline cost per stage.

        Supply a finite, nonnegative vector in stage order and in the same
        units as the projected costs. With the target's original costs,
        the signed differences sum to total_saving up to solver tolerance.
        A negative value means the plan exceeds that stage's baseline.

        Set relative=True for fractions of the corresponding baseline
        costs. Every baseline entry must then be strictly positive.
        Neither comparison re-optimizes the plan.
        """
        if np.iscomplexobj(baseline):
            raise ValueError("baseline must be real")
        try:
            costs = np.asarray(baseline, dtype=float)
        except (TypeError, OverflowError) as exc:
            raise ValueError("baseline must contain real costs") from exc
        if costs.ndim != 1 or costs.shape != self.projected_costs.shape:
            raise ValueError("baseline must have one entry per stage")
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("baseline must be finite and nonnegative")
        if relative and (costs == 0).any():
            raise ValueError("relative savings require a positive baseline")
        savings = costs - self.projected_costs
        return savings / costs if relative else savings
