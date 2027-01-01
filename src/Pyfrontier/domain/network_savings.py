from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class NetworkSavings:
    """Absolute input reductions and one joint optimum, in original cost units."""

    id: int
    stage_savings: Tuple[float, ...]
    total_saving: float
    projected_costs: np.ndarray
    weights: np.ndarray
    targets: Tuple[np.ndarray, ...]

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
