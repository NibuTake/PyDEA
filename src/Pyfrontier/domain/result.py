import abc
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from Pyfrontier.domain import DMU
from Pyfrontier.domain._weights import active_weights


@dataclass(frozen=True)
class BaseResult(abc.ABC):
    score: float
    id: int
    dmu: DMU


@dataclass(frozen=True)
class EnvelopResult(BaseResult):
    """
    - score: efficiency
    - id:
    - dmu:
    - weight:
    - x_slack:
    - y_slack:
    - orientation: "in" for input-oriented, "out" for output-oriented
    - label: optional string identifier
    - uncontrollable_index: columns on the oriented side that the score leaves alone
    """

    score: float
    id: int
    dmu: DMU
    weights: List[float]
    x_slack: List[float]
    y_slack: List[float]
    orientation: Literal["in", "out"]
    label: Optional[str] = None
    uncontrollable_index: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        pass

    def reference_weights(self, *, threshold: float = 0.0) -> Dict[int, float]:
        """Return a fresh mapping from local weight positions to intensities.

        Keys are zero-based indices into weights. Super-efficiency omits
        the evaluated row, so positions after that gap shift down by one.
        Keep weights strictly above a finite, nonnegative threshold without
        rescaling. Custom observation IDs and labels do not affect the keys.
        """
        return dict(active_weights(self.weights, threshold))

    @property
    def is_efficient(self) -> bool:
        if self.score == 1:
            return not self.has_slack
        else:
            return False

    @property
    def has_slack(self) -> bool:
        if np.sum(self.x_slack) + np.sum(self.y_slack) > 0:
            return True
        else:
            return False

    @property
    def virtual_dmu(self) -> DMU:
        """
        Returns the virtual DMU (projection onto the efficient frontier).

        The virtual DMU represents the target values that an inefficient DMU
        should achieve to become efficient, based on DEA theory.

        For input-oriented models:
            - projected_input = score * original_input - input_slack
            - projected_output = original_output + output_slack

        For output-oriented models:
            - projected_input = original_input - input_slack
            - projected_output = score * original_output + output_slack

        Uncontrollable columns use 1 in place of the score.

        Returns:
            DMU: A new DMU object with projected input and output values
        """
        oriented = self.dmu.input if self.orientation == "in" else self.dmu.output
        level = np.full(len(oriented), float(self.score))
        level[list(self.uncontrollable_index)] = 1.0
        if self.orientation == "in":
            projected_input = level * self.dmu.input - np.array(self.x_slack)
            projected_output = self.dmu.output + np.array(self.y_slack)
        else:  # "out"
            projected_input = self.dmu.input - np.array(self.x_slack)
            projected_output = level * self.dmu.output + np.array(self.y_slack)

        return DMU(
            input=projected_input,
            output=projected_output,
            id=self.dmu.id,
        )


@dataclass(frozen=True)
class MultipleResult(BaseResult):
    """
    - score: efficiency
    - id:
    - dmu:
    - x_weight:
    - y_weight:
    - bias:
    - label: optional string identifier
    """

    score: float
    id: int
    dmu: DMU
    x_weight: List[float]
    y_weight: List[float]
    bias: float
    label: Optional[str] = None

    def __post_init__(self) -> None:
        pass

    @property
    def is_efficient(self) -> bool:
        if self.score == 1:
            return True
        else:
            return False


def _slack_target(dmu: DMU, x_slack: List[float], y_slack: List[float]) -> DMU:
    return DMU(
        input=dmu.input - np.asarray(x_slack),
        output=dmu.output + np.asarray(y_slack),
        id=dmu.id,
        label=dmu.label,
    )


@dataclass(frozen=True)
class AdditiveResult(BaseResult):
    """Additive slacks and peer weights for one observation.

    id is the solver row position. dmu.id and dmu.label identify the
    original observation, including any custom index and label.
    x_slack lists input excesses and y_slack lists output shortfalls,
    both in the original units. The solver leaves score as NaN.
    The weights are peer intensities in solver row order.
    """

    score: float
    id: int
    dmu: DMU
    x_slack: List[float]
    y_slack: List[float]
    weights: List[float]
    label: Optional[str] = None

    def reference_weights(self, *, threshold: float = 0.0) -> Dict[int, float]:
        """Return a fresh mapping from solver row positions to intensities.

        Keys are zero-based and independent of custom IDs and labels.
        Keep weights strictly above a finite, nonnegative threshold without
        rescaling.
        """
        return dict(active_weights(self.weights, threshold))

    @property
    def is_efficient(self) -> bool:
        if np.sum(self.x_slack) + np.sum(self.y_slack) > 0:
            return False
        else:
            return True

    @property
    def virtual_dmu(self) -> DMU:
        """Return a fresh target using the reported slacks.

        Subtract input excesses and add output shortfalls. A zero objective
        weight can leave improvements in that dimension unreported.
        """
        return _slack_target(self.dmu, self.x_slack, self.y_slack)


@dataclass(frozen=True)
class DirectionalResult(BaseResult):
    """Directional distance, reference weights and target along the chosen ray."""

    weights: List[float]
    gx: np.ndarray
    gy: np.ndarray
    label: Optional[str] = None

    def reference_weights(self, *, threshold: float = 0.0) -> Dict[int, float]:
        """Return peer intensities keyed by zero-based input row position.

        Keep weights strictly above a finite nonnegative threshold without
        rescaling. The weighted peer may differ from the directional target
        when there is slack. IDs and labels do not affect the keys.
        """
        return dict(active_weights(self.weights, threshold))

    @property
    def virtual_dmu(self) -> DMU:
        """Target before slacks, which may differ from the weighted peer."""
        return DMU(
            input=self.dmu.input - self.score * self.gx,
            output=self.dmu.output + self.score * self.gy,
            id=self.dmu.id,
            label=self.dmu.label,
        )


@dataclass(frozen=True)
class SBMResult(BaseResult):
    """Non-oriented SBM score, absolute slacks and unscaled peer weights."""

    x_slack: List[float]
    y_slack: List[float]
    weights: List[float]
    label: Optional[str] = None

    def reference_weights(self, *, threshold: float = 0.0) -> Dict[int, float]:
        """Map zero-based input row positions to recovered SBM intensities.

        Keys are independent of custom IDs and labels. Each call returns a
        new dictionary. Keep weights strictly above the finite, nonnegative
        threshold without rescaling them.
        """
        return dict(active_weights(self.weights, threshold))

    @property
    def is_efficient(self) -> bool:
        return abs(self.score - 1.0) <= 1e-7

    @property
    def virtual_dmu(self) -> DMU:
        """Projection onto the frontier in the observed unit's original units."""
        return _slack_target(self.dmu, self.x_slack, self.y_slack)
