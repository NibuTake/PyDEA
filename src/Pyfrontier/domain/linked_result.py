from dataclasses import dataclass
from typing import Dict, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class LinkedResult:
    """One system-wide radial factor and a feasible reference plan.

    id is the row position. weights[node, peer] gives the intensity at
    each node. targets holds the projected flows in link order, in their
    original units. Optimal plans need not be unique.
    """

    id: int
    score: float
    weights: np.ndarray
    targets: Tuple[np.ndarray, ...]

    def reference_weights(
        self, node: Union[int, np.integer], *, threshold: float = 0.0
    ) -> Dict[int, float]:
        """Return a new mapping from peer positions to intensities at a node.

        Nodes are zero-based stages for network analysis and periods for
        dynamic analysis. With two stages per period, use 2 * period + stage.
        Keep weights strictly above the finite, nonnegative threshold.
        Do not renormalize the remaining weights.
        """
        if isinstance(node, bool) or not isinstance(node, (int, np.integer)):
            raise TypeError("node must be an integer")
        index = int(node)
        if not 0 <= index < self.weights.shape[0]:
            raise IndexError("node outside the reference plan")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        return {
            peer: float(weight)
            for peer, weight in enumerate(self.weights[index])
            if float(weight) > threshold
        }
