from typing import Iterable, Iterator, Tuple

import numpy as np


def active_weights(
    weights: Iterable[float], threshold: float
) -> Iterator[Tuple[int, float]]:
    """Select unmodified peer intensities with their solver positions."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    return (
        (index, weight)
        for index, weight in enumerate(map(float, weights))
        if weight > threshold
    )
