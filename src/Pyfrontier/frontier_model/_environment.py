from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike


def _environment(
    environment: ArrayLike, bandwidth: ArrayLike, n: int
) -> Tuple[np.ndarray, np.ndarray]:
    z = np.asarray(environment, dtype=float)
    h = np.asarray(bandwidth, dtype=float)
    if z.ndim != 2 or z.shape[0] != n or not z.size or not np.isfinite(z).all():
        raise ValueError("environment must be a finite matrix with one row per unit")
    if h.ndim == 0:
        h = np.full(z.shape[1], float(h))
    if h.shape != (z.shape[1],) or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError(
            "bandwidth must be finite and nonnegative, scalar or one per covariate"
        )
    return z, h
