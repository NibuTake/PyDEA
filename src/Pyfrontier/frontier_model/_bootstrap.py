from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import Frontier, FrontierType
from Pyfrontier.frontier_model._data import positive_units
from Pyfrontier.solver._linked import solve_linked


@dataclass(frozen=True)
class BootstrapResult:
    """Input efficiency estimates for one row, on the Farrell scale.

    bias is score minus corrected. lower and upper are pointwise bounds.
    The b-th entry of replicates uses the same reference set for every
    row and can exceed one when the new frontier is less productive.
    """

    id: int
    score: float
    corrected: float
    bias: float
    lower: float
    upper: float
    replicates: np.ndarray


def _scores(x: np.ndarray, y: np.ndarray, frontier: FrontierType) -> np.ndarray:
    if frontier == "CRS" and x.shape[1] == y.shape[1] == 1:
        ratios = x[:, 0] / y[:, 0]
        values = ratios.min() / ratios
    else:
        plans = solve_linked(1, {0: x}, {0: y}, [], frontier, "in")
        values = np.array([p.score for p in plans])
    if (
        not np.isfinite(values).all()
        or (values <= 0).any()
        or (values > 1 + 1e-6).any()
    ):
        raise RuntimeError("Invalid input efficiency. Check the scale of the data.")
    return np.minimum(values, 1.0)


def _estimates(
    scores: np.ndarray, draws: np.ndarray, confidence: float
) -> List[BootstrapResult]:
    distances = 1.0 / scores
    errors = 1.0 / draws - distances
    adjusted = distances - errors.mean(axis=0)
    tail = (1.0 - confidence) / 2
    low, high = np.quantile(errors, [tail, 1 - tail], axis=0)
    endpoints = np.array([adjusted, distances - low, distances - high])
    if not np.isfinite(endpoints).all() or (endpoints <= 0).any():
        raise RuntimeError("Invalid corrected distance or interval")
    corrected, lower, upper = 1.0 / endpoints
    return [
        BootstrapResult(
            i,
            float(v),
            float(corrected[i]),
            float(v - corrected[i]),
            float(lower[i]),
            float(upper[i]),
            draws[:, i].copy(),
        )
        for i, v in enumerate(scores)
    ]


def bootstrap_analysis(
    inputs: ArrayLike,
    outputs: ArrayLike,
    *,
    n_resamples: int,
    seed: int,
    frontier: FrontierType = "VRS",
    confidence: float = 0.95,
    bandwidth: Optional[float] = None,
) -> List[BootstrapResult]:
    """Homogeneous smooth bootstrap for radial input efficiency.

    Supply finite strictly positive 2D arrays with matching unit order.
    Assumes independent units with a common input inefficiency distribution
    independent of location on the frontier. Unsuitable for overlapping
    windows, repeated runs of the same task or a panel of dependent units.

    We smooth reciprocal scores with a Gaussian kernel reflected at one
    and rescale to preserve the reflected second moment. The default
    bandwidth is 1.06 times the RMS distance from one times n**(-1/5).
    Supply a positive bandwidth in reciprocal-score units for sensitivity
    analysis. Bias correction and basic pointwise intervals use reciprocal
    distances before inversion. Quantiles use linear interpolation.

    Specify at least two draws and a nonnegative integer seed. The local
    NumPy generator leaves global random state untouched. Budget for
    n * (n_resamples + 1) serial LPs except in scalar CRS problems.
    """
    for name, value, minimum in (("n_resamples", n_resamples, 2), ("seed", seed, 0)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if bandwidth is not None and (
        isinstance(bandwidth, (bool, np.bool_))
        or not np.isfinite(bandwidth)
        or bandwidth <= 0
    ):
        raise ValueError("bandwidth must be finite and positive")
    Frontier(frontier)
    units = positive_units(inputs, outputs, None, None)
    x, y = units.inputs, units.outputs
    n = len(x)
    scores = _scores(x, y, frontier)
    offsets = 1.0 / scores - 1.0
    peak = float(offsets.max())
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("A nondegenerate efficiency distribution is required")
    sigma = peak * float(np.sqrt(np.mean((offsets / peak) ** 2)))
    h = (1.06 * n ** (-0.2)) * sigma if bandwidth is None else float(bandwidth)
    norm = np.hypot(sigma, h)
    rng = np.random.default_rng(int(seed))
    draws = np.empty((int(n_resamples), n))
    for b in range(int(n_resamples)):
        sample = rng.choice(offsets, size=n)
        # Folding symmetric noise is equivalent to sampling both reflected signs.
        smooth = 1 + np.abs(
            (sigma / norm) * sample + (h / norm) * sigma * rng.standard_normal(n)
        )
        scale = scores * smooth
        # A score evaluated at scale[i] * x[i] must be converted back to x[i].
        draws[b] = scale * _scores(x * scale[:, None], y, frontier)
    return _estimates(scores, draws, confidence)
