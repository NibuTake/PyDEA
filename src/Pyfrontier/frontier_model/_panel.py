from typing import List, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike

Identifier = Union[int, str]


def _panel(values: ArrayLike, name: str) -> np.ndarray:
    panel = np.array(values, dtype=float, copy=True)
    if panel.ndim != 3 or not panel.size:
        raise ValueError(f"{name} must have nonempty (period, unit, feature) axes")
    if not np.isfinite(panel).all() or (panel <= 0).any():
        raise ValueError(f"{name} must be finite and strictly positive")
    return panel


def _ids(
    ids: Optional[Sequence[Identifier]], length: int, name: str
) -> Sequence[Identifier]:
    if ids is None:
        return range(length)
    if isinstance(ids, (str, bytes)) or len(ids) != length:
        raise ValueError(f"{name} must have length {length}")
    values: List[Identifier] = []
    for value in ids:
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            values.append(int(value))
        else:
            raise ValueError(f"{name} must contain integers or strings")
    if len(set(values)) != length:
        raise ValueError(f"{name} must be unique")
    return values
