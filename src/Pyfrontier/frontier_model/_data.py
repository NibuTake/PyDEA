from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from Pyfrontier.domain import DMUSet


def _positive_matrix(values: ArrayLike, name: str) -> np.ndarray:
    data = np.array(values, dtype=float, copy=True)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"{name} must be a nonempty 2D matrix")
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError(f"{name} must be finite and strictly positive")
    return data


def positive_units(
    inputs: ArrayLike,
    outputs: ArrayLike,
    index: Optional[ArrayLike],
    labels: Optional[ArrayLike],
) -> DMUSet:
    x = _positive_matrix(inputs, "inputs")
    y = _positive_matrix(outputs, "outputs")
    if len(x) != len(y):
        raise ValueError("inputs and outputs must have the same number of rows")
    return DMUSet(x, y, row_index(index, len(x)), labels=row_labels(labels, len(x)))


def row_index(index: Optional[ArrayLike], size: int) -> Union[np.ndarray, float]:
    if index is None or (isinstance(index, (float, np.floating)) and np.isnan(index)):
        return np.nan
    ids = np.asarray(index)
    if ids.shape != (size,) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("index must contain one integer per DMU")
    return ids


def row_labels(labels: Optional[ArrayLike], size: int) -> Optional[np.ndarray]:
    if labels is None:
        return None
    values = np.asarray(labels, dtype=object)
    if values.shape != (size,):
        raise ValueError("labels must contain one label per DMU")
    return values
