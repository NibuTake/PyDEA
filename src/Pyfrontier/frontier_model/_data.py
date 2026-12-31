import numpy as np

from Pyfrontier.domain import DMUSet


def _positive_matrix(values, name):
    data = np.array(values, dtype=float, copy=True)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"{name} must be a nonempty 2D matrix")
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError(f"{name} must be finite and strictly positive")
    return data


def positive_units(inputs, outputs, index, labels):
    if index is None:
        index = np.nan
    x = _positive_matrix(inputs, "inputs")
    y = _positive_matrix(outputs, "outputs")
    if len(x) != len(y):
        raise ValueError("inputs and outputs must have the same number of rows")
    if not (isinstance(index, (float, np.floating)) and np.isnan(index)):
        index = np.asarray(index)
        if index.shape != (len(x),) or not np.issubdtype(index.dtype, np.integer):
            raise ValueError("index must contain one integer per DMU")
    if labels is not None and np.shape(labels) != (len(x),):
        raise ValueError("labels must contain one label per DMU")

    return DMUSet(x, y, index, labels=labels)
