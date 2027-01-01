from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Link:
    source: int
    target: int
    values: np.ndarray
    fixed: bool
