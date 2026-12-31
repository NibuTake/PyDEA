import numpy as np
import pytest

from Pyfrontier.frontier_model import (
    FDH,
    SBMDEA,
    DirectionalDEA,
    EnvelopDEA,
    HierarchalDEA,
)


@pytest.mark.parametrize(
    "model",
    [
        FDH(),
        SBMDEA(),
        EnvelopDEA("VRS", "in"),
        DirectionalDEA(),
        HierarchalDEA(EnvelopDEA("VRS", "in")),
    ],
)
def test_result_names_refer_to_same_rows(model):
    assert model.results is model.result
    x = np.array([[1.0], [2.0]])
    y = np.ones_like(x)
    if isinstance(model, DirectionalDEA):
        model.fit(x, y, gx=[1.0], gy=[0.0])
    else:
        model.fit(x, y)
    assert model.results is model.result
    assert model.results


def test_fdh_alias_follows_refit():
    model = FDH()
    model.fit([[1], [2]], [[1], [1]])
    previous = model.results
    model.fit([[3]], [[1]])
    assert len(previous) == 2
    assert len(model.results) == 1
    assert model.results is model.result
