from typing import Any

import numpy as np
import pulp
import pytest

from Pyfrontier.frontier_model import EnvelopDEA
from Pyfrontier.solver import _lp


class FakeProblem(pulp.LpProblem):
    """Counts solves by solver name. A solver that holds an error raises it."""

    def __init__(self):
        super().__init__("fake")

    def solve(self, solver: Any = None, **options):
        name, kwargs, calls, error = solver
        calls.append((name, kwargs))
        if error is not None:
            raise error
        return _lp.OPTIMAL


def small_problem():
    problem = pulp.LpProblem("small", pulp.LpMaximize)
    x = _lp.add_variable(problem, "x")
    problem += x
    problem += 2 * x <= 3
    return problem, x


@pytest.fixture(autouse=True)
def forget_the_selected_solver():
    _lp._working_solver.cache_clear()
    yield
    _lp._working_solver.cache_clear()


@pytest.fixture
def install(monkeypatch):
    """Replace PuLP's CBC and HiGHS, each with an optional error to raise."""

    def _install(**errors):
        calls = []
        for name, attribute in (("cbc", "PULP_CBC_CMD"), ("highs", "HiGHS")):
            if name not in errors:
                monkeypatch.delattr(pulp, attribute, raising=False)
                continue
            monkeypatch.setattr(
                pulp,
                attribute,
                lambda _name=name, **kwargs: (_name, kwargs, calls, errors[_name]),
                raising=False,
            )
        monkeypatch.setattr(_lp, "_probe", FakeProblem)
        return calls

    return _install


@pytest.fixture
def bad_cpu_type():
    return OSError(86, "Bad CPU type in executable")


def test_solve_returns_the_status_and_sets_the_variables():
    problem, x = small_problem()
    assert _lp.solve(problem) == _lp.OPTIMAL
    assert x.value() == pytest.approx(1.5)


def test_infeasible_problem_keeps_its_status():
    problem, x = small_problem()
    problem += x >= 2
    status = _lp.solve(problem)
    assert status == _lp.INFEASIBLE
    with pytest.raises(RuntimeError, match=r"^Small model for row 4: Infeasible$"):
        _lp.require_optimal(status, "Small model", 4)


def test_variables_are_bounded_and_named_by_index():
    problem = pulp.LpProblem("names", pulp.LpMinimize)
    first, second = _lp.add_variables(problem, "w", [0, 3], low=2.0)
    problem += first + second
    assert _lp.solve(problem) == _lp.OPTIMAL
    assert (first.name, second.name) == ("w_0", "w_3")
    assert (first.value(), second.value()) == pytest.approx((2, 2))


def test_bundled_cbc_is_preferred_and_receives_its_options(install):
    calls = install(cbc=None, highs=None)
    _lp.solve(FakeProblem(), msg=True, gap=1e-10, cbc_options=["revised"])
    assert {name for name, _ in calls} == {"cbc"}
    assert calls[-1][1] == {"msg": True, "gapRel": 1e-10, "options": ["revised"]}


def test_highs_replaces_a_cbc_that_cannot_run(install, bad_cpu_type):
    calls = install(cbc=bad_cpu_type, highs=None)
    for _ in range(2):
        _lp.solve(FakeProblem(), gap=1e-12, cbc_options=["ratio 1e-12"])
    # One probe per candidate, then only the solver that worked.
    assert [name for name, _ in calls] == ["cbc", "highs", "highs", "highs"]
    assert calls[-1][1] == {"msg": False, "gapRel": 1e-12}


def test_highs_is_used_when_pulp_has_no_cbc(install):
    calls = install(highs=None)
    _lp.solve(FakeProblem())
    assert {name for name, _ in calls} == {"highs"}


def test_missing_solvers_are_reported_with_a_remedy(install, bad_cpu_type):
    install(cbc=bad_cpu_type)
    with pytest.raises(RuntimeError, match="pip install") as caught:
        _lp.solve(FakeProblem())
    assert "Bad CPU type" in str(caught.value)


def test_dea_runs_on_highs_when_cbc_cannot(monkeypatch, bad_cpu_type):
    pytest.importorskip("highspy")

    def broken(**kwargs):
        raise bad_cpu_type

    monkeypatch.setattr(pulp, "PULP_CBC_CMD", broken, raising=False)
    dea = EnvelopDEA("CRS", "in")
    dea.fit(np.array([[2.0], [1.0]]), np.array([[1.0], [1.0]]))
    assert [r.score for r in dea.result] == [0.5, 1.0]
