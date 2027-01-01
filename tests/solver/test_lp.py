import numpy as np
import pulp
import pytest

from Pyfrontier.frontier_model import EnvelopDEA
from Pyfrontier.solver import _lp


def small_problem():
    problem = pulp.LpProblem("small", pulp.LpMaximize)
    x = pulp.LpVariable("x", lowBound=0)
    problem += x
    problem += 2 * x <= 3
    return problem, x


def recording(name, calls, error=None):
    """A solver that records its arguments, then fails or sets every variable to 1."""

    class Recorder(pulp.LpSolver):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs

        def actualSolve(self, lp, **_):
            calls.append((name, self.kwargs))
            if error is not None:
                raise error
            for variable in lp.variables():
                variable.varValue = 1.0
            lp.assignStatus(pulp.LpStatusOptimal)
            return pulp.LpStatusOptimal

    return Recorder


@pytest.fixture(autouse=True)
def forget_the_selected_solver():
    _lp._working_solver.cache_clear()
    yield
    _lp._working_solver.cache_clear()


@pytest.fixture
def bad_cpu_type():
    return OSError(86, "Bad CPU type in executable")


def test_solve_returns_the_status_and_sets_the_variables():
    problem, x = small_problem()
    assert _lp.solve(problem) == pulp.LpStatusOptimal
    assert x.value() == pytest.approx(1.5)


def test_infeasible_problem_keeps_its_status():
    problem, x = small_problem()
    problem += x >= 2
    assert _lp.solve(problem) == pulp.LpStatusInfeasible


def test_bundled_cbc_is_preferred_and_receives_its_options(monkeypatch):
    calls = []
    monkeypatch.setattr(pulp, "PULP_CBC_CMD", recording("cbc", calls))
    monkeypatch.setattr(pulp, "HiGHS", recording("highs", calls))

    _lp.solve(small_problem()[0], msg=True, gap=1e-10, cbc_options=["revised"])

    assert {name for name, _ in calls} == {"cbc"}
    assert calls[-1][1] == {"msg": True, "gapRel": 1e-10, "options": ["revised"]}


def test_highs_replaces_a_cbc_that_cannot_run(monkeypatch, bad_cpu_type):
    calls = []
    monkeypatch.setattr(pulp, "PULP_CBC_CMD", recording("cbc", calls, bad_cpu_type))
    monkeypatch.setattr(pulp, "HiGHS", recording("highs", calls))

    for _ in range(2):
        _lp.solve(small_problem()[0], gap=1e-12, cbc_options=["ratio 1e-12"])

    # One probe per candidate, then only the solver that worked.
    assert [name for name, _ in calls] == ["cbc", "highs", "highs", "highs"]
    assert calls[-1][1] == {"msg": False, "gapRel": 1e-12}


def test_missing_solvers_are_reported_with_a_remedy(monkeypatch, bad_cpu_type):
    monkeypatch.setattr(pulp, "PULP_CBC_CMD", recording("cbc", [], bad_cpu_type))
    monkeypatch.delattr(pulp, "HiGHS")

    with pytest.raises(RuntimeError, match="pip install") as caught:
        _lp.solve(small_problem()[0])
    assert "Bad CPU type" in str(caught.value)


def test_dea_runs_on_highs_when_cbc_cannot(monkeypatch, bad_cpu_type):
    pytest.importorskip("highspy")
    monkeypatch.setattr(pulp, "PULP_CBC_CMD", recording("cbc", [], bad_cpu_type))
    dea = EnvelopDEA("CRS", "in")
    dea.fit(np.array([[2.0], [1.0]]), np.array([[1.0], [1.0]]))
    assert [r.score for r in dea.result] == [0.5, 1.0]
