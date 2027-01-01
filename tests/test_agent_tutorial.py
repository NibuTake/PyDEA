from pathlib import Path
from runpy import run_path


def test_coding_agent_tutorial():
    path = (
        Path(__file__).resolve().parents[1]
        / "tutorials"
        / "src"
        / "02_advanced"
        / "01_coding_agents.py"
    )
    example = run_path(str(path))
    assert example["with_tests"] < example["tasks_only"]


def test_repair_rules_tutorial():
    path = Path(__file__).resolve().parents[1] / "tutorials"
    relative = Path("02_advanced/02_repair_rules.py")
    source = path / "src" / relative
    assert source.read_text() == (path / "build" / relative).read_text()
    example = run_path(str(source))
    assert example["safe_patch"].tolist() == [True, True, True, False, True, True]
    assert example["rule"] == (True, False, False)
    assert example["cost"].tolist() == [5100, 3200]
    assert example["cheapest_cost"].tolist() == [3900, 3800]
    assert example["oracle"] == 2850 / 3600
    assert example["score"] == 3200 / 3600
    assert not example["retained"]
