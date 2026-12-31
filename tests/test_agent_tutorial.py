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
