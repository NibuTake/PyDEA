import runpy
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "lookup.py"


def test_lookup_returns_definitions_and_test_paths_without_importing():
    lookup = runpy.run_path(str(TOOL))["lookup"]
    files = {
        "src/Pyfrontier/model.py": (
            "raise RuntimeError('never import')\n"
            "@decorator\nclass Row:\n    def peers(self): return {}\n"
            "class Other:\n    @property\n    def peers(self): return []\n"
            "def unrelated(): pass\n"
        ),
        "tests/test_row.py": "def test_row(): Row()\n",
        "tests/test_other.py": "def test_alt(): factory.peers()\n",
        "tests/test_docs.py": "# Row\nname = 'peers'\n",
    }
    answer = lookup(files, ["Row", "peers"], None)
    assert "model.py:2  Row\n@decorator" in answer
    assert "model.py:6  Other.peers\n    @property" in answer
    assert answer.count("def peers") == 2
    assert "unrelated" not in answer
    assert "test_row.py" in answer and "test_other.py" in answer
    assert "test_docs.py" not in answer
    assert lookup(files, ["missing"], None) == ""


def test_lookup_for_window_result_from_another_directory(tmp_path):
    answer = subprocess.check_output(
        [
            sys.executable,
            str(TOOL),
            "WindowResult",
            "reference_weights",
            "--tests",
            "window_analysis",
        ],
        cwd=tmp_path,
        text=True,
    )
    assert "class WindowResult" in answer
    assert "def peer_position" in answer
    assert "LinkedResult.reference_weights" in answer
    assert "tests/frontier_model/test_window.py" in answer
    assert "tests/frontier_model/test_sbm_dea.py" not in answer
