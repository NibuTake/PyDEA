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


def test_named_test_source_is_opt_in_and_requires_one_match():
    lookup = runpy.run_path(str(TOOL))["lookup"]
    files = {
        "tests/test_peer_dea.py": "def test_peer(): PeerDEA()\n",
        "tests/test_misc.py": "def test_misc(): PeerDEA()\n",
        "tests/test_peers.py": "def test_unrelated(): Other()\n",
    }
    assert "def test_peer" not in lookup(files, [], "PeerDEA")
    result = lookup(files, [], "PeerDEA", show_test=True)
    assert "tests/test_peer_dea.py:1\ndef test_peer()" in result
    assert "tests/test_misc.py" in result and "def test_misc" not in result
    assert "test_unrelated" not in result
    files["tests/test_peer.py"] = "def test_overlap(): PeerDEA()\n"
    ambiguous = lookup(files, [], "PeerDEA", show_test=True)
    assert "No unique test module" in ambiguous
    assert "def test_" not in ambiguous
    assert "No unique test module" in lookup(files, [], "Unknown", show_test=True)


def test_show_model_test_from_cli():
    result = subprocess.check_output(
        [
            sys.executable,
            str(TOOL),
            "DirectionalResult",
            "active_weights",
            "--tests",
            "DirectionalDEA",
            "--show-test",
        ],
        text=True,
    )
    assert "class DirectionalResult" in result
    assert "def active_weights" in result
    assert "test_directional_dea.py:1" in result
    assert "def test_reduce_one_input_with_a_fixed_output" in result
