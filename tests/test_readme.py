import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


def _examples():
    text = README.read_text(encoding="utf-8")
    examples = []
    for match in re.finditer(r"^```python[ \t]*\n(.*?)^```[ \t]*$", text, re.M | re.S):
        line = text.count("\n", 0, match.start(1)) + 1
        examples.append(pytest.param(line, match.group(1), id=f"README.md-{line}"))
    assert examples, "No Python examples found in README.md"
    return examples


@pytest.mark.parametrize(("line", "source"), _examples())
def test_readme_example(line, source):
    code = compile("\n" * (line - 1) + source, str(README), "exec", dont_inherit=True)
    exec(code, {"__name__": "__main__"})
