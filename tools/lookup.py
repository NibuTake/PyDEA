"""Locate Python definitions, matching methods and direct test references."""

import argparse
import ast
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Union

Definition = Union[ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef]


def _fragment(path: str, lines: List[str], node: Definition, name: str) -> str:
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    body = "\n".join(lines[start - 1 : node.end_lineno])
    return f"{path}:{start}  {name}\n{body}"


def _mentions(module: ast.Module, names: Set[str]) -> bool:
    return any(
        (isinstance(node, ast.Name) and node.id in names)
        or (isinstance(node, ast.Attribute) and node.attr in names)
        for node in ast.walk(module)
    )


def lookup(files: Dict[str, str], symbols: Sequence[str], tests: Optional[str]) -> str:
    """Find top-level definitions, direct methods and test file paths."""
    wanted = set(symbols)
    references = {tests} if tests else wanted
    matches: List[str] = []
    paths: List[str] = []
    for path, source in sorted(files.items()):
        if not path.endswith(".py"):
            continue
        if path.startswith("tests/") and Path(path).name.startswith("test_"):
            if _mentions(ast.parse(source, filename=path), references):
                paths.append(path)
            continue
        if not path.startswith("src/Pyfrontier/"):
            continue
        lines = source.splitlines()
        for node in ast.parse(source, filename=path).body:
            if not isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if node.name in wanted:
                matches.append(_fragment(path, lines, node, node.name))
            elif isinstance(node, ast.ClassDef):
                for method in node.body:
                    if (
                        isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and method.name in wanted
                    ):
                        name = f"{node.name}.{method.name}"
                        matches.append(_fragment(path, lines, method, name))
    if paths:
        matches.append("Test references:\n" + "\n".join(paths))
    return "\n\n".join(matches)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="+", help="Exact unqualified Python names")
    parser.add_argument("--tests", help="Look for this name in tests instead")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8-sig")
        for folder in ("src/Pyfrontier", "tests")
        for p in (root / folder).rglob("*.py")
    }
    print(lookup(files, args.symbols, args.tests))


if __name__ == "__main__":
    main()
