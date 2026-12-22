#!/usr/bin/env python3
"""Fail when a script writes JSON without allow_nan=False.

Fix: add `allow_nan=False` to the `json.dumps(...)` call named in the error so
NaN/Inf cannot land in a report that later JSON parsers reject.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _is_json_dumps(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "dumps"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "json"
    )


def _allows_nan_false(node: ast.Call) -> bool:
    allow = next((kw for kw in node.keywords if kw.arg == "allow_nan"), None)
    return allow is not None and isinstance(allow.value, ast.Constant) and allow.value.value is False


class DumpWriteVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.assigned: dict[str, ast.Call] = {}
        self.hits: list[tuple[int, str]] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        if _is_json_dumps(node.value) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self.assigned[node.targets[0].id] = node.value
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr == "write_text" and node.args:
            arg = node.args[0]
            dump = None
            if _is_json_dumps(arg):
                dump = arg
            elif isinstance(arg, ast.Name) and arg.id in self.assigned:
                dump = self.assigned[arg.id]
            if dump is not None and not _allows_nan_false(dump):
                self.hits.append((dump.lineno, "json.dumps"))
        self.generic_visit(node)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors: list[str] = []
    files = sorted((REPO / "scripts").rglob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = DumpWriteVisitor()
        visitor.visit(tree)
        rel = path.relative_to(REPO).as_posix()
        for lineno, _kind in visitor.hits:
            errors.append(
                f"{rel}:{lineno}: JSON write uses json.dumps without allow_nan=False. "
                "Fix: add allow_nan=False to that json.dumps(...) call."
            )
    if errors:
        print(f"ERROR: {len(errors)} JSON write(s) still allow NaN.", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"json allow_nan check OK ({len(files)} scripts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
