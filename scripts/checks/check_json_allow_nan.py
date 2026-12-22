#!/usr/bin/env python3
"""Fail when a script writes JSON to disk without allow_nan=False.

Fix: add `allow_nan=False` to the `json.dumps(...)` or `json.dump(...)` call named in the
error so NaN/Inf cannot land in a report that later JSON parsers reject.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKIP_DIR_NAMES = {"Output", "__pycache__"}
STREAM_ATTRS = {"stdout", "stderr", "wfile"}


def _is_json_call(node: ast.AST, func_name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == func_name
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "json"
    )


def _allows_nan_false(node: ast.Call) -> bool:
    allow = next((kw for kw in node.keywords if kw.arg == "allow_nan"), None)
    return allow is not None and isinstance(allow.value, ast.Constant) and allow.value.value is False


def _helper_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _extract_dumps_call(
    expr: ast.AST,
    scopes: list[dict[str, ast.Call]],
    helpers: dict[str, ast.Call] | None = None,
) -> ast.Call | None:
    """Resolve an expression written to disk back to an underlying json.dumps(...) call if any."""
    helpers = helpers or {}
    if _is_json_call(expr, "dumps"):
        return expr
    if isinstance(expr, ast.Name):
        for scope in reversed(scopes):
            if expr.id in scope:
                return scope[expr.id]
        return None
    if isinstance(expr, ast.Call):
        helper = _helper_name(expr.func)
        if helper and helper in helpers:
            return helpers[helper]
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "encode":
            return _extract_dumps_call(expr.func.value, scopes, helpers)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _extract_dumps_call(expr.left, scopes, helpers) or _extract_dumps_call(
            expr.right, scopes, helpers
        )
    return None


def collect_json_helpers(tree: ast.AST) -> dict[str, ast.Call]:
    helpers: dict[str, ast.Call] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for stmt in node.body:
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                dump = _extract_dumps_call(stmt.value, [{}], helpers)
                if dump is not None:
                    helpers[node.name] = dump
                    break
    return helpers


class DumpWriteVisitor(ast.NodeVisitor):
    def __init__(self, helpers: dict[str, ast.Call] | None = None) -> None:
        self.scopes: list[dict[str, ast.Call]] = [{}]
        self.helpers = helpers or {}
        self.hits: list[tuple[int, str]] = []
        self._seen_lines: set[tuple[int, str]] = set()

    def _record(self, lineno: int, kind: str) -> None:
        key = (lineno, kind)
        if key not in self._seen_lines:
            self._seen_lines.add(key)
            self.hits.append(key)

    def _visit_scoped(self, node: ast.AST) -> None:
        self.scopes.append({})
        self.generic_visit(node)
        self.scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scoped(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scoped(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scoped(node)

    def _track_assignment(self, target: ast.AST, value: ast.AST | None) -> None:
        if not isinstance(target, ast.Name) or value is None:
            return
        dump = _extract_dumps_call(value, self.scopes, self.helpers)
        if dump is not None:
            self.scopes[-1][target.id] = dump
        elif target.id in self.scopes[-1]:
            del self.scopes[-1][target.id]

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self._track_assignment(node.targets[0], node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._track_assignment(node.target, node.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if _is_json_call(node, "dump"):
            if not _allows_nan_false(node):
                self._record(node.lineno, "json.dump")
        elif isinstance(node.func, ast.Attribute) and node.func.attr in {"write_text", "write_bytes", "write"}:
            # Skip console/HTTP stream writes (sys.stdout.write, self.wfile.write, etc.).
            if not (
                node.func.attr == "write"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr in STREAM_ATTRS
            ):
                arg: ast.AST | None = None
                if node.args:
                    arg = node.args[0]
                else:
                    kw = next((k for k in node.keywords if k.arg == "data"), None)
                    if kw is not None:
                        arg = kw.value
                if arg is not None:
                    dump = _extract_dumps_call(arg, self.scopes, self.helpers)
                    if dump is not None and not _allows_nan_false(dump):
                        self._record(dump.lineno, "json.dumps")
        self.generic_visit(node)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors: list[str] = []
    files = sorted(
        path
        for path in (REPO / "scripts").rglob("*.py")
        if not any(part in SKIP_DIR_NAMES or part.startswith(".") for part in path.relative_to(REPO).parts)
    )
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = DumpWriteVisitor(collect_json_helpers(tree))
        visitor.visit(tree)
        rel = path.relative_to(REPO).as_posix()
        for lineno, kind in visitor.hits:
            errors.append(
                f"{rel}:{lineno}: JSON write uses {kind} without allow_nan=False. "
                f"Fix: add allow_nan=False to that {kind}(...) call."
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
