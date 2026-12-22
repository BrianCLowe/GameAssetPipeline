#!/usr/bin/env python3
"""Fail when agent-facing docs or script usage text cite a missing path or CLI flag.

Fix: update the documented command to a real `scripts/...` path and a flag that
the target script's argparse actually accepts, or add the missing flag/path.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DOC_GLOBS = (
    "README.md",
    ".env.example",
    "skills/**/*.md",
    "rules/**/*.md",
    "docs/**/*.md",
    "scripts/**/*.py",
    "scripts/**/*.ps1",
)

PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])(?:"
    r"scripts[/\\][A-Za-z0-9_./\\-]+\.(?:py|ps1|json|txt)"
    r"|skills[/\\][A-Za-z0-9_.-]+[/\\]SKILL\.md"
    r"|rules[/\\][A-Za-z0-9_.-]+\.md"
    r"|docs[/\\]agent-data-optics-plan\.md"
    r")"
)
STALE_PATH_RE = re.compile(r"ArtSource[/\\]Scripts[/\\][A-Za-z0-9_.-]+")
INVOCATION_RE = re.compile(
    r"(?:python(?:3)?\s+(?:scripts[/\\])?|scripts[/\\])([A-Za-z0-9_.-]+\.py)([^\n`]*)"
)
FLAG_RE = re.compile(r"(--[A-Za-z0-9][A-Za-z0-9_-]*)")

LENS_TO_SCRIPT = {
    "material": "artcraft_qa_inspect.py",
    "texture": "artcraft_qa_inspect.py",
    "vector": "artcraft_qa_inspect.py",
    "ui": "artcraft_qa_inspect.py",
    "edit_drift": "artcraft_qa_inspect.py",
    "turnaround": "artcraft_qa_inspect.py",
    "mesh": "mesh_qa_inspect.py",
    "gate1": "mesh_qa_inspect.py",
    "ue_gpu": "ue_gpu_asset_qa.py",
    "gate2": "ue_gpu_asset_qa.py",
    "character": "learned_optics.py",
}

# data_optics.py forwards unknown flags; it has no argparse of its own.
SKIP_FLAG_SCRIPTS = {"data_optics.py"}


def iter_docs() -> list[Path]:
    files: list[Path] = []
    for pattern in DOC_GLOBS:
        files.extend(REPO.glob(pattern))
    return sorted({p for p in files if p.is_file()})


def argparse_flags(path: Path) -> set[str]:
    flags: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                flags.add(arg.value)
    return flags


def script_index() -> dict[str, Path]:
    return {p.name: p for p in (REPO / "scripts").rglob("*.py")}


def lens_from_rest(rest: str) -> str | None:
    for tok in rest.strip().split():
        cleaned = tok.strip("`\"'")
        if cleaned.startswith("-"):
            return None
        if cleaned:
            return cleaned.replace("-", "_")
    return None


def check_paths(docs: list[Path]) -> list[str]:
    errors: list[str] = []
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        rel = doc.relative_to(REPO).as_posix()
        for match in STALE_PATH_RE.finditer(text):
            errors.append(
                f"{rel}: stale path `{match.group(0)}`. "
                "Fix: point the command at `scripts/<name>.py` in this repo."
            )
        for match in PATH_RE.finditer(text):
            cited = match.group(0).replace("\\", "/")
            if not (REPO / cited).exists():
                errors.append(
                    f"{rel}: documented path `{cited}` does not exist. "
                    "Fix: correct the path or restore the missing file."
                )
    return errors


def check_flags(docs: list[Path], scripts: dict[str, Path]) -> list[str]:
    errors: list[str] = []
    flag_cache = {name: argparse_flags(path) for name, path in scripts.items()}
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        rel = doc.relative_to(REPO).as_posix()
        for match in INVOCATION_RE.finditer(text):
            script = match.group(1)
            rest = match.group(2)
            if script not in scripts:
                continue
            flags = FLAG_RE.findall(rest)
            if not flags:
                continue
            target = script
            known = flag_cache[script]
            if script == "data_optics.py":
                lens = lens_from_rest(rest)
                if lens in LENS_TO_SCRIPT:
                    target = LENS_TO_SCRIPT[lens]
                    known = flag_cache[target]
                else:
                    continue
            elif script in SKIP_FLAG_SCRIPTS:
                continue
            for flag in flags:
                if flag not in known:
                    errors.append(
                        f"{rel}: `{script}` documents `{flag}`, but `{target}` does not accept it. "
                        f"Fix: change the documented command to a real flag on `{target}`, "
                        f"or add `{flag}` to that script's argparse."
                    )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    docs = iter_docs()
    scripts = script_index()
    errors = check_paths(docs) + check_flags(docs, scripts)
    if errors:
        print(f"ERROR: {len(errors)} documented CLI/path claim(s) do not match the repo.", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"agent CLI/path check OK ({len(docs)} files, {len(scripts)} scripts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
