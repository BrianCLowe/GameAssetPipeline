#!/usr/bin/env python3
"""Fail when a ComfyUI CLI accepts --url without normalize_comfy_url.

Fix: pass `args.url` through `scripts/comfy_url.py:normalize_comfy_url` so a
bare host such as `127.0.0.1` becomes `http://127.0.0.1:8188`.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

from comfy_url import normalize_comfy_url  # noqa: E402


def comfy_cli_scripts() -> list[Path]:
    found: list[Path] = []
    for path in sorted(SCRIPTS.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "COMFY_URL_DEFAULT" in text and "--url" in text:
            found.append(path)
    return found


def uses_normalizer(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = False
    called_on_args_url = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "comfy_url":
            if any(alias.name == "normalize_comfy_url" for alias in node.names):
                imported = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "normalize_comfy_url":
            if node.args and isinstance(node.args[0], ast.Attribute):
                attr = node.args[0]
                if isinstance(attr.value, ast.Name) and attr.value.id == "args" and attr.attr == "url":
                    called_on_args_url = True
    return imported and called_on_args_url


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors: list[str] = []

    got = normalize_comfy_url("127.0.0.1")
    if got != "http://127.0.0.1:8188":
        errors.append(
            f"scripts/comfy_url.py: normalize_comfy_url('127.0.0.1') returned {got!r}. "
            "Fix: default omitted HTTP ports to :8188 and add the http:// scheme."
        )
    got_http = normalize_comfy_url("http://127.0.0.1")
    if got_http != "http://127.0.0.1:8188":
        errors.append(
            f"scripts/comfy_url.py: normalize_comfy_url('http://127.0.0.1') returned {got_http!r}. "
            "Fix: default omitted HTTP ports to :8188."
        )
    got_auth = normalize_comfy_url("http://user:secret@127.0.0.1")
    if got_auth != "http://user:secret@127.0.0.1:8188":
        errors.append(
            f"scripts/comfy_url.py: normalize_comfy_url dropped URL credentials and returned {got_auth!r}. "
            "Fix: keep the username and password from the original ComfyUI URL."
        )

    scripts = comfy_cli_scripts()
    if not scripts:
        errors.append(
            "scripts/: no ComfyUI CLI with COMFY_URL_DEFAULT and --url found. "
            "Fix: restore the Comfy runner scripts."
        )
    for path in scripts:
        if not uses_normalizer(path):
            rel = path.relative_to(REPO).as_posix()
            errors.append(
                f"{rel}: `--url` is not passed through normalize_comfy_url(args.url). "
                "Fix: `from comfy_url import normalize_comfy_url` and set "
                "`base_url = normalize_comfy_url(args.url)`."
            )

    if errors:
        print(f"ERROR: {len(errors)} ComfyUI URL handling problem(s).", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"comfy URL check OK ({len(scripts)} CLIs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
