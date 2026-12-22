#!/usr/bin/env python3
"""Fail when repo files hard-code a personal home directory.

Fix: replace `C:\\Users\\<name>` / `/Users/<name>` defaults with an env var
such as `MATERIALCRAFT_ROOT`, and document the placeholder in `.env.example`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SCAN_GLOBS = (
    "README.md",
    ".env.example",
    "skills/**/*.md",
    "rules/**/*.md",
    "docs/**/*.md",
    "scripts/**/*.py",
    "scripts/**/*.ps1",
    "scripts/**/*.json",
)

PERSONAL_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]+Users[/\\]+(?!Public\b)[A-Za-z0-9._-]+|/(?:Users|home)/(?!ubuntu\b)[A-Za-z0-9._-]+)",
    re.I,
)


def iter_files() -> list[Path]:
    files: list[Path] = []
    for pattern in SCAN_GLOBS:
        files.extend(REPO.glob(pattern))
    return sorted({p for p in files if p.is_file()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors: list[str] = []
    files = iter_files()
    for path in files:
        rel = path.relative_to(REPO).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = PERSONAL_RE.search(line)
            if match:
                errors.append(
                    f"{rel}:{lineno}: personal path `{match.group(0)}`. "
                    "Fix: read the location from an environment variable and put a "
                    "placeholder such as `C:\\path\\to\\...` in `.env.example`."
                )
    if errors:
        print(f"ERROR: {len(errors)} personal home path(s) are hard-coded.", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"personal path check OK ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
