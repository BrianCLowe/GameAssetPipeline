#!/usr/bin/env python3
r"""Fail when repo files hard-code a personal home directory.

Fix: replace `C:\Users\<name>` / `/Users/<name>` defaults with an env var
such as `MATERIALCRAFT_ROOT`, and document the placeholder in `.env.example`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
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
SKIP_DIR_NAMES = {"Output", "__pycache__"}

# Windows drive paths are case-insensitive; POSIX /Users/<name> and /home/<name> are case-sensitive
# and require a non-URL left boundary so API routes such as https://host/users/me do not false-positive.
PERSONAL_RE = re.compile(
    r"(?i:(?<![A-Za-z0-9_])[A-Za-z]:[/\\]+Users[/\\]+(?!(?:Public|Default)\b)[A-Za-z0-9._-]+)"
    r"|(?<![A-Za-z0-9_.:-])/(?:Users|home)/(?!ubuntu\b)[A-Za-z0-9._-]+"
)


def _git_ignored(paths: list[Path]) -> set[Path]:
    if not paths or not (REPO / ".git").exists():
        return set()
    rels = [p.relative_to(REPO).as_posix() for p in paths]
    proc = subprocess.run(
        ["git", "-C", str(REPO), "check-ignore", "--stdin"],
        input="\n".join(rels) + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 1):
        return set()
    return {(REPO / line.strip()).resolve() for line in proc.stdout.splitlines() if line.strip()}


def iter_files() -> list[Path]:
    files: list[Path] = []
    for pattern in SCAN_GLOBS:
        files.extend(REPO.glob(pattern))
    candidates = sorted(
        {
            p
            for p in files
            if p.is_file()
            and not any(
                part in SKIP_DIR_NAMES or (part.startswith(".") and part != ".env.example")
                for part in p.relative_to(REPO).parts
            )
        }
    )
    ignored = _git_ignored(candidates)
    return [p for p in candidates if p.resolve() not in ignored]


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
                    r"placeholder such as `C:\path\to\...` in `.env.example`."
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
