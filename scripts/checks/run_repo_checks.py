#!/usr/bin/env python3
"""Run the deterministic repo checks that CI enforces.

Fix a failure by following the message printed by the failing step.
"""

from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def compile_scripts() -> None:
    skip_dirs = {"Output", "__pycache__"}
    scripts = sorted(
        p
        for p in (REPO / "scripts").rglob("*.py")
        if not any(part in skip_dirs or part.startswith(".") for part in p.relative_to(REPO).parts)
    )
    if not scripts:
        raise SystemExit("ERROR: no Python scripts found under scripts/. Restore the pipeline scripts.")
    failed = 0
    for path in scripts:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            failed += 1
            print(f"ERROR: {path.relative_to(REPO)} failed to compile:\n{exc}", file=sys.stderr)
    if failed:
        raise SystemExit(
            f"ERROR: {failed}/{len(scripts)} scripts failed py_compile. "
            "Fix the syntax error named above before merging."
        )
    print(f"py_compile {len(scripts)}/{len(scripts)} OK")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=REPO)
    if proc.returncode != 0:
        raise SystemExit(
            f"ERROR: {' '.join(cmd)} exited {proc.returncode}. "
            "Re-run that command locally and fix the failure it prints."
        )


def main() -> int:
    compile_scripts()
    run([sys.executable, str(REPO / "scripts" / "data_optics.py"), "--help"])
    run([sys.executable, str(REPO / "scripts" / "blind_critic.py"), "--selftest"])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_agent_cli_paths.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_agent_thresholds.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_living_specs.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_json_allow_nan.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_comfy_url.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_personal_paths.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_turnaround.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_fal_runner.py")])
    run([sys.executable, str(REPO / "scripts" / "checks" / "check_make_prop.py")])
    print("REPO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
