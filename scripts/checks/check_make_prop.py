#!/usr/bin/env python3
"""Fail when make_prop.py could pay without --pay, pay twice, or carry on after a failed step.

Records the steps it would start instead of running them, so it needs no key, no Blender and no Unreal.
Fix: restore the behaviour named in the failing line in scripts/make_prop.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import types
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    import make_prop

    failures: list[str] = []
    steps: list[tuple[str, list[str]]] = []
    exit_codes: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "barrel" / "fal" / "barrel" / "tripo"
        glb = folder / "barrel_tripo.glb"

        def fake_run(cmd: list[str]) -> types.SimpleNamespace:
            script, args = Path(cmd[1]).name, cmd[2:]
            steps.append((script, args))
            code = exit_codes.get(script, 0)
            if script == "run_fal_3d.py" and "--dry-run" not in args and code == 0:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "request.json").write_text("{}", encoding="utf-8")
                glb.write_bytes(b"glTF")
            return types.SimpleNamespace(returncode=code)

        make_prop.subprocess = types.SimpleNamespace(run=fake_run)
        project = Path(tmp) / "Game.uproject"
        project.write_text("{}", encoding="utf-8")

        def expect(what: str, argv: list[str], code: int, scripts: list[str], fal_flag: str = "") -> None:
            steps.clear()
            sys.argv = ["make_prop.py", "--name", "barrel", "--height-m", "0.9", "--out-root", tmp, *argv]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = make_prop.main()
            ran = [s for s, _ in steps]
            fal_args = next((a for s, a in steps if s == "run_fal_3d.py"), [])
            if got != code or ran != scripts or (fal_flag and fal_flag not in fal_args):
                failures.append(f"{what}: exit {got}, ran {steps}\n{buf.getvalue()}")

        picture = ["--image", "a.png"]
        fal, checks = "run_fal_3d.py", ["prep_prop.py", "mesh_qa_inspect.py"]
        unreal = ["ue_import_prop.py", "ue_gpu_asset_qa.py"]
        expect("without --pay it may only show the cost", picture, 3, [fal], "--dry-run")
        expect("a missing project must stop it before paying", [*picture, "--pay", "--uproject", "none.uproject"], 2, [])
        expect("a bad height must stop it before paying", [*picture, "--pay", "--height-m", "0"], 2, [])
        expect("a bad triangle budget must stop it before paying", [*picture, "--pay", "--target-tris", "5"], 2, [])
        exit_codes[fal] = 1
        expect("a failed generation must stop it", [*picture, "--pay"], 1, [fal])
        exit_codes.clear()
        folder.mkdir(parents=True)
        (folder / "request.json").write_text("{}", encoding="utf-8")
        expect("a paid job must be collected, even with --pay", [*picture, "--pay"], 0, [fal, *checks], "--resume")
        expect("a saved model must be reused, even with --pay", [*picture, "--pay"], 0, checks)
        exit_codes["mesh_qa_inspect.py"] = 1
        expect("a Gate 1 failure must stop it before Unreal", [*picture, "--uproject", str(project)], 1, checks)
        exit_codes.clear()
        expect("with a project it must go through to Gate 2", [*picture, "--uproject", str(project)], 0, [*checks, *unreal])
        (Path(tmp) / "Content" / "Props" / "barrel").mkdir(parents=True)
        expect("an existing asset must stop it before any work", [*picture, "--uproject", str(project)], 2, [])
        expect("--replace must allow an existing asset", [*picture, "--uproject", str(project), "--replace"], 0, [*checks, *unreal])
        expect("--model must reach the generator", [*picture, "--model", "meshy"], 3, [fal], "meshy")
        expect("--glb must skip generation", ["--glb", str(glb)], 0, checks)

    if failures:
        print("ERROR: make_prop.py check failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("make_prop check OK (13 scenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
