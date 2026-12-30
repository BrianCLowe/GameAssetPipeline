#!/usr/bin/env python3
"""Fail when run_fal_3d.py could charge without being asked to.

Runs the real CLI against a fake fal_client, so it needs no key, no network and no money.
Fix: restore the guard named in the failing assertion in scripts/run_fal_3d.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))


class Completed:
    pass


class InProgress:
    pass


class FakeFal:
    """Counts paid submissions; `finished` says whether queued jobs have completed."""

    def __init__(self) -> None:
        self.submitted: list[str] = []
        self.resumed: list[str] = []
        self.finished = True

    def module(self) -> types.ModuleType:
        fake = self

        class Handle:
            def __init__(self, request_id: str) -> None:
                self.request_id = request_id

            def iter_events(self, with_logs: bool = False, interval: float = 0.0):
                while not fake.finished:
                    yield InProgress()
                yield Completed()

            def get(self) -> dict:
                return {"model_mesh": {"url": "https://example.invalid/m.glb"}}

        class SyncClient:
            def upload_file(self, path: str) -> str:
                return "https://example.invalid/ref.jpg"

            def submit(self, endpoint: str, arguments: dict) -> Handle:
                fake.submitted.append(endpoint)
                return Handle(f"req-{len(fake.submitted)}")

            def get_handle(self, endpoint: str, request_id: str) -> Handle:
                fake.resumed.append(request_id)
                return Handle(request_id)

        mod = types.ModuleType("fal_client")
        mod.SyncClient = SyncClient
        mod.Completed = Completed
        return mod


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    fal = FakeFal()
    sys.modules["fal_client"] = fal.module()
    import run_fal_3d

    def fake_download(url: str, dest: Path) -> int:
        dest.write_bytes(b"glTF")
        return 4

    run_fal_3d.download_file = fake_download
    run_fal_3d.ENV_CANDIDATES = []
    os.environ["FAL_KEY"] = "fake"
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "a.jpg"
        img.write_bytes(b"x")

        def cli(*argv: str) -> tuple[int, str]:
            buf = io.StringIO()
            sys.argv = ["run_fal_3d.py", "--out-root", tmp, *argv]
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = run_fal_3d.main()
            return code, buf.getvalue()

        def expect(what: str, ok: bool, out: str) -> None:
            if not ok:
                failures.append(f"{what}\n{out}")

        one, many = ["--image", str(img)], ["--images", str(img), str(img), str(img)]

        code, out = cli("--slug", "cmp", *one, "--models", "tripo,hunyuan,rodin,meshy")
        expect("over-limit run must stop before submitting", code == 2 and not fal.submitted, out)
        code, out = cli("--slug", "dry", *many, "--dry-run")
        expect("--images must default to tripo_mv only", code == 0 and "~$0.60" in out and not fal.submitted, out)

        fal.finished = False
        code, out = cli("--slug", "prop", *one, "--timeout", "0.05")
        expect("one image must submit exactly one model", code == 1 and len(fal.submitted) == 1, out)
        code, out = cli("--slug", "prop", *one)
        expect("an unfinished paid job must block a second charge", code == 2 and len(fal.submitted) == 1, out)

        fal.finished = True
        code, out = cli("--slug", "prop", "--resume")
        glb = Path(tmp) / "prop" / "tripo" / "prop_tripo.glb"
        expect("--resume must collect the saved job without submitting",
               code == 0 and fal.resumed == ["req-1"] and len(fal.submitted) == 1 and glb.is_file(), out)
        saved = json.loads((Path(tmp) / "prop" / "tripo" / "request.json").read_text(encoding="utf-8"))
        expect("--resume must keep the saved request", saved["request_id"] == "req-1", str(saved))
        code, out = cli("--slug", "never", "--resume")
        expect("--resume with nothing saved must not submit", code == 2 and len(fal.submitted) == 1, out)
        code, out = cli("--slug", "prop", *one, "--pay-again")
        expect("--pay-again must submit once more", code == 0 and len(fal.submitted) == 2, out)

    if failures:
        print("ERROR: run_fal_3d.py spending guards failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("fal spending guard check OK (8 scenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
