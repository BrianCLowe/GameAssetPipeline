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
import time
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
        self.submit_error: Exception | None = None
        self.attempts_allowed: list[int] = []
        self.poll_attempts: list[int] = []
        self.slow_submit = False

    def module(self) -> types.ModuleType:
        fake = self

        class Handle:
            def __init__(self, request_id: str) -> None:
                self.request_id = request_id

            def iter_events(self, with_logs: bool = False, interval: float = 0.0):
                for _ in range(20 if fake.slow_submit else 1):
                    fake.poll_attempts.append(mod.client.MAX_ATTEMPTS)
                    time.sleep(0.005 if fake.slow_submit else 0)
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
                fake.attempts_allowed.append(mod.client.MAX_ATTEMPTS)
                number = len(fake.submitted)
                if fake.slow_submit:
                    time.sleep(0.05)
                if fake.submit_error:
                    raise fake.submit_error
                return Handle(f"req-{number}")

            def get_handle(self, endpoint: str, request_id: str) -> Handle:
                fake.resumed.append(request_id)
                return Handle(request_id)

        mod = types.ModuleType("fal_client")
        mod.SyncClient = SyncClient
        mod.Completed = Completed
        mod.client = types.SimpleNamespace(MAX_ATTEMPTS=10)
        return mod


def real_client_attempts() -> int | None:
    """How often the installed fal_client sends one paid order when every reply is lost. Offline; None if not installed."""
    try:
        import fal_client
        import httpx
    except ImportError:
        return None
    import run_fal_3d

    sent = []

    def lost_reply(*_args, **_kwargs):
        sent.append(1)
        raise httpx.ReadTimeout("reply lost")

    original = fal_client.client._request
    fal_client.client._request = lost_reply
    try:
        run_fal_3d._submit_once(fal_client.SyncClient(key="fake:fake"), "tripo3d/h3.1/image-to-3d", {})
    except httpx.ReadTimeout:
        pass
    finally:
        fal_client.client._request = original
    return len(sent)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    real_attempts = real_client_attempts()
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
    if real_attempts not in (None, 1):
        failures.append(f"the installed fal_client sent one paid order {real_attempts} times after a lost reply")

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

        code, out = cli("--slug", "cmp", *one, "--models", "tripo,hunyuan36,meshy")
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

        note = Path(tmp) / "lost" / "tripo" / "submitting.json"
        fal.submit_error = TimeoutError("reply lost")
        code, out = cli("--slug", "lost", *one)
        expect("a lost reply must leave a note", code == 1 and len(fal.submitted) == 3 and note.is_file(), out)
        fal.submit_error = None
        for extra in ([], ["--pay-again"], ["--dry-run"]):
            code, out = cli("--slug", "lost", *one, *extra)
            expect(f"an order with an unknown fate must block the next one {extra}", code == 2 and len(fal.submitted) == 3 and "dashboard" in out, out)
        code, out = cli("--slug", "lost", "--resume")
        expect("--resume must explain an order with an unknown fate", code == 2 and "dashboard" in out and len(fal.submitted) == 3, out)
        note.unlink()
        refused = RuntimeError("no credit")
        refused.response = types.SimpleNamespace(status_code=403)
        fal.submit_error = refused
        code, out = cli("--slug", "lost", *one)
        expect("an order fal refused must not leave a note", code == 1 and not note.exists(), out)
        fal.submit_error = None
        code, out = cli("--slug", "lost", *one)
        expect("after a refusal the next order must go through", code == 0 and len(fal.submitted) == 5 and not note.exists(), out)
        fal.slow_submit = True
        code, out = cli("--slug", "three", *one, "--models", "tripo,hunyuan36,meshy", "--max-usd", "20")
        expect("three models must all be ordered", len(fal.submitted) == 8, out)
        expect("polling must keep its retries while other orders go out", set(fal.poll_attempts) == {10}, str(sorted(set(fal.poll_attempts))))
        expect("every paid order must be limited to one attempt", set(fal.attempts_allowed) == {1}, str(fal.attempts_allowed))

    if failures:
        print("ERROR: run_fal_3d.py spending guards failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print(f"fal spending guard check OK (18 scenarios; real fal_client {'not installed' if real_attempts is None else 'sends an order once'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
