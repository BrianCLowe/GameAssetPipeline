#!/usr/bin/env python3
"""Fail when a ComfyUI CLI accepts --url without normalize_comfy_url.

Fix: pass `args.url` through `scripts/comfy_url.py:normalize_comfy_url` so a
bare host such as `127.0.0.1` becomes `http://127.0.0.1:8188`.
"""

from __future__ import annotations

import argparse
import ast
import base64
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

from comfy_url import normalize_comfy_url, urllib_comfy_request  # noqa: E402


def comfy_cli_scripts() -> list[Path]:
    found: list[Path] = []
    for path in sorted(SCRIPTS.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "COMFY_URL_DEFAULT" in text and "--url" in text:
            found.append(path)
    return found


def tatami_uses_urllib_helper() -> bool:
    path = SCRIPTS / "run_tatami_pbr.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = False
    called = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "comfy_url":
            if any(alias.name == "urllib_comfy_request" for alias in node.names):
                imported = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "urllib_comfy_request":
            called += 1
    return imported and called >= 3


def tatami_can_open_credentialed_url() -> str | None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            expected = "Basic " + base64.b64encode(b"user:secret").decode("ascii")
            if self.headers.get("Authorization") != expected:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="comfy"')
                self.end_headers()
                self.wfile.write(b"no")
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args: object) -> None:
            return

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        from run_tatami_pbr import _http_get_bytes

        port = httpd.server_address[1]
        url = normalize_comfy_url(f"http://user:secret@127.0.0.1:{port}") + "/system_stats"
        status, body = _http_get_bytes(url, timeout=3.0)
        if status != 200 or body != b"ok":
            return (
                f"scripts/run_tatami_pbr.py: credentialed GET {url!r} returned {status} {body!r}. "
                "Fix: pass the URL through urllib_comfy_request before urllib.request.urlopen."
            )
    except Exception as exc:
        return (
            f"scripts/run_tatami_pbr.py: credentialed ComfyUI URL failed: {exc}. "
            "Fix: pass the URL through urllib_comfy_request before urllib.request.urlopen."
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
    return None


def uses_normalizer(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = False
    called_on_args_url = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "comfy_url":
            if any(alias.name == "normalize_comfy_url" for alias in node.names):
                imported = True
        elif isinstance(node, ast.Import) and any(alias.name == "comfy_url" for alias in node.names):
            imported = True
        is_norm_call = isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "normalize_comfy_url")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "normalize_comfy_url")
        )
        if is_norm_call:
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
    clean_url, auth_headers = urllib_comfy_request(got_auth + "/system_stats")
    if "@" in clean_url or auth_headers.get("Authorization") != "Basic dXNlcjpzZWNyZXQ=":
        errors.append(
            f"scripts/comfy_url.py: urllib_comfy_request({got_auth + '/system_stats'!r}) "
            f"returned {clean_url!r} {auth_headers!r}. "
            "Fix: strip URL userinfo for urllib and send those credentials as Basic Authorization."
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
    if not tatami_uses_urllib_helper():
        errors.append(
            "scripts/run_tatami_pbr.py: urllib requests do not call urllib_comfy_request. "
            "Fix: import urllib_comfy_request and use it in GET, POST, and upload helpers."
        )
    live_error = tatami_can_open_credentialed_url()
    if live_error:
        errors.append(live_error)

    if errors:
        print(f"ERROR: {len(errors)} ComfyUI URL handling problem(s).", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"comfy URL check OK ({len(scripts)} CLIs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
