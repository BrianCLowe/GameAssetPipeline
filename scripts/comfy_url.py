"""Shared ComfyUI URL helpers.

Fix a bare host such as `127.0.0.1` by calling `normalize_comfy_url`, which
adds `http://` and the default `:8188` port.
"""

from __future__ import annotations

from urllib.parse import urlparse

COMFY_URL_DEFAULT = "http://127.0.0.1:8188"


def normalize_comfy_url(base_url: str, default_port: int = 8188) -> str:
    """Normalize ComfyUI base URL to explicit scheme + port (defaulting HTTP omitted ports to :8188)."""
    raw = base_url.strip().rstrip("/")
    if not raw:
        return COMFY_URL_DEFAULT
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    path = parsed.path.rstrip("/")
    userinfo = ""
    if parsed.netloc and "@" in parsed.netloc:
        userinfo = parsed.netloc.rsplit("@", 1)[0] + "@"
    if parsed.port is not None:
        return f"{scheme}://{userinfo}{host_fmt}:{parsed.port}{path}"
    if scheme == "https":
        return f"{scheme}://{userinfo}{host_fmt}{path}"
    return f"{scheme}://{userinfo}{host_fmt}:{default_port}{path}"


def is_local_comfy_url(base_url: str) -> bool:
    parsed = urlparse(normalize_comfy_url(base_url))
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
