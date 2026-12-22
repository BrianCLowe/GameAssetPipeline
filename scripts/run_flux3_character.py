"""
GameAssetPipeline — Local RTX 4090 FLUX.3 Image Klein Character Generator & Living->Undead Editor

Runs against a local ComfyUI server (default http://127.0.0.1:8188) using:
  - diffusion_models/flux3-image-klein-bf16.safetensors
  - text_encoders/qwen3vl_4b_int8_convrot.safetensors (or bf16)
  - vae/flux2-vae.safetensors

Supports:
  1. T2I: Authentic Living character 5-pose symmetrical A-pose turnaround (eyes open, historical dyed attire)
  2. I2I (ReferenceMultiLatent): Pixel-aligned Living -> Freshly-Slain (wounded) / Plague-Slain / Old-Graveyard edits
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from comfy_url import normalize_comfy_url

COMFY_URL_DEFAULT = "http://127.0.0.1:8188"
COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", r"C:\ComfyUI\ComfyUI"))


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write bytes to `dest` via a PID-unique `.part` file + `os.replace`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        part_path.write_bytes(data)
        os.replace(part_path, dest)
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def upload_image_to_comfy(
    base_url: str,
    src_path: Path,
    upload_name: str,
    client: httpx.Client | None = None,
    timeout_s: float = 60.0,
) -> str:
    """Upload a local image to ComfyUI via multipart POST `/upload/image` (works for local and remote URLs)."""
    base_url = base_url.rstrip("/")
    raw_bytes = src_path.read_bytes()
    mime = mimetypes.guess_type(upload_name)[0] or "image/png"
    own_client = client is None
    http = client if client is not None else httpx.Client()
    last_exc: Exception | None = None
    try:
        for attempt in range(3):
            try:
                r = http.post(
                    f"{base_url}/upload/image",
                    files={"image": (upload_name, raw_bytes, mime)},
                    data={"type": "input", "overwrite": "true"},
                    timeout=timeout_s,
                )
                r.raise_for_status()
                info = r.json()
                name = info.get("name") or upload_name
                subfolder = info.get("subfolder") or ""
                return f"{subfolder}/{name}" if subfolder else name
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else 0
                if status_code < 500:
                    raise RuntimeError(
                        f"ComfyUI /upload/image HTTP {status_code}: {exc.response.text if exc.response is not None else exc}"
                    ) from exc
                last_exc = exc
            except (httpx.RequestError, ValueError) as exc:
                last_exc = exc
            if attempt < 2:
                time.sleep(0.5)
        raise RuntimeError(f"ComfyUI /upload/image failed after 3 attempts: {last_exc}") from last_exc
    finally:
        if own_client:
            http.close()


def wait_for_comfy(
    base_url: str,
    timeout_s: float = 90.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    base_url = base_url.rstrip("/")
    own_client = client is None
    http = client if client is not None else httpx.Client()
    t0 = time.time()
    try:
        while True:
            try:
                r = http.get(f"{base_url}/system_stats", timeout=5.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"ComfyUI at {base_url} did not respond within {timeout_s}s")
            time.sleep(1.5)
    finally:
        if own_client:
            http.close()


def pick_installed_model(
    subdir: str,
    candidates: list[str],
    comfy_root: Path | None = None,
    base_url: str | None = None,
    client: httpx.Client | None = None,
) -> str:
    root = comfy_root if comfy_root is not None else COMFY_ROOT
    d = root / "models" / subdir
    for c in candidates:
        if (d / c).exists():
            return c
    node_field = {
        "diffusion_models": ("UNETLoader", "unet_name"),
        "text_encoders": ("CLIPLoader", "clip_name"),
        "vae": ("VAELoader", "vae_name"),
    }.get(subdir)
    if base_url and node_field:
        try:
            schema = get_node_schema(base_url, node_field[0], client=client)
            spec = schema.get("input", {}).get("required", {}).get(node_field[1])
            if isinstance(spec, list) and spec and isinstance(spec[0], list):
                available = set(spec[0])
                for c in candidates:
                    if c in available:
                        return c
        except Exception:
            pass
    raise FileNotFoundError(f"None of {candidates} found in {d}")


def get_node_schema(
    base_url: str,
    node_type: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    base_url = base_url.rstrip("/")
    own_client = client is None
    http = client if client is not None else httpx.Client()
    try:
        r = http.get(f"{base_url}/object_info/{node_type}", timeout=10.0)
        r.raise_for_status()
        return r.json().get(node_type, {})
    finally:
        if own_client:
            http.close()


def build_flux3_prompt_graph(
    *,
    base_url: str,
    prompt_text: str,
    negative_text: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    alpha: float,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    ref_image_names: list[str] | None,
    filename_prefix: str,
) -> dict[str, Any]:
    if width < 16 or width % 16 != 0:
        raise ValueError(f"width must be >= 16 and divisible by 16, got {width}")
    if height < 16 or height % 16 != 0:
        raise ValueError(f"height must be >= 16 and divisible by 16, got {height}")
    if not math.isfinite(alpha) or alpha <= 1.0:
        raise ValueError(f"alpha must be finite and > 1.0, got {alpha}")
    shift = math.log(alpha)
    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "flux3", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "4": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["1", 0],
                "max_shift": shift,
                "base_shift": shift,
                "width": width,
                "height": height,
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": prompt_text},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": negative_text},
        },
        "7": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
    }

    pos_ref: list[Any] = ["5", 0]
    neg_ref: list[Any] = ["6", 0]

    if ref_image_names:
        rml_in: dict[str, Any] = {
            "positive": ["5", 0],
            "negative": ["6", 0],
            "vae": ["3", 0],
            "resolution": "keep resolution",
        }
        for idx, rname in enumerate(ref_image_names):
            lid = str(20 + idx)
            graph[lid] = {
                "class_type": "LoadImage",
                "inputs": {"image": rname},
            }
            rml_in[f"images.image{idx}"] = [lid, 0]
        graph["9"] = {
            "class_type": "ReferenceMultiLatent",
            "inputs": rml_in,
        }
        pos_ref = ["9", 0]
        neg_ref = ["9", 1]

    graph["10"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["4", 0],
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["7", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    graph["11"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["10", 0], "vae": ["3", 0]},
    }
    graph["12"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["11", 0], "filename_prefix": filename_prefix},
    }
    return graph


def queue_and_wait(
    base_url: str,
    graph: dict[str, Any],
    out_path: Path,
    timeout_s: float = 300.0,
    client: httpx.Client | None = None,
    save_node_id: str = "12",
) -> Path:
    base_url = base_url.rstrip("/")
    own_client = client is None
    http = client if client is not None else httpx.Client()
    try:
        r = http.post(f"{base_url}/prompt", json={"prompt": graph}, timeout=30.0)
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI /prompt error {r.status_code}: {r.text}")
        pid = r.json()["prompt_id"]
        print(f"  Queued prompt_id={pid} ...", flush=True)

        t0 = time.time()
        transient_errors = 0
        while True:
            try:
                hr = http.get(f"{base_url}/history/{pid}", timeout=15.0)
                hr.raise_for_status()
                hist = hr.json()
                transient_errors = 0
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else 0
                if status_code < 500:
                    raise RuntimeError(f"ComfyUI /history/{pid} HTTP {status_code}: {exc}") from exc
                transient_errors += 1
                if time.time() - t0 > timeout_s or transient_errors >= 10:
                    raise RuntimeError(
                        f"ComfyUI /history/{pid} polling failed after {transient_errors} transient errors: {exc}"
                    ) from exc
                time.sleep(1.5)
                continue
            except (httpx.RequestError, ValueError) as exc:
                transient_errors += 1
                if time.time() - t0 > timeout_s or transient_errors >= 10:
                    raise RuntimeError(
                        f"ComfyUI /history/{pid} polling failed after {transient_errors} transient errors: {exc}"
                    ) from exc
                time.sleep(1.5)
                continue

            if isinstance(hist, dict) and pid in hist:
                entry = hist[pid] or {}
                status = entry.get("status") or {}
                status_str = status.get("status_str")
                if status_str == "error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(status, indent=2)}")
                outputs = entry.get("outputs") or {}
                ordered_outputs: list[dict[str, Any]] = []
                if isinstance(outputs.get(save_node_id), dict):
                    ordered_outputs.append(outputs[save_node_id])
                for nid, node_out in outputs.items():
                    if nid != save_node_id and isinstance(node_out, dict):
                        ordered_outputs.append(node_out)
                for node_out in ordered_outputs:
                    imgs = node_out.get("images") or []
                    if imgs:
                        img_info = imgs[0]
                        fn = img_info["filename"]
                        sub = img_info.get("subfolder", "")
                        itype = img_info.get("type", "output")
                        img_bytes: bytes | None = None
                        last_dl_exc: Exception | None = None
                        for attempt in range(3):
                            try:
                                vr = http.get(
                                    f"{base_url}/view",
                                    params={"filename": fn, "subfolder": sub, "type": itype},
                                    timeout=30.0,
                                )
                                vr.raise_for_status()
                                img_bytes = vr.content
                                break
                            except httpx.HTTPStatusError as exc:
                                status_code = exc.response.status_code if exc.response is not None else 0
                                if status_code < 500:
                                    raise
                                last_dl_exc = exc
                            except httpx.RequestError as exc:
                                last_dl_exc = exc
                            if attempt < 2:
                                time.sleep(1.0)
                        if img_bytes is None:
                            raise RuntimeError(
                                f"ComfyUI /view download failed after 3 attempts: {last_dl_exc}"
                            ) from last_dl_exc
                        _atomic_write_bytes(out_path, img_bytes)
                        print(f"  Saved {out_path} ({len(img_bytes)/1024:.0f} KB) in {time.time()-t0:.1f}s", flush=True)
                        return out_path
                raise RuntimeError(
                    f"ComfyUI prompt_id={pid} finished (status={status_str!r}, completed={status.get('completed')}) "
                    f"with no output images (outputs={list(outputs.keys())})"
                )
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"Timed out waiting for prompt_id={pid}")
            time.sleep(1.0)
    finally:
        if own_client:
            http.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="FLUX.3 Image Klein T2I & Reference Edit runner for ComfyUI")
    ap.add_argument("--url", default=COMFY_URL_DEFAULT)
    ap.add_argument("--comfy-root", default=str(COMFY_ROOT), help="Local ComfyUI root directory (default: COMFYUI_ROOT env or C:\\ComfyUI\\ComfyUI)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="", help="Negative prompt (used when cfg > 1.0, e.g. --variant base)")
    ap.add_argument("--variant", choices=["distilled", "base"], default="distilled", help="Klein checkpoint variant")
    ap.add_argument("--ref", action="append", default=None, help="Reference image path(s) for I2I/MI2I edit (repeat --ref for multiple)")
    ap.add_argument("--out", required=True, help="Output PNG path")
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--height", type=int, default=864)
    ap.add_argument("--steps", type=int, default=None, help="Defaults to 16 for distilled, 50 for base")
    ap.add_argument("--cfg", type=float, default=None, help="Defaults to 1.0 for distilled, 4.0 for base")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--prefix", default="flux3_blight")
    args = ap.parse_args()

    if args.width < 16 or args.width % 16 != 0:
        print(f"ERROR: --width must be >= 16 and divisible by 16, got {args.width}", file=sys.stderr)
        sys.exit(2)
    if args.height < 16 or args.height % 16 != 0:
        print(f"ERROR: --height must be >= 16 and divisible by 16, got {args.height}", file=sys.stderr)
        sys.exit(2)
    if not math.isfinite(args.alpha) or args.alpha <= 1.0:
        print(f"ERROR: --alpha must be finite and > 1.0, got {args.alpha}", file=sys.stderr)
        sys.exit(2)

    base_url = normalize_comfy_url(args.url)
    comfy_root = Path(args.comfy_root)

    with httpx.Client() as client:
        wait_for_comfy(base_url, client=client)
        if args.variant == "base":
            unet_candidates = ["flux3-image-klein-base-bf16.safetensors", "flux3-image-klein-base-int8-convrot.safetensors"]
            steps = args.steps if args.steps is not None else 50
            cfg = args.cfg if args.cfg is not None else 4.0
        else:
            unet_candidates = ["flux3-image-klein-bf16.safetensors", "flux3-image-klein-int8-convrot.safetensors"]
            steps = args.steps if args.steps is not None else 16
            cfg = args.cfg if args.cfg is not None else 1.0

        unet = pick_installed_model("diffusion_models", unet_candidates, comfy_root=comfy_root, base_url=base_url, client=client)
        clip = pick_installed_model(
            "text_encoders",
            ["qwen3vl_4b_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors"],
            comfy_root=comfy_root,
            base_url=base_url,
            client=client,
        )
        vae = pick_installed_model("vae", ["flux2-vae.safetensors"], comfy_root=comfy_root, base_url=base_url, client=client)

        ref_names: list[str] = []
        if args.ref:
            for idx, rp in enumerate(args.ref):
                src = Path(rp).resolve()
                if not src.is_file():
                    raise FileNotFoundError(f"Reference image not found: {src}")
                unique_name = f"flux3_{os.getpid()}_{idx}_{int(time.time() * 1000)}_{src.name}"
                uploaded_name = upload_image_to_comfy(base_url, src, unique_name, client=client)
                ref_names.append(uploaded_name)

        seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
        print(f"Running FLUX.3 Klein [{args.variant}] ({unet} + {clip}) {args.width}x{args.height} steps={steps} cfg={cfg} seed={seed} refs={ref_names}")
        graph = build_flux3_prompt_graph(
            base_url=base_url,
            prompt_text=args.prompt,
            negative_text=args.negative,
            width=args.width,
            height=args.height,
            seed=seed,
            steps=steps,
            cfg=cfg,
            alpha=args.alpha,
            unet_name=unet,
            clip_name=clip,
            vae_name=vae,
            ref_image_names=ref_names or None,
            filename_prefix=args.prefix,
        )
        queue_and_wait(base_url, graph, Path(args.out), client=client)


if __name__ == "__main__":
    main()
