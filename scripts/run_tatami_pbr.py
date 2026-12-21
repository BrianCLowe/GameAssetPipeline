#!/usr/bin/env python3
"""
GameAssetPipeline — Local RTX 4090 Comfy Tatami PBR Material Generator + Data Optics + MaterialCraft Handoff

Turns a single texture swatch (`--image`, Image-to-Material) OR a text prompt (`--prompt`, Text-to-Material
via local FLUX.3 Klein + native SeamlessTiling/SeamlessTilingVAE) into 5 seamless PBR maps using
Comfy Org's open-weight Comfy Tatami (5-LoRA 1-step Qwen-Image-Edit-2509 + Marigold V2 stack):
  - <slug>_baseColor.png         (8-bit sRGB RGB, delighted albedo)
  - <slug>_normal.png            (8-bit RGB, unit tangent-space normals)
  - <slug>_height.png            (16-bit grayscale PNG)
  - <slug>_roughness.png         (8-bit grayscale PNG)
  - <slug>_ambientOcclusion.png  (8-bit grayscale PNG)

Automatically:
  1. Frees ComfyUI VRAM (`POST /free`) between Stage A (FLUX.3 T2I) and Stage B (Tatami 21 GB PBR)
     so the full pipeline runs reliably on a single RTX 4090 (24 GB).
  2. Empirically detects Normal map Y-handedness (`DirectX -Y` vs `OpenGL +Y`) by correlating
     Normal.xy with finite-difference Height gradients, with optional `--normal-convention directx|opengl`.
  3. Runs `scripts/artcraft_qa_inspect.py --mode material` (3x3 tile-wrap seam ratio, PBR energy bounds,
     dead-channel & macro-blotch check + `qa_material_optics_strip.png`).
  4. Writes `materialcraft_handoff.json` with ready-to-run MaterialCraft MCP `bitmap_import` + `pbr`
     graph paths (relative to `C:/Users/Brian/Projects`) and optional UE5 ORM packing (`ue5_orm/`).

Examples:
  # Text -> Seamless 1024px/2048px tile (FLUX.3 Klein) -> 5 Tatami PBR maps -> Data Optics:
  python scripts/run_tatami_pbr.py --slug medieval_wool --size 1024 --auto-start-comfy \
      --prompt "Seamless tileable texture, flat top-down orthographic view of coarse medieval crimson herringbone woven wool fabric, fine interlaced yarn threads, subtle natural dye variation, even softbox lighting, no perspective, no vignette"

  # Existing texture / concept crop -> 5 Tatami PBR maps -> Data Optics:
  python scripts/run_tatami_pbr.py --slug castle_stone --image my_stone_swatch.png --auto-start-comfy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = Path(os.environ.get("COMFYUI_ROOT", r"C:\ComfyUI\ComfyUI"))
COMFY_PYTHON = Path(os.environ.get("COMFYUI_PYTHON", r"C:\ComfyUI\python_embeded\python.exe"))
COMFY_INPUT = COMFY_ROOT / "input"
COMFY_URL_DEFAULT = "http://127.0.0.1:8188"
MATERIALCRAFT_ROOT = Path(os.environ.get("MATERIALCRAFT_ROOT", r"C:\Users\Brian\Projects"))

TATAMI_REQUIRED_FILES = [
    ("diffusion_models", "qwen_image_edit_2509_int8_convrot.safetensors"),
    ("embeddings", "marigold_v2_albedo_conditioning.safetensors"),
    ("embeddings", "marigold_v2_depth_conditioning.safetensors"),
    ("embeddings", "marigold_v2_normals_conditioning.safetensors"),
    ("vae", "marigold_v2_albedo_vae.safetensors"),
    ("vae", "marigold_v2_depth_log_stage2_vae.safetensors"),
    ("vae", "marigold_v2_normals_vae.safetensors"),
    ("loras", "comfy_tatami_basecolor.safetensors"),
    ("loras", "comfy_tatami_roughness.safetensors"),
    ("loras", "comfy_tatami_ao.safetensors"),
    ("loras", "comfy_tatami_height.safetensors"),
    ("loras", "comfy_tatami_normal.safetensors"),
]


def _http_get_bytes(url: str, timeout: float = 30.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def _http_get_json(url: str, timeout: float = 15.0) -> tuple[int, Any]:
    status, data = _http_get_bytes(url, timeout=timeout)
    return status, json.loads(data.decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, bytes]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def is_comfy_alive(base_url: str) -> bool:
    base_url = base_url.rstrip("/")
    try:
        st, _ = _http_get_bytes(f"{base_url}/system_stats", timeout=3.0)
        return st == 200
    except Exception:
        return False


def wait_for_comfy(
    base_url: str,
    timeout_s: float = 120.0,
    proc: subprocess.Popen[Any] | None = None,
) -> dict[str, Any]:
    base_url = base_url.rstrip("/")
    t0 = time.time()
    while True:
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"Headless ComfyUI exited prematurely during startup (returncode={rc})")
        try:
            st, data = _http_get_json(f"{base_url}/system_stats", timeout=5.0)
            if st == 200:
                return data
        except Exception:
            pass
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"ComfyUI at {base_url} did not respond within {timeout_s:.0f}s")
        time.sleep(1.5)


def start_headless_comfy(base_url: str, log_path: Path) -> subprocess.Popen[Any]:
    base_url = base_url.rstrip("/")
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    if not COMFY_PYTHON.is_file() or not (COMFY_ROOT / "main.py").is_file():
        raise FileNotFoundError(f"ComfyUI not found at {COMFY_ROOT} / {COMFY_PYTHON}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w", encoding="utf-8")
    cmd = [
        str(COMFY_PYTHON),
        "-s",
        str(COMFY_ROOT / "main.py"),
        "--disable-auto-launch",
        "--listen",
        host,
        "--port",
        str(port),
    ]
    print(f"[tatami] Starting headless ComfyUI on {base_url} (log: {log_path})", flush=True)
    try:
        proc = subprocess.Popen(cmd, cwd=str(COMFY_ROOT), stdout=lf, stderr=subprocess.STDOUT)
    except BaseException:
        lf.close()
        raise
    proc._log_handle = lf  # type: ignore[attr-defined]
    try:
        wait_for_comfy(base_url, timeout_s=120.0, proc=proc)
    except BaseException:
        stop_headless_comfy(proc)
        raise
    return proc


def stop_headless_comfy(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    lf = getattr(proc, "_log_handle", None)
    if lf is not None:
        try:
            lf.close()
        except Exception:
            pass


def free_comfy_vram(base_url: str) -> None:
    """Unload cached models & clear CUDA cache between Stage A (T2I) and Stage B (Tatami)."""
    base_url = base_url.rstrip("/")
    try:
        st, _ = _http_post_json(f"{base_url}/free", {"unload_models": True, "free_memory": True}, timeout=15.0)
        if st == 200:
            time.sleep(1.0)
    except Exception:
        pass


def check_tatami_models() -> list[str]:
    missing = []
    for sub, fname in TATAMI_REQUIRED_FILES:
        p = COMFY_ROOT / "models" / sub / fname
        if not p.is_file() or p.stat().st_size < 1024:
            missing.append(f"{sub}/{fname}")
    return missing


def pick_installed_model(subdir: str, candidates: list[str]) -> str:
    d = COMFY_ROOT / "models" / subdir
    for c in candidates:
        if (d / c).is_file():
            return c
    raise FileNotFoundError(f"None of {candidates} found in {d}")


def queue_and_collect(
    base_url: str,
    graph: dict[str, Any],
    node_to_dest: dict[str, Path],
    timeout_s: float = 600.0,
) -> dict[str, Path]:
    base_url = base_url.rstrip("/")
    st, body = _http_post_json(f"{base_url}/prompt", {"prompt": graph}, timeout=30.0)
    if st != 200:
        raise RuntimeError(f"ComfyUI /prompt error {st}: {body.decode('utf-8', errors='replace')}")
    pid = json.loads(body.decode("utf-8"))["prompt_id"]
    print(f"  Queued prompt_id={pid} ...", flush=True)

    t0 = time.time()
    transient_errors = 0
    while True:
        try:
            _, hist = _http_get_json(f"{base_url}/history/{pid}", timeout=15.0)
            transient_errors = 0
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            transient_errors += 1
            if time.time() - t0 > timeout_s or transient_errors >= 10:
                raise RuntimeError(
                    f"ComfyUI /history/{pid} polling failed after {transient_errors} transient errors: {exc}"
                ) from exc
            time.sleep(1.5)
            continue

        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error:\n{json.dumps(status, indent=2)}")
            outputs = entry.get("outputs", {})
            saved: dict[str, Path] = {}
            for nid, dest in node_to_dest.items():
                imgs = (outputs.get(nid) or {}).get("images") or []
                if not imgs:
                    raise RuntimeError(f"Node {nid} produced no images in outputs: {list(outputs.keys())}")
                info = imgs[0]
                qs = urlencode({
                    "filename": info["filename"],
                    "subfolder": info.get("subfolder", ""),
                    "type": info.get("type", "output"),
                })
                img_bytes: bytes | None = None
                for attempt in range(3):
                    try:
                        _, img_bytes = _http_get_bytes(f"{base_url}/view?{qs}", timeout=60.0)
                        break
                    except (urllib.error.URLError, TimeoutError, OSError):
                        if attempt == 2:
                            raise
                        time.sleep(1.0)
                assert img_bytes is not None
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(img_bytes)
                saved[nid] = dest
                print(f"  Saved {dest.name} ({len(img_bytes)/1024:.0f} KB)", flush=True)
            print(f"  Completed prompt_id={pid} in {time.time() - t0:.1f}s", flush=True)
            return saved
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timed out waiting for prompt_id={pid} after {timeout_s:.0f}s")
        time.sleep(1.0)


def build_flux3_seamless_tile_graph(
    *,
    prompt_text: str,
    negative_text: str,
    size: int,
    seed: int,
    steps: int,
    cfg: float,
    alpha: float,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    tile_x: bool,
    tile_y: bool,
    offset_check: bool,
    filename_prefix: str,
) -> dict[str, Any]:
    shift = math.log(max(alpha, 1.0001))
    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "SeamlessTiling", "inputs": {"model": ["1", 0], "tile_x": tile_x, "tile_y": tile_y}},
        "3": {
            "class_type": "ModelSamplingFlux",
            "inputs": {"model": ["2", 0], "max_shift": shift, "base_shift": shift, "width": size, "height": size},
        },
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "flux3", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "6": {"class_type": "SeamlessTilingVAE", "inputs": {"vae": ["5", 0], "tile_x": tile_x, "tile_y": tile_y}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": prompt_text}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": negative_text}},
        "9": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}},
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "positive": ["7", 0],
                "negative": ["8", 0],
                "latent_image": ["9", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["6", 0]}},
    }
    img_src = ["11", 0]
    if offset_check and (tile_x or tile_y):
        graph["12"] = {
            "class_type": "ImageOffset",
            "inputs": {
                "image": ["11", 0],
                "unit": "percent",
                "unit.offset_x": 50.0 if tile_x else 0.0,
                "unit.offset_y": 50.0 if tile_y else 0.0,
                "repeat_x": 1,
                "repeat_y": 1,
            },
        }
        img_src = ["12", 0]
    graph["13"] = {"class_type": "SaveImage", "inputs": {"images": img_src, "filename_prefix": filename_prefix}}
    return graph


def build_tatami_i2mat_graph(
    *,
    input_image_name: str,
    tile_x: bool,
    tile_y: bool,
    prefix: str,
) -> dict[str, Any]:
    """Exact Comfy-Org Comfy Tatami 5-LoRA 1-step PBR workflow (image_tatami_i2mat.json)."""
    return {
        # Input image
        "1": {"class_type": "LoadImage", "inputs": {"image": input_image_name}},
        # Shared Qwen-Image-Edit-2509 backbone + SeamlessTiling + AuraFlow img_to_img_velocity
        "2": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "qwen_image_edit_2509_int8_convrot.safetensors", "weight_dtype": "default"},
        },
        "3": {"class_type": "SeamlessTiling", "inputs": {"model": ["2", 0], "tile_x": tile_x, "tile_y": tile_y}},
        "4": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["3", 0], "shift": 1.73, "sampling": "img_to_img_velocity"},
        },
        # Shared deterministic 1-step sampler inputs
        "5": {"class_type": "DisableNoise", "inputs": {}},
        "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "7": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.5, 0"}},
        # ---- Group A: BaseColor + Roughness (albedo VAE + albedo conditioning) ----
        "10": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": "marigold_v2_albedo_conditioning.safetensors"}},
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": "marigold_v2_albedo_vae.safetensors"}},
        "12": {"class_type": "SeamlessTilingVAE", "inputs": {"vae": ["11", 0], "tile_x": tile_x, "tile_y": tile_y}},
        "13": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["12", 0]}},
        "14": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["4", 0], "lora_name": "comfy_tatami_basecolor.safetensors", "strength_model": 1.0},
        },
        "15": {"class_type": "BasicGuider", "inputs": {"model": ["14", 0], "conditioning": ["10", 0]}},
        "16": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["5", 0], "guider": ["15", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": ["13", 0]},
        },
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["12", 0]}},
        "18": {"class_type": "MarigoldV2PostProcess", "inputs": {"image": ["17", 0], "prediction": "albedo"}},
        "19": {
            "class_type": "SaveImageAdvanced",
            "inputs": {
                "images": ["18", 0],
                "filename_prefix": f"{prefix}_baseColor",
                "format": "png",
                "format.bit_depth": "8-bit",
                "format.input_color_space": "sRGB",
                "format.channels": "auto",
            },
        },
        "20": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["4", 0], "lora_name": "comfy_tatami_roughness.safetensors", "strength_model": 1.0},
        },
        "21": {"class_type": "BasicGuider", "inputs": {"model": ["20", 0], "conditioning": ["10", 0]}},
        "22": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["5", 0], "guider": ["21", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": ["13", 0]},
        },
        "23": {"class_type": "VAEDecode", "inputs": {"samples": ["22", 0], "vae": ["12", 0]}},
        "24": {
            "class_type": "SaveImageAdvanced",
            "inputs": {
                "images": ["23", 0],
                "filename_prefix": f"{prefix}_roughness",
                "format": "png",
                "format.bit_depth": "8-bit",
                "format.input_color_space": "sRGB",
                "format.channels": "grayscale (1 channel)",
            },
        },
        # ---- Group B: AO + 16-bit Height (depth VAE + depth conditioning) ----
        "30": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": "marigold_v2_depth_conditioning.safetensors"}},
        "31": {"class_type": "VAELoader", "inputs": {"vae_name": "marigold_v2_depth_log_stage2_vae.safetensors"}},
        "32": {"class_type": "SeamlessTilingVAE", "inputs": {"vae": ["31", 0], "tile_x": tile_x, "tile_y": tile_y}},
        "33": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["32", 0]}},
        "34": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["4", 0], "lora_name": "comfy_tatami_ao.safetensors", "strength_model": 1.0},
        },
        "35": {"class_type": "BasicGuider", "inputs": {"model": ["34", 0], "conditioning": ["30", 0]}},
        "36": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["5", 0], "guider": ["35", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": ["33", 0]},
        },
        "37": {"class_type": "VAEDecode", "inputs": {"samples": ["36", 0], "vae": ["32", 0]}},
        "38": {
            "class_type": "SaveImageAdvanced",
            "inputs": {
                "images": ["37", 0],
                "filename_prefix": f"{prefix}_ambientOcclusion",
                "format": "png",
                "format.bit_depth": "8-bit",
                "format.input_color_space": "sRGB",
                "format.channels": "grayscale (1 channel)",
            },
        },
        "40": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["4", 0], "lora_name": "comfy_tatami_height.safetensors", "strength_model": 1.0},
        },
        "41": {"class_type": "BasicGuider", "inputs": {"model": ["40", 0], "conditioning": ["30", 0]}},
        "42": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["5", 0], "guider": ["41", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": ["33", 0]},
        },
        "43": {"class_type": "VAEDecode", "inputs": {"samples": ["42", 0], "vae": ["32", 0]}},
        "44": {"class_type": "MarigoldV2PostProcess", "inputs": {"image": ["43", 0], "prediction": "depth"}},
        "45": {
            "class_type": "SaveImageAdvanced",
            "inputs": {
                "images": ["44", 0],
                "filename_prefix": f"{prefix}_height",
                "format": "png",
                "format.bit_depth": "16-bit",
                "format.input_color_space": "sRGB",
                "format.channels": "grayscale (1 channel)",
            },
        },
        # ---- Group C: Normal (normals VAE + normals conditioning) ----
        "50": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": "marigold_v2_normals_conditioning.safetensors"}},
        "51": {"class_type": "VAELoader", "inputs": {"vae_name": "marigold_v2_normals_vae.safetensors"}},
        "52": {"class_type": "SeamlessTilingVAE", "inputs": {"vae": ["51", 0], "tile_x": tile_x, "tile_y": tile_y}},
        "53": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["52", 0]}},
        "54": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["4", 0], "lora_name": "comfy_tatami_normal.safetensors", "strength_model": 1.0},
        },
        "55": {"class_type": "BasicGuider", "inputs": {"model": ["54", 0], "conditioning": ["50", 0]}},
        "56": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["5", 0], "guider": ["55", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": ["53", 0]},
        },
        "57": {"class_type": "VAEDecode", "inputs": {"samples": ["56", 0], "vae": ["52", 0]}},
        "58": {"class_type": "MarigoldV2PostProcess", "inputs": {"image": ["57", 0], "prediction": "normals"}},
        "59": {
            "class_type": "SaveImageAdvanced",
            "inputs": {
                "images": ["58", 0],
                "filename_prefix": f"{prefix}_normal",
                "format": "png",
                "format.bit_depth": "8-bit",
                "format.input_color_space": "sRGB",
                "format.channels": "auto",
            },
        },
    }


def detect_normal_handedness(normal_path: Path, height_path: Path) -> dict[str, Any]:
    """Empirically detect OpenGL (+Y up) vs DirectX (-Y down) normal map handedness from height gradients.

    In image coordinates (x increases right, y increases down):
      - A ridge sloping UP as x increases (dH/dx > 0) faces LEFT (Nx < 0), so corr(Nx, -dH/dx) > 0.
      - A ridge sloping UP as y increases (dH/dy > 0, higher toward bottom) faces UP in image space:
          * OpenGL (+Y up): Ny > 0  -> corr(Ny, +dH/dy) > 0
          * DirectX (-Y down): Ny < 0 -> corr(Ny, +dH/dy) < 0
    """
    with Image.open(normal_path) as n_im:
        n_arr = np.asarray(n_im.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(height_path) as h_im:
        h_raw = np.asarray(h_im, dtype=np.float32)
    if h_raw.ndim == 3:
        h_raw = h_raw.mean(axis=-1)
    h_norm = h_raw / (65535.0 if h_raw.size > 0 and h_raw.max() > 255.0 else 255.0)
    if h_norm.shape != n_arr.shape[:2]:
        h_norm = np.asarray(
            Image.fromarray((np.clip(h_norm, 0, 1) * 255).astype(np.uint8)).resize(
                (n_arr.shape[1], n_arr.shape[0]), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0

    # Periodic central differences so seamless boundaries stay clean
    dh_dx = 0.5 * (np.roll(h_norm, -1, axis=1) - np.roll(h_norm, 1, axis=1))
    dh_dy = 0.5 * (np.roll(h_norm, -1, axis=0) - np.roll(h_norm, 1, axis=0))
    nx = n_arr[:, :, 0] * 2.0 - 1.0
    ny = n_arr[:, :, 1] * 2.0 - 1.0

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        a0, b0 = a - a.mean(), b - b.mean()
        denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
        return float((a0 * b0).sum() / denom) if denom > 1e-8 else 0.0

    corr_x = _corr(nx, -dh_dx)
    corr_y_opengl = _corr(ny, dh_dy)
    if abs(corr_y_opengl) < 0.10:
        convention = "ambiguous"
    elif corr_y_opengl > 0.0:
        convention = "opengl_plus_y"
    else:
        convention = "directx_minus_y"
    return {
        "detected_convention": convention,
        "corr_nx_vs_neg_dhdx": round(corr_x, 4),
        "corr_ny_vs_dhdy_opengl_sign": round(corr_y_opengl, 4),
    }


def flip_normal_green_channel(normal_path: Path, dst_path: Path) -> None:
    with Image.open(normal_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    arr[:, :, 1] = 255 - arr[:, :, 1]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.stem}.tmp.{os.getpid()}{dst_path.suffix}")
    try:
        Image.fromarray(arr, mode="RGB").save(tmp_path, format="PNG")
        os.replace(tmp_path, dst_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def pack_ue5_orm(ao_path: Path, rough_path: Path, out_path: Path, metallic_scalar: float = 0.0) -> None:
    with Image.open(ao_path) as ao_im:
        ao = np.asarray(ao_im.convert("L"), dtype=np.uint8)
    with Image.open(rough_path) as r_im:
        rough = np.asarray(r_im.convert("L").resize((ao.shape[1], ao.shape[0])), dtype=np.uint8)
    metal = np.full_like(ao, int(round(max(0.0, min(1.0, metallic_scalar)) * 255.0)))
    orm = np.stack([ao, rough, metal], axis=-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(orm, mode="RGB").save(out_path)


def build_materialcraft_handoff(slug: str, pbr_dir: Path, size: int) -> dict[str, Any]:
    """Generate ready-to-use MaterialCraft MCP `bitmap_import` + `pbr` graph handoff spec."""
    root = MATERIALCRAFT_ROOT.resolve()
    rel_paths: dict[str, str] = {}
    for ch in ("baseColor", "normal", "roughness", "height", "ambientOcclusion"):
        fp = (pbr_dir / f"{slug}_{ch}.png").resolve()
        try:
            rel_paths[ch] = fp.relative_to(root).as_posix()
        except ValueError:
            rel_paths[ch] = fp.as_posix()

    return {
        "materialcraft_read_root": str(root),
        "graph_name": f"M_{slug}",
        "graph_size": size,
        "bitmap_import_calls": [
            {"tool": "bitmap_import", "args": {"path": rel_paths[ch], "name": f"{slug}_{ch}"}}
            for ch in ("baseColor", "normal", "roughness", "height", "ambientOcclusion")
        ],
        "recommended_parametric_additions": [
            "Wire baseColor bitmap -> hsl (colorway variation) -> blend(Multiply with AO or Dirt) -> baseColor output",
            "Wire roughness bitmap -> levels (wetness / gloss polish slider) -> roughness output",
            "Author metallic via uniform (0.0 dielectric) or curvature/height mask -> metallic output (Tatami omits metallic)",
            "Export with outputs_export(pattern='$(graph)_$(usage)', dir=...) then run data_optics.py material --strict",
        ],
        "relative_paths": rel_paths,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Local RTX 4090 Comfy Tatami PBR generator + Data Optics + MaterialCraft handoff")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--image", help="Input swatch/texture PNG or JPG (Image-to-Material mode)")
    src_grp.add_argument("--prompt", help="Text prompt for Stage-A seamless tile generation via FLUX.3 Klein (Text-to-Material mode)")
    ap.add_argument("--negative", default="perspective, vignette, drop shadow, studio edge, border frame, text, watermark, blurry")
    ap.add_argument("--slug", required=True, help="Output material slug (e.g. medieval_crimson_wool)")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: output/tatami/<slug>)")
    ap.add_argument("--size", type=int, default=1024, help="Tile resolution for T2I stage (default: 1024; use 2048 for hero)")
    ap.add_argument("--variant", choices=["distilled", "base"], default="distilled", help="FLUX.3 Klein variant for T2I stage")
    ap.add_argument("--steps", type=int, default=None, help="FLUX.3 steps (default: 16 distilled / 50 base)")
    ap.add_argument("--cfg", type=float, default=None, help="FLUX.3 CFG (default: 1.0 distilled / 4.0 base)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed for T2I stage")
    ap.add_argument("--no-tile-x", action="store_true", help="Disable horizontal seamless tiling")
    ap.add_argument("--no-tile-y", action="store_true", help="Disable vertical seamless tiling")
    ap.add_argument("--normal-convention", choices=["native", "directx", "opengl"], default="native",
                    help="Keep native Tatami normal green channel or auto-convert to DirectX (-Y, UE5) / OpenGL (+Y, Blender)")
    ap.add_argument("--pack-orm", action="store_true", help="Also write UE5 channel-packed <slug>_orm.png in ue5_orm/")
    ap.add_argument("--metallic-scalar", type=float, default=0.0, help="Uniform metallic value for --pack-orm (default: 0.0)")
    ap.add_argument("--skip-optics", action="store_true", help="Skip automatic data_optics.py material check")
    ap.add_argument("--strict", action="store_true", help="Return non-zero if Data Optics material check fails")
    ap.add_argument("--url", default=COMFY_URL_DEFAULT, help="ComfyUI HTTP base URL")
    ap.add_argument("--auto-start-comfy", action="store_true", help="Start headless ComfyUI if not already running and stop on exit")
    args = ap.parse_args()

    missing = check_tatami_models()
    if missing:
        print("ERROR: Missing Comfy-Tatami weights in C:\\ComfyUI\\ComfyUI\\models\\:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("Download from https://huggingface.co/Comfy-Org/Comfy-Tatami", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (PIPELINE_ROOT / "output" / "tatami" / args.slug).resolve()
    pbr_dir = out_dir / "pbr"
    src_dir = out_dir / "source"
    optics_dir = out_dir / "optics"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    base_url = args.url.rstrip("/")
    tile_x = not args.no_tile_x
    tile_y = not args.no_tile_y

    comfy_proc: subprocess.Popen[Any] | None = None
    staged_comfy_input: Path | None = None
    try:
        if not is_comfy_alive(base_url):
            if not args.auto_start_comfy:
                raise RuntimeError(f"ComfyUI is not running at {base_url}; start it or pass --auto-start-comfy.")
            comfy_proc = start_headless_comfy(base_url, out_dir / "comfyui_headless.log")
        else:
            print(f"[tatami] Using running ComfyUI at {base_url}", flush=True)

        t_total = time.time()
        seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
        source_swatch = src_dir / f"{args.slug}_source_swatch.png"

        # ---- Stage A: obtain seamless source texture ----
        if args.prompt:
            if args.variant == "base":
                unet_cands = ["flux3-image-klein-base-bf16.safetensors", "flux3-image-klein-base-int8-convrot.safetensors"]
                steps = args.steps if args.steps is not None else 50
                cfg = args.cfg if args.cfg is not None else 4.0
            else:
                unet_cands = ["flux3-image-klein-bf16.safetensors", "flux3-image-klein-int8-convrot.safetensors"]
                steps = args.steps if args.steps is not None else 16
                cfg = args.cfg if args.cfg is not None else 1.0
            unet = pick_installed_model("diffusion_models", unet_cands)
            clip = pick_installed_model("text_encoders", ["qwen3vl_4b_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors"])
            vae = pick_installed_model("vae", ["flux2-vae.safetensors"])
            print(f"[tatami] Stage A: FLUX.3 Klein Seamless T2I ({args.size}x{args.size}, steps={steps}, cfg={cfg}, seed={seed})", flush=True)
            t2i_graph = build_flux3_seamless_tile_graph(
                prompt_text=args.prompt,
                negative_text=args.negative,
                size=args.size,
                seed=seed,
                steps=steps,
                cfg=cfg,
                alpha=16.0,
                unet_name=unet,
                clip_name=clip,
                vae_name=vae,
                tile_x=tile_x,
                tile_y=tile_y,
                offset_check=True,
                filename_prefix=f"tatami_src_{args.slug}",
            )
            queue_and_collect(base_url, t2i_graph, {"13": source_swatch}, timeout_s=360.0)
            # Release FLUX.3 weights before loading 20.5 GB Qwen-Image-Edit-2509 + 5 Tatami LoRAs on 24 GB GPU
            print("[tatami] Freeing ComfyUI VRAM before Stage B (Comfy Tatami)...", flush=True)
            free_comfy_vram(base_url)
        else:
            in_p = Path(args.image).resolve()
            if not in_p.is_file():
                raise FileNotFoundError(f"Input swatch not found: {in_p}")
            if in_p != source_swatch.resolve():
                with Image.open(in_p) as im:
                    im.convert("RGB").save(source_swatch, "PNG")

        # Stage input swatch into ComfyUI/input/ under a unique per-run filename
        COMFY_INPUT.mkdir(parents=True, exist_ok=True)
        comfy_in_name = f"tatami_in_{os.getpid()}_{int(time.time() * 1000)}_{args.slug}.png"
        staged_comfy_input = COMFY_INPUT / comfy_in_name
        shutil.copy2(source_swatch, staged_comfy_input)

        # ---- Stage B: Comfy Tatami 5-LoRA 1-step PBR estimation ----
        print(f"[tatami] Stage B: Comfy Tatami 5-LoRA PBR estimation (tile_x={tile_x}, tile_y={tile_y})...", flush=True)
        i2mat_graph = build_tatami_i2mat_graph(
            input_image_name=comfy_in_name,
            tile_x=tile_x,
            tile_y=tile_y,
            prefix=f"tatami_{args.slug}",
        )
        pbr_targets = {
            "19": pbr_dir / f"{args.slug}_baseColor.png",
            "24": pbr_dir / f"{args.slug}_roughness.png",
            "38": pbr_dir / f"{args.slug}_ambientOcclusion.png",
            "45": pbr_dir / f"{args.slug}_height.png",
            "59": pbr_dir / f"{args.slug}_normal.png",
        }
        queue_and_collect(base_url, i2mat_graph, pbr_targets, timeout_s=600.0)

        # Empirical Normal green-channel handedness check against 16-bit Height
        norm_info = detect_normal_handedness(pbr_targets["59"], pbr_targets["45"])
        norm_flipped = False
        if norm_info["detected_convention"] == "ambiguous":
            if args.normal_convention != "native":
                print(
                    f"[tatami] WARNING: Normal handedness correlation is ambiguous "
                    f"(corr_y_gl={norm_info['corr_ny_vs_dhdy_opengl_sign']}); skipping green-channel flip.",
                    file=sys.stderr,
                    flush=True,
                )
        elif args.normal_convention == "directx" and norm_info["detected_convention"] == "opengl_plus_y":
            flip_normal_green_channel(pbr_targets["59"], pbr_targets["59"])
            norm_flipped = True
        elif args.normal_convention == "opengl" and norm_info["detected_convention"] == "directx_minus_y":
            flip_normal_green_channel(pbr_targets["59"], pbr_targets["59"])
            norm_flipped = True
        final_norm_info = detect_normal_handedness(pbr_targets["59"], pbr_targets["45"]) if norm_flipped else norm_info
        print(
            f"[tatami] Normal handedness: native={norm_info['detected_convention']} "
            f"(corr_x={norm_info['corr_nx_vs_neg_dhdx']}, corr_y_gl={norm_info['corr_ny_vs_dhdy_opengl_sign']}) "
            f"flipped={norm_flipped} final={final_norm_info['detected_convention']}",
            flush=True,
        )

        # Optional UE5 ORM packing
        orm_path: Path | None = None
        if args.pack_orm:
            orm_path = out_dir / "ue5_orm" / f"{args.slug}_orm.png"
            pack_ue5_orm(pbr_targets["38"], pbr_targets["24"], orm_path, args.metallic_scalar)
            print(f"[tatami] Packed UE5 ORM -> {orm_path}", flush=True)

        # MaterialCraft handoff manifest
        with Image.open(pbr_targets["19"]) as im_bc:
            out_w, out_h = im_bc.size
        mc_handoff = build_materialcraft_handoff(args.slug, pbr_dir, max(out_w, out_h))
        mc_path = out_dir / "materialcraft_handoff.json"
        mc_path.write_text(json.dumps(mc_handoff, indent=2), encoding="utf-8")

        # ---- Stage C: Data Optics material QA ----
        optics_rc = 0
        optics_crashed = False
        optics_report: dict[str, Any] | None = None
        if not args.skip_optics:
            rep_file = optics_dir / "artcraft_optics_report.json"
            if rep_file.exists():
                rep_file.unlink()
            qa_cmd = [
                sys.executable,
                str(PIPELINE_ROOT / "scripts" / "artcraft_qa_inspect.py"),
                "--mode",
                "material",
                "--dir",
                str(pbr_dir),
                "--out-dir",
                str(optics_dir),
            ]
            if args.strict:
                qa_cmd.append("--strict")
            print(f"[tatami] Stage C: Running Data Optics material QA...", flush=True)
            qa_proc = subprocess.run(qa_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            optics_rc = qa_proc.returncode
            print(qa_proc.stdout.strip(), flush=True)
            if qa_proc.stderr.strip():
                print(qa_proc.stderr.strip(), file=sys.stderr, flush=True)
            if rep_file.is_file():
                optics_report = json.loads(rep_file.read_text(encoding="utf-8"))
            if optics_rc not in (0, 1) or optics_report is None:
                optics_crashed = True
                print(
                    f"[tatami] ERROR: Stage C Data Optics crashed or produced no report (rc={optics_rc}, report_exists={optics_report is not None})",
                    file=sys.stderr,
                    flush=True,
                )

        manifest = {
            "slug": args.slug,
            "mode": "text_to_material" if args.prompt else "image_to_material",
            "prompt": args.prompt,
            "seed": seed if args.prompt else None,
            "resolution": [out_w, out_h],
            "seamless": {"tile_x": tile_x, "tile_y": tile_y},
            "elapsed_sec": round(time.time() - t_total, 2),
            "source_swatch": str(source_swatch),
            "pbr_maps": {
                "baseColor": str(pbr_targets["19"]),
                "roughness": str(pbr_targets["24"]),
                "ambientOcclusion": str(pbr_targets["38"]),
                "height": str(pbr_targets["45"]),
                "normal": str(pbr_targets["59"]),
            },
            "ue5_orm": str(orm_path) if orm_path else None,
            "normal_handedness_native": norm_info,
            "normal_handedness_final": final_norm_info,
            "normal_green_flipped": norm_flipped,
            "materialcraft_handoff": str(mc_path),
            "optics_status": optics_report.get("status") if optics_report else None,
            "optics_flags": optics_report.get("flags") if optics_report else [],
            "optics_warnings": optics_report.get("warnings") if optics_report else [],
            "optics_strip": str(optics_dir / "qa_material_optics_strip.png") if not args.skip_optics else None,
        }
        man_path = out_dir / "tatami_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[tatami] DONE in {manifest['elapsed_sec']}s -> {man_path}", flush=True)
        if optics_crashed:
            return optics_rc if optics_rc != 0 else 2
        return optics_rc if args.strict else 0
    finally:
        if staged_comfy_input is not None:
            try:
                staged_comfy_input.unlink(missing_ok=True)
            except OSError:
                pass
        stop_headless_comfy(comfy_proc)


if __name__ == "__main__":
    raise SystemExit(main())
