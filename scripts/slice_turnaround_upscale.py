"""
GameAssetPipeline — Stage 3 Turnaround Slicer & GPU Upscaler (4x-UltraSharp via ComfyUI)

3-Stage Character Multiview Workflow:
  Stage 1: High-res single Front concept (`1440x2160` native 2K, or `1024x1536`) — lock face, eyes, attire first.
  Stage 2: Edit Stage 1 into a 1-page multi-view turnaround sheet (`1920x1024` 3-view or `2048x1024` 4-view)
           so all angles share one self-attention pass for rock-solid geometric & anatomical consistency.
  Stage 3 (this script):
           1. Estimates the per-row studio cyclorama gradient (`row_bg[y]`) so vertical floor/wall lighting
              gradients never confuse foreground segmentation.
           2. Cleanly detects and slices each figure column with zero neighbor-limb bleed.
           3. Upscales each derived angle via ComfyUI `UpscaleModelLoader` + `ImageUpscaleWithModel`
              (default `4x-UltraSharp.pth`, ~3-4s/angle on RTX 4090, zero hallucination).
           4. Re-frames every upscaled angle onto a seamless cyclorama backdrop matching the
              Stage 1 Front dimensions, whose head-top and boot-sole match that master to the pixel.
           5. Outputs `01_front.png`, `02_left.png`, `03_back.png` (+ optional `04_right.png`) and
              an alignment QA strip (`qa_3stage_strip.png`) with horizontal guide lines.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from comfy_url import normalize_comfy_url
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

COMFY_URL_DEFAULT = "http://127.0.0.1:8188"
_SAFE_VIEW_RE = re.compile(r"^[A-Za-z0-9._-]+$")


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


def _atomic_save_png(img: Image.Image, dest: Path) -> None:
    """Atomically save a PIL image as PNG via a PID-unique `.part` file + `os.replace`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        img.save(part_path, format="PNG")
        os.replace(part_path, dest)
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _resample_row_bg(row_bg: np.ndarray, target_h: int) -> np.ndarray:
    """Vertically resample a per-row RGB backdrop profile (H x 3) to (target_h x 3)."""
    arr = np.asarray(row_bg, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected row_bg shape (H, 3), got {arr.shape}")
    if target_h <= 0:
        raise ValueError(f"target_h must be > 0, got {target_h}")
    src_h = arr.shape[0]
    if src_h == 0:
        return np.zeros((target_h, 3), dtype=np.float32)
    if src_h == target_h:
        return arr.copy()
    if src_h == 1 or target_h == 1:
        return np.repeat(arr[:1], target_h, axis=0)
    src_y = np.arange(src_h, dtype=np.float32)
    dst_y = np.clip(
        (np.arange(target_h, dtype=np.float32) + 0.5) * (src_h / float(target_h)) - 0.5,
        0.0,
        float(src_h - 1),
    )
    out = np.empty((target_h, 3), dtype=np.float32)
    for c in range(3):
        out[:, c] = np.interp(dst_y, src_y, arr[:, c])
    return out


def validate_view_names(raw_views: str) -> list[str]:
    """Parse and validate comma-separated `--views` names (non-empty, unique, path-safe)."""
    parts = [v.strip() for v in raw_views.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError("--views must be a non-empty comma-separated list with no empty entries.")
    seen_lower: set[str] = set()
    validated: list[str] = []
    for name in parts:
        if name in (".", "..") or not _SAFE_VIEW_RE.fullmatch(name):
            raise ValueError(
                f"Invalid view name {name!r}: must match ^[A-Za-z0-9._-]+$ and not be '.' or '..'."
            )
        low = name.lower()
        if low in seen_lower:
            raise ValueError(f"Duplicate view name {name!r} in --views.")
        seen_lower.add(low)
        validated.append(name)
    return validated


def estimate_row_bg(arr: np.ndarray, margin_frac: float = 0.025) -> np.ndarray:
    """
    Estimate per-row studio cyclorama RGB (shape H x 3) from outer left & right strips.
    Handles vertical wall-to-floor lighting gradients cleanly.
    """
    h, w, _ = arr.shape
    m = max(6, int(w * margin_frac))
    strips = np.concatenate([arr[:, :m, :], arr[:, w - m :, :]], axis=1)  # H x (2m) x 3
    row_bg = np.median(strips, axis=1).astype(np.float32)  # H x 3
    # Smooth vertically with a tiny box filter so noise doesn't jitter row_bg
    k = 11
    pad = k // 2
    padded = np.pad(row_bg, ((pad, pad), (0, 0)), mode="edge")
    csum = np.cumsum(np.vstack([np.zeros((1, 3), dtype=np.float32), padded]), axis=0)
    return (csum[k:] - csum[:-k]) / float(k)


def foreground_mask_rowbg(arr: np.ndarray, row_bg: np.ndarray, thresh: float = 22.0) -> np.ndarray:
    """Foreground boolean mask comparing each pixel against its row's studio backdrop RGB."""
    diff = np.linalg.norm(arr.astype(np.float32) - row_bg[:, None, :], axis=2)
    return diff > thresh


def tight_bbox(mask: np.ndarray, min_pixels: int = 8) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) inclusive-exclusive bounding box of foreground."""
    col_counts = mask.sum(axis=0)
    row_counts = mask.sum(axis=1)
    xs = np.where(col_counts >= min_pixels)[0]
    ys = np.where(row_counts >= min_pixels)[0]
    if len(xs) == 0 or len(ys) == 0:
        h, w = mask.shape
        return (0, 0, w, h)
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)


def _pick_valley_column(col_energy: np.ndarray, lo: int, hi: int, approx: int) -> int:
    """Return the midpoint of the widest contiguous minimum run in `col_energy[lo:hi]`
    (within 1e-6 of min_val), breaking ties by closest midpoint to `approx`."""
    seg = np.asarray(col_energy[lo:hi], dtype=np.float64)
    if seg.size == 0:
        return lo
    min_val = float(np.min(seg))
    is_min = np.abs(seg - min_val) <= 1e-6
    runs: list[tuple[int, int]] = []
    in_run = False
    r_start = 0
    for idx, flag in enumerate(is_min):
        if flag and not in_run:
            r_start = idx
            in_run = True
        elif not flag and in_run:
            runs.append((lo + r_start, lo + idx))
            in_run = False
    if in_run:
        runs.append((lo + r_start, lo + len(is_min)))

    best_s, best_e = max(
        runs,
        key=lambda r: (r[1] - r[0], -abs(0.5 * (r[0] + r[1] - 1) - approx)),
    )
    return (best_s + best_e - 1) // 2


def find_figure_boxes(
    sheet_img: Image.Image,
    expected_views: int = 3,
    row_bg: np.ndarray | None = None,
) -> list[tuple[int, int, int, int]]:
    """
    Locate `expected_views` full-body figures left-to-right on a turnaround sheet.
    Returns tight (x0, y0, x1, y1) bounding boxes with zero bleed from neighboring poses.
    """
    arr = np.asarray(sheet_img.convert("RGB"))
    h, w, _ = arr.shape
    sheet_bg = _resample_row_bg(row_bg, h) if row_bg is not None else estimate_row_bg(arr)
    mask = foreground_mask_rowbg(arr, sheet_bg, thresh=22.0)

    # Ignore soft floor shadow right at the very bottom 1% when finding horizontal figure gaps
    col_energy = mask[: int(h * 0.99), :].sum(axis=0)
    active = col_energy > max(6, int(h * 0.012))

    spans: list[tuple[int, int]] = []
    in_span = False
    start = 0
    for x in range(w):
        if active[x] and not in_span:
            start = x
            in_span = True
        elif not active[x] and in_span:
            spans.append((start, x))
            in_span = False
    if in_span:
        spans.append((start, w))

    # Merge tiny horizontal gaps (< 1.5% sheet width) inside one figure (e.g. between fingers & hip)
    min_gap = max(8, int(w * 0.015))
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and (s - merged[-1][1]) < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    merged = [(s, e) for s, e in merged if (e - s) >= int(w * 0.04)]

    if expected_views <= 0:
        return []

    if len(merged) == expected_views:
        x_ranges = merged
    else:
        # Valley search around equal partitions with strictly increasing non-overlapping cuts
        half_win = min(int(w * 0.10), max(1, int(w / (2.5 * expected_views))))
        cuts = [0]
        for k in range(1, expected_views):
            approx = int(round(w * k / expected_views))
            max_allowed = w - (expected_views - k)
            lo = max(cuts[-1] + 1, approx - half_win)
            hi = min(max_allowed, approx + half_win)
            if hi <= lo:
                if max_allowed >= cuts[-1] + 1:
                    valley = min(max(cuts[-1] + 1, approx), max_allowed)
                else:
                    valley = min(w, cuts[-1] + 1)
            else:
                valley = _pick_valley_column(col_energy, lo, hi, approx)
            cuts.append(valley)
        cuts.append(w)
        x_ranges = [(cuts[i], cuts[i + 1]) for i in range(expected_views)]

    boxes: list[tuple[int, int, int, int]] = []
    for x0, x1 in x_ranges:
        if x1 <= x0:
            x0 = max(0, min(x0, w - 1))
            x1 = min(w, x0 + 1)
        sub_mask = mask[:, x0:x1]
        bx0, by0, bx1, by1 = tight_bbox(sub_mask, min_pixels=6)
        boxes.append((x0 + bx0, by0, x0 + bx1, by1))
    return boxes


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


def comfy_upscale_image(
    base_url: str,
    src_path: Path,
    out_path: Path,
    model_name: str = "4x-UltraSharp.pth",
    timeout_s: float = 120.0,
    client: httpx.Client | None = None,
) -> Path:
    """Upscale a single image through ComfyUI UpscaleModelLoader + ImageUpscaleWithModel."""
    base_url = base_url.rstrip("/")
    in_name = f"up_{os.getpid()}_{int(time.time() * 1000)}_{src_path.name}"

    own_client = client is None
    http = client if client is not None else httpx.Client()
    try:
        uploaded_name = upload_image_to_comfy(base_url, src_path, in_name, client=http)
        graph: dict[str, Any] = {
            "1": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model_name}},
            "2": {"class_type": "LoadImage", "inputs": {"image": uploaded_name}},
            "3": {
                "class_type": "ImageUpscaleWithModel",
                "inputs": {"upscale_model": ["1", 0], "image": ["2", 0]},
            },
            "4": {
                "class_type": "SaveImage",
                "inputs": {"images": ["3", 0], "filename_prefix": f"upscaled_{src_path.stem}"},
            },
        }

        r = http.post(f"{base_url}/prompt", json={"prompt": graph}, timeout=30.0)
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI upscale /prompt error {r.status_code}: {r.text}")
        pid = r.json()["prompt_id"]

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
                    raise RuntimeError(f"ComfyUI upscale /history/{pid} HTTP {status_code}: {exc}") from exc
                transient_errors += 1
                if time.time() - t0 > timeout_s or transient_errors >= 10:
                    raise RuntimeError(f"ComfyUI upscale /history/{pid} polling failed: {exc}") from exc
                time.sleep(0.5)
                continue
            except (httpx.RequestError, ValueError) as exc:
                transient_errors += 1
                if time.time() - t0 > timeout_s or transient_errors >= 10:
                    raise RuntimeError(f"ComfyUI upscale /history/{pid} polling failed: {exc}") from exc
                time.sleep(0.5)
                continue

            if isinstance(hist, dict) and pid in hist:
                entry = hist[pid] or {}
                status = entry.get("status") or {}
                status_str = status.get("status_str")
                if status_str == "error":
                    raise RuntimeError(f"ComfyUI upscale error: {json.dumps(status, indent=2)}")
                outputs = entry.get("outputs") or {}
                ordered_outputs: list[dict[str, Any]] = []
                if isinstance(outputs.get("4"), dict):
                    ordered_outputs.append(outputs["4"])
                for nid, node_out in outputs.items():
                    if nid != "4" and isinstance(node_out, dict):
                        ordered_outputs.append(node_out)
                for node_out in ordered_outputs:
                    imgs = node_out.get("images") or []
                    if imgs:
                        info = imgs[0]
                        view_params = {
                            "filename": info["filename"],
                            "subfolder": info.get("subfolder", ""),
                            "type": info.get("type", "output"),
                        }
                        img_bytes: bytes | None = None
                        last_dl_exc: Exception | None = None
                        for attempt in range(3):
                            try:
                                vr = http.get(f"{base_url}/view", params=view_params, timeout=30.0)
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
                                time.sleep(0.5)
                        if img_bytes is None:
                            raise RuntimeError(
                                f"ComfyUI upscale /view download failed after 3 attempts: {last_dl_exc}"
                            ) from last_dl_exc
                        _atomic_write_bytes(out_path, img_bytes)
                        return out_path
                raise RuntimeError(
                    f"ComfyUI upscale prompt_id={pid} finished (status={status_str!r}) "
                    f"with no output images (outputs={list(outputs.keys())})"
                )
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"Timed out waiting for upscale prompt {pid}")
            time.sleep(0.35)
    finally:
        if own_client:
            http.close()


def normalize_to_front_baseline(
    upscaled_crop: Image.Image,
    target_size: tuple[int, int],
    front_y0: int,
    front_y1: int,
    front_row_bg: np.ndarray,
    crop_row_bg: np.ndarray | None = None,
) -> Image.Image:
    """
    Re-frame an upscaled figure crop onto a seamless `target_size` studio cyclorama canvas
    matching Stage 1 Front's vertical lighting gradient, head-top (`front_y0`), and foot-sole (`front_y1`).
    Never shrinks figure height relative to Front — caller widens canvas_w if an A-pose is wider than 1024.
    When `crop_row_bg` (sliced from the full turnaround sheet's clean outer margins) is provided,
    it is resampled vertically to `h` and `new_h` instead of re-estimating from tight figure crop edges.
    """
    arr = np.asarray(upscaled_crop.convert("RGB"))
    h, w, _ = arr.shape
    if crop_row_bg is not None:
        src_row_bg = _resample_row_bg(crop_row_bg, h)
    else:
        src_row_bg = estimate_row_bg(arr, margin_frac=0.04)
    mask = foreground_mask_rowbg(arr, src_row_bg, thresh=22.0)
    bx0, by0, bx1, by1 = tight_bbox(mask, min_pixels=12)

    fig_h = max(1, by1 - by0)

    target_w, target_h = target_size
    desired_fig_h = max(1, front_y1 - front_y0)
    scale = desired_fig_h / float(fig_h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = upscaled_crop.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
    r_arr = np.asarray(resized, dtype=np.float32)

    s_bx0 = int(round(bx0 * scale))
    s_bx1 = int(round(bx1 * scale))
    s_by1 = int(round(by1 * scale))

    fig_cx = (s_bx0 + s_bx1) // 2
    paste_x = (target_w // 2) - fig_cx
    paste_y = front_y1 - s_by1

    # Build destination canvas with exact vertical cyclorama gradient from Stage 1 Front
    dst_front_row_bg = _resample_row_bg(front_row_bg, target_h)
    canvas_arr = np.repeat(dst_front_row_bg[:, None, :], target_w, axis=1).copy()

    dx0 = max(0, paste_x)
    dy0 = max(0, paste_y)
    dx1 = min(target_w, paste_x + new_w)
    dy1 = min(target_h, paste_y + new_h)
    sx0 = dx0 - paste_x
    sy0 = dy0 - paste_y
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)

    if dx1 > dx0 and dy1 > dy0:
        src_patch = r_arr[sy0:sy1, sx0:sx1, :]
        dst_bg_patch = canvas_arr[dy0:dy1, dx0:dx1, :]

        if crop_row_bg is not None:
            r_row_bg = _resample_row_bg(crop_row_bg, new_h)
        else:
            r_row_bg = _resample_row_bg(src_row_bg, new_h)
        src_bg_patch = r_row_bg[sy0:sy1, None, :]

        dist = np.linalg.norm(src_patch - src_bg_patch, axis=2)
        raw_fg_alpha = np.clip((dist - 7.0) / 14.0, 0.0, 1.0)

        # Restrict background replacement strictly to border-connected background pixels
        # so neutral-grey interior pixels (steel armor, wool, hair) keep fg_alpha = 1.0.
        bg_candidate = dist <= 21.0
        seed = np.zeros_like(bg_candidate, dtype=bool)
        seed[0, :] = bg_candidate[0, :]
        seed[-1, :] = bg_candidate[-1, :]
        seed[:, 0] = bg_candidate[:, 0]
        seed[:, -1] = bg_candidate[:, -1]
        exterior_bg = ndimage.binary_propagation(seed, mask=bg_candidate)
        ext_halo = ndimage.binary_dilation(exterior_bg, iterations=1)
        fg_alpha = np.where(ext_halo, raw_fg_alpha, 1.0).astype(np.float32)

        ph, pw = fg_alpha.shape
        feather = 20
        wy = np.ones(ph, dtype=np.float32)
        wx = np.ones(pw, dtype=np.float32)
        if ph > 2 * feather:
            wy[:feather] = np.linspace(0.0, 1.0, feather)
            wy[-feather:] = np.linspace(1.0, 0.0, feather)
        if pw > 2 * feather:
            wx[:feather] = np.linspace(0.0, 1.0, feather)
            wx[-feather:] = np.linspace(1.0, 0.0, feather)
        edge_w = wy[:, None] * wx[None, :]

        blend = fg_alpha * np.clip(edge_w * 2.0, 0.0, 1.0)
        blend = np.where(fg_alpha > 0.5, np.maximum(blend, fg_alpha), blend)
        blend = np.where(~ext_halo, 1.0, blend)

        comp = dst_bg_patch * (1.0 - blend[..., None]) + src_patch * blend[..., None]
        canvas_arr[dy0:dy1, dx0:dx1, :] = comp

    return Image.fromarray(np.clip(canvas_arr, 0, 255).astype(np.uint8))


def pad_front_canvas_width(front_img: Image.Image, target_w: int, front_row_bg: np.ndarray) -> Image.Image:
    """Pad Stage 1 Front horizontally with its exact cyclorama gradient without resampling a single pixel."""
    w, h = front_img.size
    if target_w <= w:
        return front_img
    aligned_row_bg = _resample_row_bg(front_row_bg, h)
    canvas_arr = np.repeat(aligned_row_bg[:, None, :], target_w, axis=1)
    canvas = Image.fromarray(np.clip(canvas_arr, 0, 255).astype(np.uint8))
    canvas.paste(front_img, ((target_w - w) // 2, 0))
    return canvas


def build_qa_strip(
    views: list[tuple[str, Image.Image]],
    out_path: Path,
    front_y0: int,
    front_y1: int,
) -> None:
    """Create horizontal alignment strip with cyan guide lines at crown/shoulder/waist/hem/sole."""
    tw, th = views[0][1].size
    header_h = 44
    strip = Image.new("RGB", (tw * len(views), th + header_h), (24, 26, 30))
    draw = ImageDraw.Draw(strip)
    for i, (label, img) in enumerate(views):
        x0 = i * tw
        strip.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (x0, header_h))
        draw.text((x0 + 20, 14), label, fill=(235, 240, 245))

    fig_h = front_y1 - front_y0
    for frac in (0.0, 0.145, 0.415, 0.855, 1.0):
        y = header_h + int(round(front_y0 + fig_h * frac))
        draw.line([(0, y), (strip.width, y)], fill=(0, 225, 255), width=2)

    _atomic_save_png(strip, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Slice turnaround angles and upscale via ComfyUI 4x-UltraSharp")
    ap.add_argument("--front", required=True, help="Stage 1 master Front concept PNG (e.g. 1440x2160 or 1024x1536)")
    ap.add_argument("--sheet", required=True, help="Stage 2 single-page turnaround sheet PNG")
    ap.add_argument("--out-dir", required=True, help="Output directory for sliced & upscaled views")
    ap.add_argument(
        "--views",
        default="front,left,back",
        help="Comma-separated left-to-right view names on the sheet (e.g. 'front,left,back' or 'front,left,back,right')",
    )
    ap.add_argument("--upscale-model", default="4x-UltraSharp.pth")
    ap.add_argument("--url", default=COMFY_URL_DEFAULT)
    ap.add_argument("--reuse-upscaled", action="store_true", help="Reuse cached _tmp_slices/up4x_*.png if present")
    args = ap.parse_args()

    try:
        view_names = validate_view_names(args.views)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_slices"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(args.front) as im_front:
        front_img = im_front.convert("RGB")
    base_w, target_h = front_img.size
    front_arr = np.asarray(front_img)
    front_row_bg = estimate_row_bg(front_arr)
    front_mask = foreground_mask_rowbg(front_arr, front_row_bg, thresh=22.0)
    _, front_y0, _, front_y1 = tight_bbox(front_mask, min_pixels=8)
    front_fig_h = max(1, front_y1 - front_y0)
    print(f"Stage 1 Front master: {base_w}x{target_h}, figure_y=[{front_y0}, {front_y1}] (h={front_fig_h})")

    with Image.open(args.sheet) as im_sheet:
        sheet_img = im_sheet.convert("RGB")
    sheet_arr = np.asarray(sheet_img)
    sheet_row_bg = estimate_row_bg(sheet_arr)
    boxes = find_figure_boxes(sheet_img, expected_views=len(view_names), row_bg=sheet_row_bg)
    print(f"Detected {len(boxes)} clean figure boxes on {sheet_img.size} sheet:")
    # Ensure canvas_w fits every A-pose view at 100% identical head-to-boot height without clamping scale
    needed_w = base_w
    for name, box in zip(view_names, boxes):
        bw, bh = box[2] - box[0], max(1, box[3] - box[1])
        print(f"  {name:6s}: {box} (w={bw}, h={bh})")
        if name.lower() != "front":
            scaled_w = int(round(bw * (front_fig_h / float(bh)))) + 64
            if scaled_w > needed_w:
                needed_w = ((scaled_w + 15) // 16) * 16

    target_w = needed_w
    if target_w != base_w:
        print(f"Widening studio canvas {base_w}x{target_h} -> {target_w}x{target_h} so all A-pose arms fit at 100% locked height")

    front_padded = pad_front_canvas_width(front_img, target_w, front_row_bg)
    final_views: list[tuple[str, Image.Image]] = []
    front_out = out_dir / "01_front.png"
    _atomic_save_png(front_padded, front_out)
    final_views.append((f"1. FRONT (Stage 1 Master {target_w}x{target_h})", front_padded))

    # Compute safe midpoint boundaries between neighboring boxes so padding NEVER overlaps adjacent poses
    left_limits = [0] + [(boxes[i - 1][2] + boxes[i][0]) // 2 for i in range(1, len(boxes))]
    right_limits = [(boxes[i][2] + boxes[i + 1][0]) // 2 for i in range(len(boxes) - 1)] + [sheet_img.width]

    base_url = normalize_comfy_url(args.url)
    idx_counter = 2
    with httpx.Client() as http_client:
        for i, (name, (x0, y0, x1, y1)) in enumerate(zip(view_names, boxes)):
            if name.lower() == "front":
                continue
            pad_x = max(24, int((x1 - x0) * 0.12))
            pad_y = max(24, int((y1 - y0) * 0.05))
            cx0 = max(left_limits[i], x0 - pad_x)
            cy0 = max(0, y0 - pad_y)
            cx1 = max(cx0 + 1, min(right_limits[i], x1 + pad_x))
            cy1 = max(cy0 + 1, min(sheet_img.height, y1 + pad_y))

            raw_slice = sheet_img.crop((cx0, cy0, cx1, cy1))
            raw_path = tmp_dir / f"raw_{name}.png"
            _atomic_save_png(raw_slice, raw_path)

            up_path = tmp_dir / f"up4x_{name}.png"
            if args.reuse_upscaled and up_path.exists():
                with Image.open(up_path) as im_up:
                    up_img = im_up.convert("RGB")
                print(f"  Reusing cached upscaled {name}: {up_img.size}")
            else:
                t0 = time.time()
                comfy_upscale_image(base_url, raw_path, up_path, model_name=args.upscale_model, client=http_client)
                with Image.open(up_path) as im_up:
                    up_img = im_up.convert("RGB")
                print(f"  Upscaled {name}: {raw_slice.size} -> {up_img.size} via {args.upscale_model} in {time.time()-t0:.2f}s")

            crop_sheet_bg = sheet_row_bg[cy0:cy1]
            norm_img = normalize_to_front_baseline(
                up_img,
                target_size=(target_w, target_h),
                front_y0=front_y0,
                front_y1=front_y1,
                front_row_bg=front_row_bg,
                crop_row_bg=crop_sheet_bg,
            )
            out_file = out_dir / f"{idx_counter:02d}_{name}.png"
            _atomic_save_png(norm_img, out_file)
            final_views.append((f"{idx_counter}. {name.upper()} (Sliced + 4x-UltraSharp -> {target_w}x{target_h})", norm_img))
            idx_counter += 1

    qa_path = out_dir / "qa_3stage_strip.png"
    build_qa_strip(final_views, qa_path, front_y0, front_y1)
    print(f"Saved alignment QA strip: {qa_path}")


if __name__ == "__main__":
    main()
