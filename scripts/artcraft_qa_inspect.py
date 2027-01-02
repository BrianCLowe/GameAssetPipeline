"""
GameAssetPipeline — Data Optics (2D PBR, 3D UV-Seam, Vector HUD, I2I Edit-Drift & Multiview Turnaround)

Provides deterministic numerical "forensic lenses" + diagnostic contact strips over 2D/PBR/Vector
assets and diffusion I2I / turnaround edits (without forking upstream `storytold/*` binaries):

  1. `--mode material` (`MaterialCraft` `outputs_export` folder):
     - Full per-channel distribution (`min`, `max`, `mean`, `std_dev`, `p05`, `p95`, `clipped_pct`)
       exposing crushed Height/Roughness channels that `session_inspect`'s `mean` alone hides.
     - Periodic seamless wrap audit (`tile_wrap_seam_ratio` across `x=0 <-> W-1` and `y=0 <-> H-1`).
     - `8x8` macro-tiling blotch detector (`macro_blotch_ratio` catching repeating 1m floor hotspots).
     - Physical PBR validation (dielectric BaseColor coal/snow traps, dark raw metals, grey-zone metallic).
     - Outputs `qa_material_optics_strip.png` (center-shifted wrap crosshair + 3x3 floor tile + Rough/Norm).

  2. `--mode texture` (`TextureCraft` `textures_export` folder + 3D `--mesh` + optional `mask.export`):
     - Extracts exact 3D mesh UV island masks & 3D-welded UV seam edges via headless Blender 5.3.
     - Evaluates PBR stats strictly over *active 3D UV island texels* (ignoring dilation-padded gutters).
     - Measures `min_island_gutter_px` (Virtual Texture mip-bleed risk) and `uv_coverage_pct`.
     - Reconstructs 3D world normals across UV island borders (`uv_seam_world_normal_jump_deg`) and
       auto-detects OpenGL (+Y) vs. Unreal DirectX (-Y) normal green-channel convention.
     - Audits exported layer masks (`--mask`, via `command_run mask.export`) for `mask_active_coverage_pct`
       (catching 0% dead Curvature/AO generator layers or >88% flooded masks).
     - Outputs `qa_texture_optics_strip.png`.

  3. `--mode vector` (`VectorCraft` `export` transparent PNG icon, badge, or HUD asset):
     - Exact pixel ink bounding box, artboard edge clipping (`clipped_edges`), and center-of-mass balance.
     - WCAG foreground-vs-backdrop contrast ratios over both dark HUD and light parchment/map backdrops.
     - True area-integrated GPU mip downsample audit (`512px -> 64px -> 32px -> 24px`) measuring silhouette
       crispness (catching thin 1pt strokes turning into faint grey fuzz) and counter-hole survival.
     - Outputs `qa_vector_optics_strip.png` (ink bounds + 1:1 & 6x pixel-grid HUD previews on dark & light).

  4. `--mode edit_drift` (2D `Before <-> After` I2I Diffusion / PhotoCraft Edit Guardrail):
     - Compares `Edit_N` (`--after`) back against `Anchor_0` (`--before`) to stop telephone-game drift.
     - Measures pixel-locked & normalized Silhouette `IoU`, 10-band Z-caliper width drift, exterior
       cyclorama `CIE L*a*b*` Delta-E shift, `%` of foreground mutated (`Delta-E > 6`), and Sobel
       structural-edge correlation (distinguishing intentional color swaps from hallucinated anatomy).
     - Outputs `qa_edit_drift_strip.png` (Before | After + Edit BBox | Red/Cyan Drift | Delta-E Heatmap).

  5. `--mode turnaround` (Multiview `01_front` / `02_left` / `03_back` Pre-3D Alignment Guardrail):
     - Audits head-top & foot-sole baseline lock across views before paying for Tripo MV / Hunyuan MV.
     - Checks `Front (0 deg)` vs. horizontally mirrored `Back (180 deg)` Silhouette `IoU` to catch
       flipped asymmetric hats/pouches/weapons on back views.
     - Cross-correlates per-elevation (`Z = 0..100%`) `CIE L*a*b*` profiles to catch vertical belt/hem
       landmark drift and cross-view palette shifts.
     - Compares an optional `04_right` with the mirrored left view, and says when a background or floor
       reflection was not cleanly removed instead of reporting it as a shape mismatch.
     - Outputs `qa_turnaround_optics_strip.png`.

  6. `--mode ui` (Game UI, HUD, Menu, `32:9` Safe-Zone, `9-Slice` & Button-State Optics):
     - Enforces centered `16:9` safe-zone on `21:9` / `32:9` (`7680x2160`) ultrawide HUDs & screen-edge margins.
     - Stress-tests translucent RGBA menus/tooltips over *Dark Dungeon*, *Bright Snow/Sky*, and *Noisy Foliage*
       world plates using local `9x9` glyph-to-surround WCAG contrast (accounting for outlines, drop shadows & scrims).
     - Audits `--nine-slice L,T,R,B` stretch bands for ornamental taffy-smearing (+ renders a `2.5x` UMG stretch preview).
     - Audits `--hover <hover.png>` button focus `CIE L*a*b*` visibility and pixel-level label jitter on hover.
     - Extracts `1:1` native-resolution text/widget detail crops so VLM downscaling never blurs `12-14pt` UI text.
     - Outputs `qa_ui_optics_strip.png`.

Usage:
  python scripts/artcraft_qa_inspect.py --mode material --dir output/mat_cobble --out-dir output/qa_cobble
  python scripts/artcraft_qa_inspect.py --mode texture --dir output/tex_shield --mesh shield.glb --mask wear_mask.png
  python scripts/artcraft_qa_inspect.py --mode vector --input icon_camp.png --out-dir output/qa_icon_camp
  python scripts/artcraft_qa_inspect.py --mode edit_drift --before living.png --after undead.png --out-dir output/qa_drift
  python scripts/artcraft_qa_inspect.py --mode turnaround --front 01_front.png --side 02_left.png --back 03_back.png
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


# ---------------------------------------------------------------------------
# Color-Space & Image Loading Helpers (8-bit, 16-bit uint16 PNG/TIFF, float)
# ---------------------------------------------------------------------------
def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1.0 / 2.4) - 0.055).astype(np.float32)


def _ensure_rgb(arr: np.ndarray) -> np.ndarray:
    """Return an HxWx3 float32 RGB slice, expanding 1-channel grayscale inputs cleanly."""
    if arr.shape[2] >= 3:
        return arr[:, :, :3]
    return np.repeat(arr[:, :, :1], 3, axis=2)


def _dumps_json(obj: Any) -> str:
    """Serialize report dicts as strict JSON (forbidding NaN/Infinity leakage)."""
    return json.dumps(obj, indent=2, allow_nan=False)


def _pil_to_float_array(img: Image.Image) -> tuple[np.ndarray, int]:
    """
    Convert an open PIL Image to float32 HxWxC in [0..1] (C in {1, 3, 4}), handling 16-bit
    big/little-endian (`I;16B`, `I;16L`, `I;16`), signed int32 (`I`), float32 (`F`), and
    alternate color/premultiplied modes (`YCbCr`, `LAB`, `HSV`, `RGBX`, `RGBa`, `La`, `CMYK`).
    Returns `(arr, nonfinite_count)`.
    """
    if img.mode in ("P", "PA"):
        target_mode = "RGBA" if ("transparency" in img.info or img.mode == "PA") else "RGB"
        img = img.convert(target_mode)
    elif img.mode in ("CMYK", "YCbCr", "LAB", "HSV", "RGBX"):
        img = img.convert("RGB")
    elif img.mode == "RGBa":
        img = img.convert("RGBA")
    elif img.mode == "La":
        img = img.convert("LA").convert("RGBA")
    elif img.mode == "1":
        img = img.convert("L")
    arr_raw = np.array(img)

    nonfinite_count = 0
    if arr_raw.dtype.kind == "u" and arr_raw.dtype.itemsize == 2:
        arr = arr_raw.astype(np.float32) / 65535.0
    elif arr_raw.dtype.kind == "i":
        # PIL loads 16-bit grayscale PNG (`I`) as int32 [0..65535]; divide unconditionally so dark 16-bit maps stay dark
        arr = np.clip(arr_raw.astype(np.float32) / 65535.0, 0.0, 1.0)
    elif arr_raw.dtype.kind == "u" and arr_raw.dtype.itemsize == 1:
        arr = arr_raw.astype(np.float32) / 255.0
    elif arr_raw.dtype.kind == "u":
        max_u = float((1 << (8 * arr_raw.dtype.itemsize)) - 1)
        arr = np.clip(arr_raw.astype(np.float32) / max_u, 0.0, 1.0)
    else:
        arr_f = arr_raw.astype(np.float32)
        nonfinite_count = int(np.sum(~np.isfinite(arr_f)))
        arr = np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=0.0)

    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim == 3 and arr.shape[2] == 2:
        # Grayscale + Alpha -> expand to RGBA
        arr = np.concatenate([np.repeat(arr[:, :, :1], 3, axis=2), arr[:, :, 1:2]], axis=2)
    return arr, nonfinite_count


def _load_image_float_checked(path: Path, is_srgb_color: bool = False) -> tuple[np.ndarray, int]:
    """Load image into float32 [0..1] (HxWxC) and return `(arr, nonfinite_texel_count)`."""
    with Image.open(path) as img:
        arr, nonfinite_count = _pil_to_float_array(img)

    if is_srgb_color:
        arr = arr.copy()
        if arr.shape[2] >= 3:
            arr[:, :, :3] = srgb_to_linear(arr[:, :, :3])
        else:
            arr[:, :, :1] = srgb_to_linear(arr[:, :, :1])
    return arr, nonfinite_count


def load_image_float(path: Path, is_srgb_color: bool = False) -> np.ndarray:
    """
    Load 8-bit, 16-bit, or float32 image into float32 numpy array in [0..1] (shape HxWxC, C in {1,3,4}).
    If `is_srgb_color` is True, converts sRGB display values into scene-linear reflectance.
    """
    arr, _ = _load_image_float_checked(path, is_srgb_color=is_srgb_color)
    return arr


def _open_pil_rgba_u8(path: Path) -> Image.Image:
    """
    Open an image as 8-bit RGBA, properly scaling `I;16`/`I;16B`/`I;16L`/`I`/`F` modes to `[0..255]`
    uint8 before RGBA conversion instead of letting Pillow clamp values >= 255 to 255.
    """
    with Image.open(path) as img:
        mode = img.mode
        if mode.startswith("I") or mode == "F":
            arr, _ = _pil_to_float_array(img)
            u8 = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            if u8.shape[2] == 1:
                g = u8[:, :, 0]
                rgba_u8 = np.stack([g, g, g, np.full_like(g, 255)], axis=2)
            elif u8.shape[2] == 3:
                rgba_u8 = np.concatenate([u8, np.full((*u8.shape[:2], 1), 255, dtype=np.uint8)], axis=2)
            else:
                rgba_u8 = u8[:, :, :4]
            return Image.fromarray(rgba_u8, mode="RGBA")
        if mode == "La":
            return img.convert("LA").convert("RGBA")
        if mode in ("CMYK", "YCbCr", "LAB", "HSV", "RGBX"):
            return img.convert("RGB").convert("RGBA")
        return img.convert("RGBA")


def discover_pbr_maps(
    folder: Path,
    material_filter: str | None = None,
    exclude_paths: set[Path] | None = None,
) -> dict[str, Path]:
    """
    Auto-classify exported PBR texture files inside `folder` by semantic usage.
    When `material_filter` is set, only files whose stem contains `material_filter` (case-insensitive)
    are considered (exact token/segment matches prioritized over substring matches).
    When `exclude_paths` is set, those resolved paths are skipped (e.g. an exported layer mask).
    """
    exts = {".png", ".tif", ".tiff", ".tga", ".bmp", ".webp", ".jpg", ".jpeg"}
    excluded = {p.resolve() for p in exclude_paths} if exclude_paths else set()
    files = sorted(
        [
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in exts and p.resolve() not in excluded
        ]
    )
    mf = (material_filter or "").strip().lower()
    if mf:
        exact_pat = re.compile(rf"(?:^|[_\-\s.]){re.escape(mf)}(?:$|[_\-\s.])")
        matched_files = [p for p in files if mf in p.stem.lower()]
        matched_files.sort(
            key=lambda p: (
                0 if exact_pat.search(p.stem.lower()) else 1,
                len(p.stem),
                p.name.lower(),
            )
        )
        files = matched_files
    found: dict[str, Path] = {}

    token_map: dict[str, str] = {
        "basecolor": "baseColor",
        "albedo": "baseColor",
        "diffuse": "baseColor",
        "bc": "baseColor",
        "col": "baseColor",
        "color": "baseColor",
        "colour": "baseColor",
        "normal": "normal",
        "normals": "normal",
        "norm": "normal",
        "nrm": "normal",
        "nor": "normal",
        "orm": "orm",
        "occlusionroughnessmetallic": "orm",
        "metallicroughness": "orm",
        "mr": "orm",
        "arm": "orm",
        "roughness": "roughness",
        "rough": "roughness",
        "rgh": "roughness",
        "metallic": "metallic",
        "metalness": "metallic",
        "metal": "metallic",
        "met": "metallic",
        "height": "height",
        "displacement": "height",
        "disp": "height",
        "hgt": "height",
        "ambientocclusion": "ambientOcclusion",
        "ao": "ambientOcclusion",
        "occlusion": "ambientOcclusion",
        "emissive": "emissive",
        "emission": "emissive",
        "emit": "emissive",
    }

    suffix_single_map: dict[str, str] = {
        "d": "baseColor",
        "c": "baseColor",
        "n": "normal",
        "r": "roughness",
        "m": "metallic",
        "h": "height",
    }

    fallback_substrings: list[tuple[str, str]] = [
        ("occlusionroughnessmetallic", "orm"),
        ("metallicroughness", "orm"),
        ("ambientocclusion", "ambientOcclusion"),
        ("ambient_occlusion", "ambientOcclusion"),
        ("basecolor", "baseColor"),
        ("base_color", "baseColor"),
        ("displacement", "height"),
        ("roughness", "roughness"),
        ("metalness", "metallic"),
        ("metallic", "metallic"),
        ("occlusion", "ambientOcclusion"),
        ("emissive", "emissive"),
        ("emission", "emissive"),
        ("diffuse", "baseColor"),
        ("albedo", "baseColor"),
        ("normal", "normal"),
        ("height", "height"),
    ]

    for f in files:
        stem = f.stem.lower()
        if stem.startswith("qa_") or stem.startswith("_tmp_"):
            continue

        tokens = [t for t in re.split(r"[_\-\s.]+", stem) if t]
        matched_key: str | None = None

        if tokens:
            # 1. Rightmost token (suffix) gets highest priority, including single-letter conventions (_N, _R, _M, _D, _C)
            last_tok = tokens[-1]
            if last_tok in token_map:
                matched_key = token_map[last_tok]
            elif last_tok in suffix_single_map:
                matched_key = suffix_single_map[last_tok]
            else:
                # 2. Scan remaining tokens right-to-left (suffix priority over prefix asset names like T_Metal_AO / T_Column_Normal)
                for tok in reversed(tokens[:-1]):
                    if tok in token_map:
                        matched_key = token_map[tok]
                        break

        if matched_key is None:
            # 3. Fallback for concatenated stems with no separators (pick rightmost unambiguous keyword)
            best_pos = -1
            best_len = 0
            for sub, key in fallback_substrings:
                pos = stem.rfind(sub)
                if pos > best_pos or (pos == best_pos and pos >= 0 and len(sub) > best_len):
                    best_pos = pos
                    best_len = len(sub)
                    matched_key = key

        if matched_key is not None and matched_key not in found:
            found[matched_key] = f
    return found


# ---------------------------------------------------------------------------
# Dataclasses for Structured JSON Reports
# ---------------------------------------------------------------------------
@dataclass
class ChannelOptics:
    usage: str
    file_name: str
    resolution: list[int]
    min_val: float
    max_val: float
    mean_val: float
    std_dev: float
    p05: float
    p95: float
    clipped_low_pct: float
    clipped_high_pct: float
    tile_wrap_seam_ratio: float
    macro_blotch_ratio: float


@dataclass
class MaterialOpticsReport:
    status: str
    mode: str
    input_dir: str
    channels: list[ChannelOptics] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contact_sheet_path: str = ""


@dataclass
class TextureOpticsReport:
    status: str
    mode: str
    input_dir: str
    mesh_path: str
    uv_coverage_pct: float
    uv_island_count: int
    min_island_gutter_px: float
    detected_normal_convention: str
    uv_seam_world_normal_median_deg: float
    uv_seam_world_normal_p90_deg: float
    matched_material: str = "ALL"
    mask_file: str = ""
    mask_active_coverage_pct: float = -1.0
    mask_mean_on_uv: float = -1.0
    active_uv_channels: list[ChannelOptics] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contact_sheet_path: str = ""


@dataclass
class DownsampleScaleMetric:
    size_px: int
    visible_pixel_count: int
    crisp_silhouette_ratio: float
    mushy_edge_fuzz_ratio: float
    enclosed_counter_holes: int
    internal_contrast_std: float


@dataclass
class VectorOpticsReport:
    status: str
    mode: str
    input_path: str
    resolution: list[int]
    has_alpha_background: bool
    ink_bbox_px: list[int]
    ink_fill_pct: float
    margins_ltrb_px: list[int]
    clipped_edges: list[str]
    visual_center_offset_pct: list[float]
    wcag_contrast_vs_dark_hud: float
    wcag_contrast_vs_light_map: float
    enclosed_counter_holes_full: int
    downsamples: list[DownsampleScaleMetric] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contact_sheet_path: str = ""


# ---------------------------------------------------------------------------
# Shared Channel Math (Tile Wrap Seam, Macro Blotch, Clipped Dynamic Range)
# ---------------------------------------------------------------------------
def compute_channel_optics(
    usage: str,
    file_name: str,
    scalar_img: np.ndarray,
    active_mask: np.ndarray | None = None,
    compute_tiling: bool = True,
    tile_x: bool = True,
    tile_y: bool = True,
) -> ChannelOptics:
    """Compute distribution, clipping, periodic wrap seam ratio, and 8x8 macro-blotch ratio."""
    h, w = scalar_img.shape[:2]
    vals = scalar_img[active_mask] if (active_mask is not None and np.any(active_mask)) else scalar_img.ravel()
    vals = vals.astype(np.float32)

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    v_mean = float(np.mean(vals))
    v_std = float(np.std(vals))
    p05, p95 = [float(x) for x in np.percentile(vals, [5.0, 95.0])]
    clip_lo = float(np.mean(vals <= 0.002) * 100.0)
    clip_hi = float(np.mean(vals >= 0.998) * 100.0)

    seam_ratio = 1.0
    blotch_ratio = 0.0
    if compute_tiling and (tile_x or tile_y) and w >= 16 and h >= 16:
        # Compare periodic wrap jump |col[0] - col[W-1]| and/or |row[0] - row[H-1]| to interior neighbor step
        ratios: list[float] = []
        if tile_x:
            wrap_x = float(np.mean(np.abs(scalar_img[:, 0] - scalar_img[:, -1])))
            inner_x = 0.5 * (
                float(np.mean(np.abs(scalar_img[:, 1] - scalar_img[:, 0])))
                + float(np.mean(np.abs(scalar_img[:, -1] - scalar_img[:, -2])))
            )
            # Add noise floor (0.003) so near-constant smooth channels don't divide by ~0
            ratios.append((wrap_x + 0.003) / (inner_x + 0.003))

        if tile_y:
            wrap_y = float(np.mean(np.abs(scalar_img[0, :] - scalar_img[-1, :])))
            inner_y = 0.5 * (
                float(np.mean(np.abs(scalar_img[1, :] - scalar_img[0, :])))
                + float(np.mean(np.abs(scalar_img[-1, :] - scalar_img[-2, :])))
            )
            ratios.append((wrap_y + 0.003) / (inner_y + 0.003))

        if ratios:
            seam_ratio = max(ratios)

        # 8x8 macro-block variance ratio (flags big single blotches that tile visibly)
        gh, gw = (h // 8) * 8, (w // 8) * 8
        cropped = scalar_img[:gh, :gw].reshape(8, gh // 8, 8, gw // 8)
        block_means = cropped.mean(axis=(1, 3))
        blotch_ratio = float(np.std(block_means)) / max(v_std, 0.015) if v_std > 0.012 else 0.0

    return ChannelOptics(
        usage=usage,
        file_name=file_name,
        resolution=[w, h],
        min_val=round(v_min, 4),
        max_val=round(v_max, 4),
        mean_val=round(v_mean, 4),
        std_dev=round(v_std, 4),
        p05=round(p05, 4),
        p95=round(p95, 4),
        clipped_low_pct=round(clip_lo, 2),
        clipped_high_pct=round(clip_hi, 2),
        tile_wrap_seam_ratio=round(seam_ratio, 3),
        macro_blotch_ratio=round(blotch_ratio, 3),
    )


# ---------------------------------------------------------------------------
# LENS 1: MaterialCraft Procedural PBR Inspector (`--mode material`)
# ---------------------------------------------------------------------------
def run_material_optics(
    in_dir: Path,
    out_dir: Path,
    material_filter: str = "",
    tile_x: bool = True,
    tile_y: bool = True,
) -> MaterialOpticsReport:
    maps = discover_pbr_maps(in_dir, material_filter=material_filter or None)
    rep = MaterialOpticsReport(status="PASS", mode="material", input_dir=str(in_dir))
    if not maps:
        rep.status = "FAIL"
        if material_filter.strip():
            rep.flags.append(f"NO_PBR_MAPS_MATCHING_MATERIAL ({material_filter.strip()} in {in_dir})")
        else:
            rep.flags.append(f"NO_PBR_MAPS_FOUND_IN_DIR ({in_dir})")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
        return rep

    bc_lin: np.ndarray | None = None
    rough_arr: np.ndarray | None = None
    metal_arr: np.ndarray | None = None
    norm_arr: np.ndarray | None = None
    height_arr: np.ndarray | None = None

    def _load_pbr(p: Path, is_srgb: bool = False) -> np.ndarray:
        arr, nonfin = _load_image_float_checked(p, is_srgb_color=is_srgb)
        if nonfin > 0:
            rep.warnings.append(f"NON_FINITE_FLOAT_TEXELS_SANITIZED ({p.name}: {nonfin} NaN/Inf texels replaced)")
        return arr

    if "baseColor" in maps:
        p = maps["baseColor"]
        rgba = _load_pbr(p, is_srgb=True)
        bc_lin = _ensure_rgb(rgba)
        lum = 0.2126 * bc_lin[:, :, 0] + 0.7152 * bc_lin[:, :, 1] + 0.0722 * bc_lin[:, :, 2]
        rep.channels.append(compute_channel_optics("baseColor", p.name, lum, compute_tiling=True, tile_x=tile_x, tile_y=tile_y))

    if "orm" in maps:
        p = maps["orm"]
        orm = _load_pbr(p, is_srgb=False)
        if orm.shape[2] >= 3:
            if "ambientOcclusion" not in maps:
                rep.channels.append(
                    compute_channel_optics("ambientOcclusion", f"{p.name}[R]", orm[:, :, 0], tile_x=tile_x, tile_y=tile_y)
                )
            if "roughness" not in maps:
                rough_arr = orm[:, :, 1]
                rep.channels.append(
                    compute_channel_optics("roughness", f"{p.name}[G]", rough_arr, tile_x=tile_x, tile_y=tile_y)
                )
            if "metallic" not in maps:
                metal_arr = orm[:, :, 2]
                rep.channels.append(
                    compute_channel_optics("metallic", f"{p.name}[B]", metal_arr, tile_x=tile_x, tile_y=tile_y)
                )
        else:
            rep.flags.append(
                f"INVALID_PACKED_ORM_CHANNEL_COUNT ({p.name} has {orm.shape[2]} channel(s); packed ORM requires 3 RGB channels)"
            )

    if "roughness" in maps:
        p = maps["roughness"]
        rough_arr = _load_pbr(p, is_srgb=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("roughness", p.name, rough_arr, tile_x=tile_x, tile_y=tile_y))

    if "metallic" in maps:
        p = maps["metallic"]
        metal_arr = _load_pbr(p, is_srgb=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("metallic", p.name, metal_arr, tile_x=tile_x, tile_y=tile_y))

    if "height" in maps:
        p = maps["height"]
        height_arr = _load_pbr(p, is_srgb=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("height", p.name, height_arr, tile_x=tile_x, tile_y=tile_y))

    if "ambientOcclusion" in maps:
        p = maps["ambientOcclusion"]
        ao_arr = _load_pbr(p, is_srgb=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("ambientOcclusion", p.name, ao_arr, tile_x=tile_x, tile_y=tile_y))

    if "normal" in maps:
        p = maps["normal"]
        n_raw = _ensure_rgb(_load_pbr(p, is_srgb=False))
        norm_arr = n_raw * 2.0 - 1.0
        n_mag = np.linalg.norm(norm_arr, axis=2)
        xy_tilt = np.hypot(norm_arr[:, :, 0], norm_arr[:, :, 1])
        ch_opt = compute_channel_optics("normal_tilt", p.name, xy_tilt, compute_tiling=True, tile_x=tile_x, tile_y=tile_y)
        # Check wrap seam directly on both nx and ny across enabled X and/or Y borders
        nh, nw = norm_arr.shape[:2]
        if (tile_x or tile_y) and nh >= 2 and nw >= 2:
            wrap_ratios = [ch_opt.tile_wrap_seam_ratio]
            for c_idx in (0, 1):
                if tile_x:
                    wx = float(np.mean(np.abs(norm_arr[:, 0, c_idx] - norm_arr[:, -1, c_idx])))
                    ix = 0.5 * (
                        float(np.mean(np.abs(norm_arr[:, 1, c_idx] - norm_arr[:, 0, c_idx])))
                        + float(np.mean(np.abs(norm_arr[:, -1, c_idx] - norm_arr[:, -2, c_idx])))
                    )
                    wrap_ratios.append((wx + 0.004) / (ix + 0.004))

                if tile_y:
                    wy = float(np.mean(np.abs(norm_arr[0, :, c_idx] - norm_arr[-1, :, c_idx])))
                    iy = 0.5 * (
                        float(np.mean(np.abs(norm_arr[1, :, c_idx] - norm_arr[0, :, c_idx])))
                        + float(np.mean(np.abs(norm_arr[-1, :, c_idx] - norm_arr[-2, :, c_idx])))
                    )
                    wrap_ratios.append((wy + 0.004) / (iy + 0.004))
            ch_opt.tile_wrap_seam_ratio = round(max(wrap_ratios), 3)
        rep.channels.append(ch_opt)
        bad_unit = float(np.mean((n_mag < 0.80) | (n_mag > 1.20)) * 100.0)
        if bad_unit > 2.0:
            rep.flags.append(f"INVALID_NON_UNIT_NORMALS ({bad_unit:.1f}% texels outside |N| in 0.8..1.2)")
        if ch_opt.std_dev < 0.010 and ch_opt.max_val < 0.025:
            rep.warnings.append("FLAT_BLANK_NORMAL_MAP (near-zero XY normal relief)")

    if len(rep.channels) == 0:
        rep.flags.append(
            f"NO_INSPECTABLE_PBR_CHANNELS (discovered {', '.join(sorted(maps.keys()))} in {in_dir}, but 0 auditable PBR channels)"
        )

    # Evaluate channel-level & cross-channel PBR rules
    for ch in rep.channels:
        if ch.tile_wrap_seam_ratio > 2.8:
            rep.flags.append(
                f"BROKEN_SEAMLESS_TILE_WRAP_{ch.usage.upper()} (border jump {ch.tile_wrap_seam_ratio:.2f}x interior gradient)"
            )
        elif ch.tile_wrap_seam_ratio > 2.0:
            rep.warnings.append(f"VISIBLE_TILE_SEAM_RISK_{ch.usage.upper()} (ratio {ch.tile_wrap_seam_ratio:.2f}x)")

        if ch.macro_blotch_ratio > 0.58 and ch.usage in ("baseColor", "roughness", "height"):
            rep.warnings.append(
                f"MACRO_TILING_BLOTCH_{ch.usage.upper()} (8x8 block variance ratio {ch.macro_blotch_ratio:.2f}; high repetition risk)"
            )

        if ch.usage == "roughness" and ch.std_dev < 0.020:
            rep.warnings.append(f"FLAT_UNIFORM_ROUGHNESS (std {ch.std_dev:.4f}; add micro-roughness variation)")
        if ch.usage == "height":
            if ch.std_dev < 0.012:
                rep.warnings.append(f"CRUSHED_FLAT_HEIGHT_MAP (std {ch.std_dev:.4f})")
            if (ch.clipped_low_pct + ch.clipped_high_pct) > 28.0:
                rep.warnings.append(
                    f"CLIPPED_HEIGHT_RANGE ({ch.clipped_low_pct + ch.clipped_high_pct:.1f}% texels pegged at 0 or 1)"
                )

    if bc_lin is not None:
        lum = 0.2126 * bc_lin[:, :, 0] + 0.7152 * bc_lin[:, :, 1] + 0.0722 * bc_lin[:, :, 2]
        if metal_arr is not None:
            if metal_arr.shape != lum.shape:
                metal_eval = np.array(
                    Image.fromarray(metal_arr.astype(np.float32), mode="F").resize(
                        (lum.shape[1], lum.shape[0]), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
            else:
                metal_eval = metal_arr
            diel_mask = metal_eval < 0.15
            raw_metal_mask = metal_eval > 0.85
            grey_metal_pct = float(np.mean((metal_eval >= 0.15) & (metal_eval <= 0.85)) * 100.0)
            if grey_metal_pct > 20.0:
                rep.warnings.append(
                    f"SEMIMETAL_GREY_ZONE ({grey_metal_pct:.1f}% texels have Metallic in 0.15..0.85; keep metallic masks crisp 0 or 1)"
                )
            if np.any(raw_metal_mask):
                metal_lum = float(np.mean(lum[raw_metal_mask]))
                if metal_lum < 0.40:
                    rep.flags.append(
                        f"DARK_RAW_METAL_BASECOLOR (Metallic>0.85 mean linear luminance {metal_lum:.3f} < 0.40; metals require bright F0 reflectance)"
                    )
        else:
            diel_mask = np.ones_like(lum, dtype=bool)

        if np.any(diel_mask):
            d_lum = lum[diel_mask]
            if float(np.mean(d_lum < 0.018)) > 0.30:
                rep.warnings.append("COAL_BLACK_DIELECTRIC_BASECOLOR (>30% texels < 0.018 linear reflectance)")
            if float(np.mean(d_lum > 0.82)) > 0.20:
                rep.warnings.append("SNOW_WHITE_LUMEN_BLOWOUT_BASECOLOR (>20% dielectric texels > 0.82 linear)")

    rep.status = "FAIL" if rep.flags else ("WARN" if rep.warnings else "PASS")

    # Render 4-Panel Material Optics Strip (Panel 1: Half-Tile Offset Seam Crosshair; Panel 2: 3x3 Floor Repeat; Panel 3: Roughness; Panel 4: Normal/Height)
    panel_sz = 384
    banner_h = 54
    canvas = Image.new("RGB", (panel_sz * 4, banner_h + panel_sz), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    bc_srgb = (
        (np.clip(linear_to_srgb(bc_lin), 0.0, 1.0) * 255.0).astype(np.uint8)
        if bc_lin is not None
        else np.full((panel_sz, panel_sz, 3), 128, dtype=np.uint8)
    )
    src_img = Image.fromarray(bc_srgb).resize((panel_sz, panel_sz), Image.Resampling.BILINEAR)
    src_np = np.array(src_img)

    # Panel 1: Roll along enabled tiling axes so wrap seams intersect dead-center
    shift_y = panel_sz // 2 if tile_y else 0
    shift_x = panel_sz // 2 if tile_x else 0
    shifted = np.roll(np.roll(src_np, shift_y, axis=0), shift_x, axis=1)
    p1 = Image.fromarray(shifted)
    d1 = ImageDraw.Draw(p1)
    mid = panel_sz // 2
    # Draw edge-tick markers pointing at the enabled wrap seam axes without covering the center pixels
    ticks: list[tuple[int, int, int, int]] = []
    if tile_y:
        ticks.extend([(0, mid, 26, mid), (panel_sz - 26, mid, panel_sz, mid)])
    if tile_x:
        ticks.extend([(mid, 0, mid, 26), (mid, panel_sz - 26, mid, panel_sz)])
    for seg in ticks:
        d1.line(seg, fill=(250, 90, 90), width=2)
    d1.text((10, 8), "WRAP SEAM CROSSHAIR (SHIFTED 50%)", fill=(240, 244, 250))
    canvas.paste(p1, (0, banner_h))

    # Panel 2: 3x3 Tiled Macro-Repetition Floor Preview
    sub_sz = panel_sz // 3
    small_tile = src_img.resize((sub_sz, sub_sz), Image.Resampling.BOX)
    p2 = Image.new("RGB", (panel_sz, panel_sz), (24, 24, 24))
    for ty in range(3):
        for tx in range(3):
            p2.paste(small_tile, (tx * sub_sz, ty * sub_sz))
    ImageDraw.Draw(p2).text((10, 8), "3X3 MACRO TILING CHECK", fill=(240, 244, 250))
    canvas.paste(p2, (panel_sz, banner_h))

    # Panel 3: Roughness (with clipped 0=blue / 1=red overlay)
    if rough_arr is not None:
        r_u8 = (np.clip(rough_arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        r_rgb = np.stack([r_u8, r_u8, r_u8], axis=2)
        p3 = Image.fromarray(r_rgb).resize((panel_sz, panel_sz), Image.Resampling.BILINEAR)
    else:
        p3 = Image.new("RGB", (panel_sz, panel_sz), (45, 48, 54))
    ImageDraw.Draw(p3).text((10, 8), "ROUGHNESS DISTRIBUTION", fill=(240, 244, 250))
    canvas.paste(p3, (panel_sz * 2, banner_h))

    # Panel 4: Normal Map (or Height Map)
    if norm_arr is not None:
        n_u8 = (np.clip(norm_arr * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        p4 = Image.fromarray(n_u8).resize((panel_sz, panel_sz), Image.Resampling.BILINEAR)
        p4_lbl = "TANGENT NORMAL MAP"
    elif height_arr is not None:
        h_u8 = (np.clip(height_arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        p4 = Image.fromarray(np.stack([h_u8, h_u8, h_u8], axis=2)).resize((panel_sz, panel_sz), Image.Resampling.BILINEAR)
        p4_lbl = "HEIGHT / DISPLACEMENT"
    else:
        p4 = Image.new("RGB", (panel_sz, panel_sz), (45, 48, 54))
        p4_lbl = "NO NORMAL/HEIGHT"
    ImageDraw.Draw(p4).text((10, 8), p4_lbl, fill=(240, 244, 250))
    canvas.paste(p4, (panel_sz * 3, banner_h))

    st_col = (60, 230, 110) if rep.status == "PASS" else ((245, 195, 55) if rep.status == "WARN" else (245, 80, 80))
    max_seam = max((c.tile_wrap_seam_ratio for c in rep.channels), default=1.0)
    draw.text(
        (14, 8),
        f"MATERIALCRAFT OPTICS: {rep.status} | CHANNELS: {len(rep.channels)} | MAX WRAP SEAM RATIO: {max_seam:.2f}X",
        fill=st_col,
    )
    draw.text(
        (14, 28),
        f"FLAGS: {len(rep.flags)} ({'; '.join(rep.flags[:2]) or 'NONE'}) | WARNINGS: {len(rep.warnings)}",
        fill=(210, 218, 228),
    )

    out_png = out_dir / "qa_material_optics_strip.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    rep.contact_sheet_path = str(out_png)
    (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# LENS 2: TextureCraft 3D UV-Island, Seam-Normal & Mask Inspector (`--mode texture`)
# ---------------------------------------------------------------------------
_BLENDER_UV_EXTRACT_EXPR = r"""
import sys, json, bpy, bmesh, numpy as np
argv = sys.argv[sys.argv.index('--') + 1:]
mesh_path, out_npz = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
ext = mesh_path.lower().rsplit('.', 1)[-1]
if ext in ('glb', 'gltf'): bpy.ops.import_scene.gltf(filepath=mesh_path)
elif ext == 'fbx': bpy.ops.import_scene.fbx(filepath=mesh_path)
elif ext == 'obj': bpy.ops.wm.obj_import(filepath=mesh_path)
else: bpy.ops.wm.open_mainfile(filepath=mesh_path)

deps = bpy.context.evaluated_depsgraph_get()
uv_tris = []
pos_tris = []
norm_tris = []
mat_idx_tris = []
mat_names = []
mat_to_idx = {}
for obj in bpy.context.scene.objects:
    if obj.type != 'MESH' or obj.hide_get(): continue
    eo = obj.evaluated_get(deps)
    me = eo.to_mesh()
    if not me or not me.uv_layers.active:
        if me: eo.to_mesh_clear()
        continue
    me.calc_loop_triangles()
    uvd = me.uv_layers.active.data
    mw = eo.matrix_world
    mn = mw.to_3x3().inverted_safe().transposed()
    slot_names = [m.name if m else '' for m in me.materials]
    for tri in me.loop_triangles:
        mname = slot_names[tri.material_index] if 0 <= tri.material_index < len(slot_names) else ''
        if mname not in mat_to_idx:
            mat_to_idx[mname] = len(mat_names)
            mat_names.append(mname)
        p = [list(mw @ me.vertices[v].co) for v in tri.vertices]
        u = [list(uvd[l].uv) for l in tri.loops]
        n = list((mn @ tri.normal).normalized())
        pos_tris.append(p)
        uv_tris.append(u)
        norm_tris.append(n)
        mat_idx_tris.append(mat_to_idx[mname])
    eo.to_mesh_clear()

np.savez_compressed(
    out_npz,
    pos=np.array(pos_tris, dtype=np.float32).reshape(-1, 3, 3),
    uv=np.array(uv_tris, dtype=np.float32).reshape(-1, 3, 2),
    nrm=np.array(norm_tris, dtype=np.float32).reshape(-1, 3),
    mat_idx=np.array(mat_idx_tris, dtype=np.int32),
    mat_names=np.array(mat_names),
)
"""


def _extract_mesh_uv_and_3d_tris(
    mesh_path: Path,
    material_filter: str = "",
    map_filenames: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    candidates = [
        os.environ.get("BLENDER_EXE", ""),
        r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    ]
    blender_exe = next((p for p in candidates if p and os.path.isfile(p)), None)
    if not blender_exe:
        raise RuntimeError("Blender 5.3 not found for 3D UV seam extraction. Set BLENDER_EXE.")

    with tempfile.TemporaryDirectory() as td:
        npz_path = Path(td) / "uv_data.npz"
        script_file = Path(td) / "extract_uv.py"
        script_file.write_text(_BLENDER_UV_EXTRACT_EXPR, encoding="utf-8")
        proc = subprocess.run(
            [
                blender_exe,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script_file),
                "--",
                str(mesh_path),
                str(npz_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(f"Blender UV extraction failed (rc={proc.returncode}) for {mesh_path}:\n{err_tail}")
        if not npz_path.is_file():
            err_tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(f"Blender UV extraction produced no output for {mesh_path}:\n{err_tail}")
        with np.load(npz_path) as data:
            pos = data["pos"].copy()
            uv = data["uv"].copy()
            nrm = data["nrm"].copy()
            mat_idx = data["mat_idx"].copy()
            mat_names = [str(x) for x in data["mat_names"].tolist()]

    explicit_mat = material_filter.strip()
    chosen_mat = explicit_mat
    # Auto-detect TextureCraft per-Texture-Set export (`<mesh>_<MaterialName>_<Channel>.png`) on multi-material meshes
    if not chosen_mat and len(mat_names) > 1 and map_filenames:
        joined_files = " ".join(f.lower() for f in map_filenames)
        matches = [m for m in mat_names if m and m.lower() in joined_files]
        if len(matches) == 1:
            chosen_mat = matches[0]

    if chosen_mat:
        chosen_lower = chosen_mat.lower()
        # Prioritize exact case-insensitive slot match before falling back to substring match
        exact_ids = [i for i, m in enumerate(mat_names) if m.lower() == chosen_lower]
        target_ids = exact_ids if exact_ids else [i for i, m in enumerate(mat_names) if chosen_lower in m.lower()]
        if target_ids:
            keep = np.isin(mat_idx, target_ids)
            if np.any(keep):
                return pos[keep], uv[keep], nrm[keep], mat_names[target_ids[0]]
        if explicit_mat:
            raise ValueError(
                f"Material filter '{explicit_mat}' matched no material slots in {mesh_path.name} (available: {mat_names})"
            )

    return pos, uv, nrm, "ALL"


def _wrap_uv_preserving_one(x: float) -> float:
    """Wrap UV coordinate into [0.0, 1.0], keeping exact positive integer boundaries (e.g. 1.0) at 1.0 instead of 0.0."""
    xf = float(x)
    if not math.isfinite(xf):
        return 0.0
    if xf > 0.0 and xf % 1.0 == 0.0:
        return 1.0
    return xf % 1.0


def _rasterize_uv_mask(uv_tris: np.ndarray, res: int = 512) -> np.ndarray:
    img = Image.new("L", (res, res), 0)
    draw = ImageDraw.Draw(img)
    scale = float(res - 1)
    for tri in uv_tris:
        if not np.all(np.isfinite(tri)):
            continue
        us = [float(p[0]) for p in tri]
        vs = [float(p[1]) for p in tri]
        min_u, min_v = min(us), min(vs)
        fu = math.floor(min_u)
        fv = math.floor(min_v)
        su = [u - fu for u in us]
        sv = [v - fv for v in vs]
        # Shift each triangle by floor(min_u)/floor(min_v) so [0,1]x[0,1] triangles never modulo-tear across edges,
        # while multi-tile or 0-anchored spanning triangles (e.g. [0.0, 1.5] or [0.2, 3.4]) wrap into [0,1] across tiles
        u_shifts = tuple(range(0, -min(8, math.ceil(max(su))), -1)) if max(su) > 1.0 else (0,)
        v_shifts = tuple(range(0, -min(8, math.ceil(max(sv))), -1)) if max(sv) > 1.0 else (0,)
        for du in u_shifts:
            for dv in v_shifts:
                # Image Y=0 is top; glTF/Blender UV V=0 is bottom -> flip V (`1.0 - v`)
                pts = [((u + du) * scale, (1.0 - (v + dv)) * scale) for u, v in zip(su, sv)]
                draw.polygon(pts, fill=255)
    return np.array(img) > 127


def _compute_uv_seam_world_normal_jumps(
    pos_tris: np.ndarray,
    uv_tris: np.ndarray,
    nrm_tris: np.ndarray,
    normal_img_raw: np.ndarray,
) -> tuple[str, float, float, list[tuple[tuple[float, float], tuple[float, float], float]]]:
    """
    Match 3D-welded edges split across UV seams, reconstruct tangent frames (T, B, N) on both
    triangles, and compare world-space normals under both OpenGL (+Y) and DirectX (-Y) conventions.
    """
    if pos_tris is None or len(pos_tris) == 0 or uv_tris is None or len(uv_tris) == 0:
        return "Neutral (no mesh triangles)", 0.0, 0.0, []
    normal_img_raw = _ensure_rgb(normal_img_raw)
    h, w = normal_img_raw.shape[:2]
    # Quantize 3D vertex positions to 0.2 mm grid to find shared 3D edges across UV splits
    q_pos = np.round(pos_tris * 5000.0).astype(np.int64)
    edge_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], list[tuple[int, int, int]]] = {}

    for t_idx in range(len(pos_tris)):
        for e_i in range(3):
            i0, i1 = e_i, (e_i + 1) % 3
            k0 = tuple(q_pos[t_idx, i0].tolist())
            k1 = tuple(q_pos[t_idx, i1].tolist())
            key = (k0, k1) if k0 <= k1 else (k1, k0)
            edge_map.setdefault(key, []).append((t_idx, i0, i1))

    # Precompute per-triangle tangent basis (T, B, N)
    p0, p1, p2 = pos_tris[:, 0], pos_tris[:, 1], pos_tris[:, 2]
    u0, u1, u2 = uv_tris[:, 0], uv_tris[:, 1], uv_tris[:, 2]
    dp1 = p1 - p0
    dp2 = p2 - p0
    du1 = u1 - u0
    du2 = u2 - u0
    det = du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]
    valid_det = np.abs(det) > 1e-8
    inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)

    T = (dp1 * du2[:, 1:2] - dp2 * du1[:, 1:2]) * inv_det[:, None]
    B_gl = (dp2 * du1[:, 0:1] - dp1 * du2[:, 0:1]) * inv_det[:, None]
    N = nrm_tris

    t_norm = np.linalg.norm(T, axis=1, keepdims=True)
    b_norm = np.linalg.norm(B_gl, axis=1, keepdims=True)
    T = np.divide(T, np.maximum(t_norm, 1e-6))
    B_gl = np.divide(B_gl, np.maximum(b_norm, 1e-6))

    angles_gl: list[float] = []
    angles_dx: list[float] = []
    raw_seams: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]] = []

    for entries in edge_map.values():
        if len(entries) != 2:
            continue
        (ta, ia0, ia1), (tb, ib0, ib1) = entries
        if not (valid_det[ta] and valid_det[tb]):
            continue
        uva_mid = 0.5 * (uv_tris[ta, ia0] + uv_tris[ta, ia1])
        uvb_mid = 0.5 * (uv_tris[tb, ib0] + uv_tris[tb, ib1])
        # Only inspect true UV-split seam edges (different UV locations!)
        if float(np.linalg.norm(uva_mid - uvb_mid)) < 0.012:
            continue
        # Only inspect smooth/continuous 3D surfaces (not 90-deg hard geometric corners where normals differ intentionally)
        geom_dot = float(np.dot(N[ta], N[tb]))
        if geom_dot < 0.85:
            continue

        # Construct unfolded geodesic Darboux edge frames (e_hat, s_a, N_a) and (e_hat, s_b, N_b) along the shared 3D edge
        # so polygon faceting angle between low-poly smooth triangles adds 0.0 deg baseline error while true tangent-map
        # discontinuities and +Y/-Y handedness flips across rotated UV islands measure their exact angular mismatch.
        e_vec = pos_tris[ta, ia1] - pos_tris[ta, ia0]
        e_len = float(np.linalg.norm(e_vec))
        if e_len < 1e-6:
            continue
        e_hat = e_vec / e_len
        sa = np.cross(N[ta], e_hat)
        sb = np.cross(N[tb], e_hat)
        sa_len = float(np.linalg.norm(sa))
        sb_len = float(np.linalg.norm(sb))
        if sa_len < 1e-6 or sb_len < 1e-6:
            continue
        sa /= sa_len
        sb /= sb_len

        ta_edge = np.array([float(np.dot(T[ta], e_hat)), float(np.dot(T[ta], sa)), 0.0], dtype=np.float64)
        ba_edge = np.array([float(np.dot(B_gl[ta], e_hat)), float(np.dot(B_gl[ta], sa)), 0.0], dtype=np.float64)
        tb_edge = np.array([float(np.dot(T[tb], e_hat)), float(np.dot(T[tb], sb)), 0.0], dtype=np.float64)
        bb_edge = np.array([float(np.dot(B_gl[tb], e_hat)), float(np.dot(B_gl[tb], sb)), 0.0], dtype=np.float64)
        n_edge = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def _sample_ts(uv_pt: np.ndarray) -> np.ndarray:
            u = _wrap_uv_preserving_one(float(uv_pt[0]))
            v = _wrap_uv_preserving_one(float(uv_pt[1]))
            px = min(w - 1, max(0, int(round(u * (w - 1)))))
            py = min(h - 1, max(0, int(round((1.0 - v) * (h - 1)))))
            return (normal_img_raw[py, px, :3] * 2.0 - 1.0).astype(np.float64)

        ts_a = _sample_ts(uva_mid)
        ts_b = _sample_ts(uvb_mid)

        for sign_y, bucket in ((+1.0, angles_gl), (-1.0, angles_dx)):
            wa = ta_edge * ts_a[0] + (ba_edge * sign_y) * ts_a[1] + n_edge * ts_a[2]
            wb = tb_edge * ts_b[0] + (bb_edge * sign_y) * ts_b[1] + n_edge * ts_b[2]
            wa /= max(float(np.linalg.norm(wa)), 1e-6)
            wb /= max(float(np.linalg.norm(wb)), 1e-6)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(wa, wb))))))
            bucket.append(ang)

        raw_seams.append((
            (_wrap_uv_preserving_one(float(uv_tris[ta, ia0, 0])), 1.0 - _wrap_uv_preserving_one(float(uv_tris[ta, ia0, 1]))),
            (_wrap_uv_preserving_one(float(uv_tris[ta, ia1, 0])), 1.0 - _wrap_uv_preserving_one(float(uv_tris[ta, ia1, 1]))),
            (_wrap_uv_preserving_one(float(uv_tris[tb, ib0, 0])), 1.0 - _wrap_uv_preserving_one(float(uv_tris[tb, ib0, 1]))),
            (_wrap_uv_preserving_one(float(uv_tris[tb, ib1, 0])), 1.0 - _wrap_uv_preserving_one(float(uv_tris[tb, ib1, 1]))),
        ))

    if not angles_gl:
        return "Neutral (no split smooth UV seams)", 0.0, 0.0, []

    med_gl = float(np.median(angles_gl))
    med_dx = float(np.median(angles_dx))
    if med_dx + 1.5 < med_gl:
        conv = "DirectX (-Y)"
        chosen = angles_dx
    elif med_gl + 1.5 < med_dx:
        conv = "OpenGL (+Y)"
        chosen = angles_gl
    else:
        conv = "Symmetric / Neutral"
        chosen = angles_gl

    seam_segments: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    for idx, (pa0, pa1, pb0, pb1) in enumerate(raw_seams):
        ang = chosen[idx]
        seam_segments.append((pa0, pa1, ang))
        seam_segments.append((pb0, pb1, ang))

    return conv, round(float(np.median(chosen)), 2), round(float(np.percentile(chosen, 90.0)), 2), seam_segments


def run_texture_optics(
    in_dir: Path,
    mesh_path: Path,
    out_dir: Path,
    mask_path: Path | None = None,
    material_filter: str = "",
) -> TextureOpticsReport:
    exclude_paths = {mask_path.resolve()} if mask_path is not None else None
    maps = discover_pbr_maps(in_dir, material_filter=material_filter or None, exclude_paths=exclude_paths)
    if not maps:
        flag_msg = (
            f"NO_PBR_MAPS_MATCHING_MATERIAL ({material_filter.strip()} in {in_dir})"
            if material_filter.strip()
            else f"NO_PBR_MAPS_FOUND_IN_DIR ({in_dir})"
        )
        rep = TextureOpticsReport(
            status="FAIL",
            mode="texture",
            input_dir=str(in_dir),
            mesh_path=str(mesh_path),
            uv_coverage_pct=0.0,
            uv_island_count=0,
            min_island_gutter_px=0.0,
            detected_normal_convention="No PBR Maps",
            uv_seam_world_normal_median_deg=0.0,
            uv_seam_world_normal_p90_deg=0.0,
            matched_material=material_filter.strip() or "NONE",
            flags=[flag_msg],
        )
        if mask_path is not None and not mask_path.is_file():
            rep.mask_file = mask_path.name
            rep.flags.append(f"MISSING_LAYER_MASK_FILE ({mask_path})")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
        return rep

    pos_tris, uv_tris, nrm_tris, matched_mat = _extract_mesh_uv_and_3d_tris(
        mesh_path,
        material_filter=material_filter,
        map_filenames=[p.name for p in maps.values()],
    )

    # Determine working map resolution from first texture (default 1024)
    first_map = next(iter(maps.values()), None)
    if first_map is not None:
        with Image.open(first_map) as im:
            tex_w, tex_h = im.size
    else:
        tex_w, tex_h = 1024, 1024

    eval_res = min(1024, max(256, max(tex_w, tex_h)))
    uv_mask = _rasterize_uv_mask(uv_tris, res=eval_res)
    uv_cov_pct = float(np.mean(uv_mask) * 100.0)

    # Connected UV islands & inter-island minimum gutter distance (scaled to actual texture resolution!)
    labeled, num_islands = ndimage.label(uv_mask)
    min_gutter_px = float(min(tex_w, tex_h))
    if num_islands >= 2:
        # Nearest island label & distance from background pixels; along Voronoi boundaries between two different
        # islands i != j, total island-to-island gap is the sum of distances across the boundary (including 1-px gutters).
        dists, nearest_idx = ndimage.distance_transform_edt(~uv_mask, return_indices=True)
        nearest_lbl = labeled[nearest_idx[0], nearest_idx[1]]
        # Boundary pixel pairs where at least one pixel is gutter (~uv_mask) and neighbors belong to different islands
        diff_x = (nearest_lbl[:, :-1] != nearest_lbl[:, 1:]) & ((~uv_mask[:, :-1]) | (~uv_mask[:, 1:]))
        diff_y = (nearest_lbl[:-1, :] != nearest_lbl[1:, :]) & ((~uv_mask[:-1, :]) | (~uv_mask[1:, :]))
        ridge_dists_px: list[float] = []
        if np.any(diff_x):
            ridge_dists_px.append(
                float(np.min(dists[:, :-1][diff_x] + dists[:, 1:][diff_x])) * (tex_w / eval_res)
            )
        if np.any(diff_y):
            ridge_dists_px.append(
                float(np.min(dists[:-1, :][diff_y] + dists[1:, :][diff_y])) * (tex_h / eval_res)
            )
        if ridge_dists_px:
            min_gutter_px = min(ridge_dists_px)
    elif num_islands <= 1:
        min_gutter_px = float(min(tex_w, tex_h))

    conv, seam_med, seam_p90, seam_segs = ("No Normal Map", 0.0, 0.0, [])
    norm_raw: np.ndarray | None = None
    nonfinite_warns: list[str] = []
    if "normal" in maps:
        n_arr, n_nf = _load_image_float_checked(maps["normal"], is_srgb_color=False)
        if n_nf > 0:
            nonfinite_warns.append(f"NON_FINITE_FLOAT_TEXELS_SANITIZED ({maps['normal'].name}: {n_nf} NaN/Inf texels replaced)")
        norm_raw = _ensure_rgb(n_arr)
        conv, seam_med, seam_p90, seam_segs = _compute_uv_seam_world_normal_jumps(pos_tris, uv_tris, nrm_tris, norm_raw)

    rep = TextureOpticsReport(
        status="PASS",
        mode="texture",
        input_dir=str(in_dir),
        mesh_path=str(mesh_path),
        uv_coverage_pct=round(uv_cov_pct, 2),
        uv_island_count=int(num_islands),
        min_island_gutter_px=round(min_gutter_px, 2),
        detected_normal_convention=conv,
        uv_seam_world_normal_median_deg=seam_med,
        uv_seam_world_normal_p90_deg=seam_p90,
        matched_material=matched_mat,
        warnings=nonfinite_warns,
    )

    if len(uv_tris) == 0:
        rep.flags.append(f"NO_ACTIVE_UV_TRIANGLES ({mesh_path.name} has 0 UV-mapped triangles)")

    # Evaluate active-UV channels strictly inside `uv_mask`
    def _resize_to_eval(arr_2d: np.ndarray) -> np.ndarray:
        if arr_2d.shape == (eval_res, eval_res):
            return arr_2d
        pil_f = Image.fromarray(arr_2d.astype(np.float32), mode="F").resize((eval_res, eval_res), Image.Resampling.BILINEAR)
        return np.array(pil_f, dtype=np.float32)

    def _load_tex(p: Path, is_srgb: bool = False) -> np.ndarray:
        arr, nf = _load_image_float_checked(p, is_srgb_color=is_srgb)
        if nf > 0:
            rep.warnings.append(f"NON_FINITE_FLOAT_TEXELS_SANITIZED ({p.name}: {nf} NaN/Inf texels replaced)")
        return arr

    bc_eval: np.ndarray | None = None
    rough_eval: np.ndarray | None = None
    if "baseColor" in maps:
        bc_full = _ensure_rgb(_load_tex(maps["baseColor"], is_srgb=True))
        lum = 0.2126 * bc_full[:, :, 0] + 0.7152 * bc_full[:, :, 1] + 0.0722 * bc_full[:, :, 2]
        lum_ev = _resize_to_eval(lum)
        rep.active_uv_channels.append(compute_channel_optics("baseColor_on_uv", maps["baseColor"].name, lum_ev, uv_mask, False))
        bc_srgb_u8 = (np.clip(linear_to_srgb(bc_full), 0.0, 1.0) * 255.0).astype(np.uint8)
        bc_eval = np.array(Image.fromarray(bc_srgb_u8).resize((eval_res, eval_res), Image.Resampling.BILINEAR))

    if "roughness" in maps:
        r_ev = _resize_to_eval(_load_tex(maps["roughness"], False)[:, :, 0])
        rough_eval = r_ev
        rep.active_uv_channels.append(compute_channel_optics("roughness_on_uv", maps["roughness"].name, r_ev, uv_mask, False))
    elif "orm" in maps:
        orm = _load_tex(maps["orm"], False)
        if orm.shape[2] >= 2:
            r_ev = _resize_to_eval(orm[:, :, 1])
            rough_eval = r_ev
            rep.active_uv_channels.append(compute_channel_optics("roughness_on_uv", f"{maps['orm'].name}[G]", r_ev, uv_mask, False))
        else:
            rep.flags.append(
                f"INVALID_PACKED_ORM_CHANNEL_COUNT ({maps['orm'].name} has {orm.shape[2]} channel(s); packed ORM requires >= 2 channels)"
            )

    # Optional exported smart-material / generator layer mask (`command_run mask.export`)
    mask_eval: np.ndarray | None = None
    if mask_path is not None:
        rep.mask_file = mask_path.name
        if not mask_path.is_file():
            rep.flags.append(f"MISSING_LAYER_MASK_FILE ({mask_path})")
        else:
            m_ev = _resize_to_eval(_load_tex(mask_path, False)[:, :, 0])
            mask_eval = m_ev
            on_uv = m_ev[uv_mask] if np.any(uv_mask) else m_ev.ravel()
            rep.mask_active_coverage_pct = round(float(np.mean(on_uv > 0.05) * 100.0), 2)
            rep.mask_mean_on_uv = round(float(np.mean(on_uv)), 4)
            if rep.mask_active_coverage_pct < 0.25:
                rep.flags.append(f"DEAD_EMPTY_LAYER_MASK ({mask_path.name} covers {rep.mask_active_coverage_pct:.2f}% of active UVs)")
            elif rep.mask_active_coverage_pct > 88.0:
                rep.warnings.append(f"FLOODED_LAYER_MASK ({mask_path.name} covers {rep.mask_active_coverage_pct:.1f}% of active UVs)")

    # Rule evaluation
    if num_islands >= 2 and min_gutter_px < 4.0:
        rep.warnings.append(
            f"TIGHT_UV_ISLAND_GUTTER_MIP_BLEED_RISK (min inter-island gap {min_gutter_px:.1f} px < 4 px at {tex_w}px)"
        )
    if seam_p90 > 22.0:
        rep.flags.append(f"UV_SEAM_WORLD_NORMAL_DISCONTINUITY (p90 jump {seam_p90:.1f} deg across 3D UV seams)")
    elif seam_p90 > 12.0:
        rep.warnings.append(f"MODERATE_UV_SEAM_NORMAL_JUMP (p90 {seam_p90:.1f} deg)")
    if "OpenGL" in conv:
        rep.warnings.append("OPENGL_PLUS_Y_NORMAL_DETECTED (enable bFlipGreenChannel=True on UE 5.9 import or export DirectX)")

    for ch in rep.active_uv_channels:
        if ch.usage == "roughness_on_uv" and ch.std_dev < 0.020:
            rep.warnings.append(f"FLAT_ACTIVE_UV_ROUGHNESS (std {ch.std_dev:.4f} on 3D surface texels)")

    rep.status = "FAIL" if rep.flags else ("WARN" if rep.warnings else "PASS")

    # Render 4-Panel TextureCraft Optics Strip
    psz = 384
    bh = 54
    canvas = Image.new("RGB", (psz * 4, bh + psz), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    # Panel 1: Active UV Island Mask
    uv_vis = np.zeros((eval_res, eval_res, 3), dtype=np.uint8)
    uv_vis[:, :] = (28, 30, 36)
    uv_vis[uv_mask] = (78, 175, 235)
    p1 = Image.fromarray(uv_vis).resize((psz, psz), Image.Resampling.NEAREST)
    ImageDraw.Draw(p1).text((10, 8), f"UV ISLANDS ({rep.uv_coverage_pct:.1f}% COV, {rep.min_island_gutter_px:.1f}PX GAP)", fill=(245, 248, 252))
    canvas.paste(p1, (0, bh))

    # Panel 2: Active-UV BaseColor (dimming unused gutters so padded bleed doesn't confuse inspection)
    if bc_eval is not None:
        bc_vis = (bc_eval.astype(np.float32) * np.where(uv_mask[:, :, None], 1.0, 0.22)).astype(np.uint8)
        p2 = Image.fromarray(bc_vis).resize((psz, psz), Image.Resampling.BILINEAR)
    else:
        p2 = Image.new("RGB", (psz, psz), (40, 42, 48))
    ImageDraw.Draw(p2).text((10, 8), "ACTIVE-UV BASECOLOR", fill=(245, 248, 252))
    canvas.paste(p2, (psz, bh))

    # Panel 3: Layer Mask on UVs (if supplied) else Active-UV Roughness
    if mask_eval is not None:
        m_f = np.clip(mask_eval, 0.0, 1.0)
        # Active UV islands: vivid gold where mask=1, slate-blue where mask=0; Dead UV gutter: dimmed to 22%
        r_ch = np.where(uv_mask, 35.0 + 220.0 * m_f, 18.0 + 55.0 * m_f)
        g_ch = np.where(uv_mask, 55.0 + 150.0 * m_f, 20.0 + 42.0 * m_f)
        b_ch = np.where(uv_mask, 95.0 * (1.0 - 0.65 * m_f) + 35.0 * m_f, 24.0 + 15.0 * m_f)
        m_rgb = np.clip(np.stack([r_ch, g_ch, b_ch], axis=2), 0.0, 255.0).astype(np.uint8)
        p3 = Image.fromarray(m_rgb).resize((psz, psz), Image.Resampling.BILINEAR)
        p3_title = f"MASK ON UV ({rep.mask_active_coverage_pct:.1f}% ACTIVE)"
    elif rough_eval is not None:
        r_u8 = (np.clip(rough_eval, 0.0, 1.0) * 255.0).astype(np.uint8)
        r_rgb = (np.stack([r_u8, r_u8, r_u8], axis=2).astype(np.float32) * np.where(uv_mask[:, :, None], 1.0, 0.22)).astype(np.uint8)
        p3 = Image.fromarray(r_rgb).resize((psz, psz), Image.Resampling.BILINEAR)
        p3_title = "ACTIVE-UV ROUGHNESS"
    else:
        p3 = Image.new("RGB", (psz, psz), (40, 42, 48))
        p3_title = "NO MASK / ROUGHNESS"
    ImageDraw.Draw(p3).text((10, 8), p3_title, fill=(245, 248, 252))
    canvas.paste(p3, (psz * 2, bh))

    # Panel 4: Normal Map + Seam Jump Overlay
    if norm_raw is not None:
        n_u8 = (np.clip(norm_raw[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        p4 = Image.fromarray(n_u8).resize((psz, psz), Image.Resampling.BILINEAR)
        d4 = ImageDraw.Draw(p4)
        for p_a, p_b, ang in seam_segs:
            if ang > 14.0:
                col = (255, 55, 55) if ang > 24.0 else (250, 200, 50)
                d4.line((p_a[0] * psz, p_a[1] * psz, p_b[0] * psz, p_b[1] * psz), fill=col, width=2)
        d4.text((10, 8), f"NORMALS ({conv}, P90 SEAM {seam_p90:.1f} DEG)", fill=(245, 248, 252))
    else:
        p4 = Image.new("RGB", (psz, psz), (40, 42, 48))
        ImageDraw.Draw(p4).text((10, 8), "NO NORMAL MAP", fill=(245, 248, 252))
    canvas.paste(p4, (psz * 3, bh))

    st_col = (60, 230, 110) if rep.status == "PASS" else ((245, 195, 55) if rep.status == "WARN" else (245, 80, 80))
    draw.text(
        (14, 8),
        f"TEXTURECRAFT 3D UV OPTICS: {rep.status} | ISLANDS: {rep.uv_island_count} | SEAM P90: {seam_p90:.1f} DEG | {conv}",
        fill=st_col,
    )
    draw.text(
        (14, 28),
        f"FLAGS: {len(rep.flags)} ({'; '.join(rep.flags[:2]) or 'NONE'}) | WARNINGS: {len(rep.warnings)}",
        fill=(210, 218, 228),
    )

    out_png = out_dir / "qa_texture_optics_strip.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    rep.contact_sheet_path = str(out_png)
    (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# LENS 3: VectorCraft Multi-Scale HUD Icon, Pin & Badge Optics (`--mode vector`)
# ---------------------------------------------------------------------------
def _count_enclosed_counter_holes(ink_mask: np.ndarray) -> int:
    """Count background holes completely enclosed inside foreground ink (e.g. eye/keyhole cutouts)."""
    bg = ~ink_mask
    labeled_bg, n_comp = ndimage.label(bg)
    if n_comp == 0:
        return 0
    border_labels = (
        set(labeled_bg[0, :].tolist())
        | set(labeled_bg[-1, :].tolist())
        | set(labeled_bg[:, 0].tolist())
        | set(labeled_bg[:, -1].tolist())
    )
    border_labels.discard(0)
    min_hole_px = max(1, int(ink_mask.size * 0.0004))
    counts = np.bincount(labeled_bg.ravel())
    holes = 0
    for lbl in range(1, n_comp + 1):
        if lbl not in border_labels and int(counts[lbl]) >= min_hole_px:
            holes += 1
    return holes


def run_vector_optics(input_path: Path, out_dir: Path) -> VectorOpticsReport:
    rgba = load_image_float(input_path, is_srgb_color=False)
    h, w = rgba.shape[:2]
    if rgba.shape[2] == 4:
        alpha = rgba[:, :, 3]
        rgb_srgb = rgba[:, :, :3]
    else:
        alpha = np.ones((h, w), dtype=np.float32)
        rgb_srgb = _ensure_rgb(rgba)

    has_alpha_bg = bool(float(np.min(alpha)) < 0.50)
    if has_alpha_bg:
        ink_weight = alpha
        ink_mask = alpha > 0.06
    else:
        # Opaque artboard preview (e.g. white paper backdrop from render_preview): estimate bg from 4 corners
        corners = np.stack([rgb_srgb[0, 0], rgb_srgb[0, -1], rgb_srgb[-1, 0], rgb_srgb[-1, -1]], axis=0)
        bg_col = np.median(corners, axis=0)
        dist = np.linalg.norm(rgb_srgb - bg_col[None, None, :], axis=2)
        ink_weight = np.clip(dist / 0.25, 0.0, 1.0)
        ink_mask = dist > 0.045
        #Synthesize alpha from non-background mask so HUD dark/light backdrop previews work cleanly
        alpha = np.where(ink_mask, np.clip(dist * 3.0, 0.25, 1.0), 0.0).astype(np.float32)

    ys, xs = np.where(ink_mask)
    if len(xs) == 0:
        rep = VectorOpticsReport(
            status="FAIL",
            mode="vector",
            input_path=str(input_path),
            resolution=[w, h],
            has_alpha_background=has_alpha_bg,
            ink_bbox_px=[0, 0, 0, 0],
            ink_fill_pct=0.0,
            margins_ltrb_px=[w, h, w, h],
            clipped_edges=[],
            visual_center_offset_pct=[0.0, 0.0],
            wcag_contrast_vs_dark_hud=1.0,
            wcag_contrast_vs_light_map=1.0,
            enclosed_counter_holes_full=0,
            flags=["EMPTY_BLANK_ARTBOARD (0 foreground ink pixels detected)"],
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
        return rep

    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    margins = [min_x, min_y, (w - 1) - max_x, (h - 1) - max_y]
    edge_names = ["left", "top", "right", "bottom"]
    clipped = [name for name, m in zip(edge_names, margins) if m <= 1]

    # Visual center of mass vs artboard center
    w_sum = float(np.sum(ink_weight[ink_mask]))
    yy_grid, xx_grid = np.mgrid[0:h, 0:w]
    cx_mass = float(np.sum(xx_grid[ink_mask] * ink_weight[ink_mask])) / max(w_sum, 1e-6)
    cy_mass = float(np.sum(yy_grid[ink_mask] * ink_weight[ink_mask])) / max(w_sum, 1e-6)
    off_x_pct = ((cx_mass - (w - 1) * 0.5) / max(1.0, w)) * 100.0
    off_y_pct = ((cy_mass - (h - 1) * 0.5) / max(1.0, h)) * 100.0

    # WCAG relative luminance on alpha-composited ink pixels over Dark HUD & Light Map backdrops
    dark_bg_srgb = np.array([28.0 / 255.0, 31.0 / 255.0, 38.0 / 255.0], dtype=np.float32)
    light_bg_srgb = np.array([218.0 / 255.0, 208.0 / 255.0, 186.0 / 255.0], dtype=np.float32)
    a3 = alpha[:, :, None]
    comp_dark_srgb = np.clip(rgb_srgb * a3 + dark_bg_srgb[None, None, :] * (1.0 - a3), 0.0, 1.0)
    comp_light_srgb = np.clip(rgb_srgb * a3 + light_bg_srgb[None, None, :] * (1.0 - a3), 0.0, 1.0)
    comp_dark_lin = srgb_to_linear(comp_dark_srgb)
    comp_light_lin = srgb_to_linear(comp_light_srgb)
    lum_dark_map = 0.2126 * comp_dark_lin[:, :, 0] + 0.7152 * comp_dark_lin[:, :, 1] + 0.0722 * comp_dark_lin[:, :, 2]
    lum_light_map = 0.2126 * comp_light_lin[:, :, 0] + 0.7152 * comp_light_lin[:, :, 1] + 0.0722 * comp_light_lin[:, :, 2]

    sample_mask = (alpha > 0.45) if np.any(alpha > 0.45) else ink_mask
    fg_p75 = float(np.percentile(lum_dark_map[sample_mask], 75.0))
    fg_p25 = float(np.percentile(lum_light_map[sample_mask], 25.0))

    dark_bg_lin = srgb_to_linear(dark_bg_srgb)
    light_bg_lin = srgb_to_linear(light_bg_srgb)
    dark_hud_lum = float(0.2126 * dark_bg_lin[0] + 0.7152 * dark_bg_lin[1] + 0.0722 * dark_bg_lin[2])
    light_map_lum = float(0.2126 * light_bg_lin[0] + 0.7152 * light_bg_lin[1] + 0.0722 * light_bg_lin[2])
    wcag_dark = (max(fg_p75, dark_hud_lum) + 0.05) / (min(fg_p75, dark_hud_lum) + 0.05)
    wcag_light = (max(fg_p25, light_map_lum) + 0.05) / (min(fg_p25, light_map_lum) + 0.05)

    full_holes = _count_enclosed_counter_holes(alpha > 0.40)

    # Multi-scale GPU mip box-downsample survival (64px, 32px, 24px)
    # Note: Pillow 10+ RGBA.resize() natively premultiplies RGB by alpha during resampling and returns straight RGBA!
    straight_rgba = np.concatenate([rgb_srgb, alpha[:, :, None]], axis=2)
    pil_rgba = Image.fromarray((np.clip(straight_rgba, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA")

    down_metrics: list[DownsampleScaleMetric] = []
    down_pils: dict[int, Image.Image] = {}

    for sz in (64, 32, 24):
        d_img = pil_rgba.resize((sz, sz), Image.Resampling.BOX)
        down_pils[sz] = d_img
        d_arr = np.array(d_img).astype(np.float32) / 255.0
        da = d_arr[:, :, 3]
        vis = da > 0.10
        vis_cnt = int(np.sum(vis))
        crisp = float(np.sum(da >= 0.62)) / max(1, vis_cnt)
        fuzz = float(np.sum((da > 0.10) & (da < 0.50))) / max(1, vis_cnt)
        holes_sz = _count_enclosed_counter_holes(da >= 0.45)
        if vis_cnt > 0:
            vis_rgb = d_arr[vis, :3]
            c_std = float(np.std(0.299 * vis_rgb[:, 0] + 0.587 * vis_rgb[:, 1] + 0.114 * vis_rgb[:, 2]))
        else:
            c_std = 0.0
        down_metrics.append(
            DownsampleScaleMetric(
                size_px=sz,
                visible_pixel_count=vis_cnt,
                crisp_silhouette_ratio=round(crisp, 3),
                mushy_edge_fuzz_ratio=round(fuzz, 3),
                enclosed_counter_holes=holes_sz,
                internal_contrast_std=round(c_std, 4),
            )
        )

    rep = VectorOpticsReport(
        status="PASS",
        mode="vector",
        input_path=str(input_path),
        resolution=[w, h],
        has_alpha_background=has_alpha_bg,
        ink_bbox_px=[min_x, min_y, max_x, max_y],
        ink_fill_pct=round(float(np.mean(ink_mask) * 100.0), 2),
        margins_ltrb_px=margins,
        clipped_edges=clipped,
        visual_center_offset_pct=[round(off_x_pct, 2), round(off_y_pct, 2)],
        wcag_contrast_vs_dark_hud=round(wcag_dark, 2),
        wcag_contrast_vs_light_map=round(wcag_light, 2),
        enclosed_counter_holes_full=full_holes,
        downsamples=down_metrics,
    )

    if clipped:
        rep.flags.append(f"CLIPPED_AT_ARTBOARD_EDGE ({', '.join(clipped)} margin <= 1 px)")
    if max(abs(off_x_pct), abs(off_y_pct)) > 11.0:
        rep.warnings.append(
            f"OFF_CENTER_VISUAL_WEIGHT (center-of-mass offset X={off_x_pct:+.1f}%, Y={off_y_pct:+.1f}%)"
        )
    if wcag_dark < 2.6 and wcag_light < 2.6:
        rep.flags.append(f"LOW_WCAG_CONTRAST_BOTH_BACKDROPS (dark {wcag_dark:.2f}:1, light {wcag_light:.2f}:1)")
    else:
        if wcag_dark < 2.8:
            rep.warnings.append(f"LOW_CONTRAST_ON_DARK_HUD ({wcag_dark:.2f}:1 < 2.8:1; add light rim/stroke if used on dark HUD)")
        if wcag_light < 2.8:
            rep.warnings.append(f"LOW_CONTRAST_ON_LIGHT_MAP ({wcag_light:.2f}:1 < 2.8:1; add dark outline/shadow for parchment maps)")

    m24 = next((d for d in down_metrics if d.size_px == 24), None)
    if m24:
        if m24.crisp_silhouette_ratio < 0.24 or m24.visible_pixel_count < 16:
            rep.flags.append(
                f"ICON_COLLAPSES_AT_24PX_HUD_SCALE (crisp silhouette {m24.crisp_silhouette_ratio * 100:.0f}%; strokes too thin for minimap pin)"
            )
        elif m24.crisp_silhouette_ratio < 0.38:
            rep.warnings.append(
                f"SOFT_FUZZY_STROKES_AT_24PX (crisp ratio {m24.crisp_silhouette_ratio * 100:.0f}%; thicken primary strokes)"
            )
        if full_holes > 0 and m24.enclosed_counter_holes == 0:
            rep.warnings.append(
                f"COUNTER_HOLES_CLOSE_AT_24PX ({full_holes} interior cutouts at full-res blur shut to 0 at 24x24)"
            )

    rep.status = "FAIL" if rep.flags else ("WARN" if rep.warnings else "PASS")

    # Render 3-Panel VectorCraft HUD Multi-Scale Strip
    psz = 384
    bh = 54
    canvas = Image.new("RGB", (psz * 3, bh + psz), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    def _composite_rgba_over(rgba_img: Image.Image, bg_rgb: tuple[int, int, int]) -> Image.Image:
        arr = np.array(rgba_img).astype(np.float32) / 255.0
        a = arr[:, :, 3:4]
        bg = np.array(bg_rgb, dtype=np.float32)[None, None, :] / 255.0
        out = np.clip(arr[:, :, :3] * a + bg * (1.0 - a), 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8))

    # Panel 1: Full-Res Artboard + Ink BBox + Geometric vs Center-of-Mass Crosshairs
    p1_src = _composite_rgba_over(pil_rgba, (36, 40, 48)).resize((psz, psz), Image.Resampling.BILINEAR)
    d1 = ImageDraw.Draw(p1_src)
    sx, sy = psz / max(1, w), psz / max(1, h)
    box_col = (245, 75, 75) if clipped else (75, 225, 120)
    d1.rectangle((min_x * sx, min_y * sy, max_x * sx, max_y * sy), outline=box_col, width=2)
    # Artboard geometric center (grey +) vs visual center-of-mass (cyan X)
    gc = psz // 2
    d1.line((gc - 10, gc, gc + 10, gc), fill=(150, 155, 165), width=1)
    d1.line((gc, gc - 10, gc, gc + 10), fill=(150, 155, 165), width=1)
    mcx, mcy = int(cx_mass * sx), int(cy_mass * sy)
    d1.ellipse((mcx - 4, mcy - 4, mcx + 4, mcy + 4), outline=(70, 225, 250), width=2)
    d1.text((10, 8), "INK BOUNDS & CENTER OF MASS", fill=(240, 244, 250))
    canvas.paste(p1_src, (0, bh))

    # Panel 2 (Dark Game HUD) & Panel 3 (Light Map Parchment): 1:1 + 5x Pixel-Grid Magnification at 64, 32, 24px
    for p_idx, (bg_col, txt_col, title) in enumerate([
        ((28, 31, 38), (235, 240, 248), f"DARK HUD (WCAG {wcag_dark:.1f}:1)"),
        ((218, 208, 186), (32, 28, 24), f"LIGHT MAP / PARCHMENT (WCAG {wcag_light:.1f}:1)"),
    ]):
        panel = Image.new("RGB", (psz, psz), bg_col)
        dp = ImageDraw.Draw(panel)
        dp.text((10, 8), title, fill=txt_col)
        x_Positions = [22, 164, 276]
        for (sz, xp), dm in zip(zip((64, 32, 24), x_Positions), down_metrics):
            comp_small = _composite_rgba_over(down_pils[sz], bg_col)
            # 1:1 true screen scale row
            dp.text((xp, 44), f"{sz}PX 1:1", fill=txt_col)
            panel.paste(comp_small, (xp, 64))
            # Zoomed nearest-neighbor pixel-inspection block below
            zoom_sz = 112 if sz == 64 else (96 if sz == 32 else 96)
            zoomed = comp_small.resize((zoom_sz, zoom_sz), Image.Resampling.NEAREST)
            panel.paste(zoomed, (xp, 150))
            dp.rectangle((xp - 1, 149, xp + zoom_sz, 150 + zoom_sz), outline=(120, 125, 135), width=1)
            dp.text((xp, 272), f"CRISP: {dm.crisp_silhouette_ratio * 100:.0f}%", fill=txt_col)
            dp.text((xp, 290), f"HOLES: {dm.enclosed_counter_holes}", fill=txt_col)
        canvas.paste(panel, (psz * (p_idx + 1), bh))

    st_col = (60, 230, 110) if rep.status == "PASS" else ((245, 195, 55) if rep.status == "WARN" else (245, 80, 80))
    draw.text(
        (14, 8),
        f"VECTORCRAFT HUD OPTICS: {rep.status} | {w}X{h} | FILL: {rep.ink_fill_pct:.1f}% | HOLES: {full_holes} -> {m24.enclosed_counter_holes if m24 else 0}@24PX",
        fill=st_col,
    )
    draw.text(
        (14, 28),
        f"FLAGS: {len(rep.flags)} ({'; '.join(rep.flags[:2]) or 'NONE'}) | WARNINGS: {len(rep.warnings)}",
        fill=(210, 218, 228),
    )

    out_png = out_dir / "qa_vector_optics_strip.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    rep.contact_sheet_path = str(out_png)
    (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# 4. 2D Image Edit-Drift & Multiview Turnaround Data Optics
# ---------------------------------------------------------------------------
def _srgb_to_lab_d65(srgb: np.ndarray) -> np.ndarray:
    """Convert (..., 3) float32 sRGB [0..1] array to perceptual CIE L*a*b* (D65)."""
    lin = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xr, yr, zr = x / 0.95047, y / 1.00000, z / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    fx = np.where(xr > eps, np.cbrt(np.maximum(xr, 0.0)), (kap * xr + 16.0) / 116.0)
    fy = np.where(yr > eps, np.cbrt(np.maximum(yr, 0.0)), (kap * yr + 16.0) / 116.0)
    fz = np.where(zr > eps, np.cbrt(np.maximum(zr, 0.0)), (kap * zr + 16.0) / 116.0)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1).astype(np.float32)


def _load_2d_srgb_rgba(path: Path, max_dim: int = 1024) -> np.ndarray:
    pil = _open_pil_rgba_u8(path)
    w, h = pil.size
    if max(w, h) > max_dim:
        sc = max_dim / float(max(w, h))
        pil = pil.resize((max(32, int(round(w * sc))), max(32, int(round(h * sc)))), Image.Resampling.LANCZOS)
    return np.array(pil, dtype=np.float32) / 255.0


def _is_cut_out(rgba: np.ndarray) -> bool:
    """Whether the picture's transparency already separates the subject."""
    alpha = rgba[:, :, 3]
    return float(alpha.min()) < 0.15 and float(np.mean(alpha < 0.25)) > 0.03


def _segment_2d_subject_mask(rgba: np.ndarray) -> np.ndarray:
    """Segment subject foreground on either transparent RGBA cutouts or opaque studio cycloramas."""
    h, w, _ = rgba.shape
    alpha = rgba[:, :, 3]
    if _is_cut_out(rgba):
        fg = alpha >= 0.35
        cleaned = ndimage.binary_opening(fg, iterations=1)
        return cleaned if np.any(cleaned) else fg

    rgb = rgba[:, :, :3]
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    gx = ndimage.sobel(lum, axis=1) * 0.125
    gy = ndimage.sobel(lum, axis=0) * 0.125
    grad = np.hypot(gx, gy)

    bx = max(3, int(round(w * 0.035)))
    by = max(3, int(round(h * 0.025)))
    side_strip = np.concatenate([rgb[:, :bx, :], rgb[:, w - bx :, :]], axis=1)
    bg_row = ndimage.uniform_filter1d(np.median(side_strip, axis=1), size=11, axis=0, mode="nearest")[:, None, :]
    dist = np.linalg.norm(rgb - bg_row, axis=2)

    border = np.zeros((h, w), dtype=bool)
    border[:by, :] = True
    border[h - by :, :] = True
    border[:, :bx] = True
    border[:, w - bx :] = True
    tol = max(0.055, min(0.20, float(np.percentile(dist[border], 90)) * 2.35))

    walkable = (dist <= tol) & (grad <= 0.090)
    seed = np.zeros((h, w), dtype=bool)
    seed[0, :] = walkable[0, :]
    seed[-1, :] = walkable[-1, :]
    seed[:, 0] = walkable[:, 0]
    seed[:, -1] = walkable[:, -1]
    ext = ndimage.binary_propagation(seed, mask=walkable)
    flat_pocket = (dist <= tol * 0.68) & ndimage.binary_erosion(grad <= 0.022, iterations=1)
    fg = ~(ext | flat_pocket)
    cleaned = ndimage.binary_opening(fg, iterations=1)
    return cleaned if int(np.sum(cleaned)) >= 32 else fg


def _fg_bbox_2d(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, 0, mask.shape[1] - 1, mask.shape[0] - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _magma_heatmap_rgb(norm_val: np.ndarray) -> np.ndarray:
    """Map [0..1] float32 scalar field to a crisp Dark-Navy -> Teal -> Gold -> Crimson/White heatmap."""
    t = np.clip(norm_val, 0.0, 1.0)
    stops_t = np.array([0.0, 0.25, 0.55, 0.82, 1.0], dtype=np.float32)
    stops_rgb = np.array([
        [0.08, 0.09, 0.14],
        [0.10, 0.52, 0.68],
        [0.95, 0.76, 0.18],
        [0.95, 0.24, 0.22],
        [1.00, 0.96, 0.92],
    ], dtype=np.float32)
    out = np.empty((*t.shape, 3), dtype=np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(t, stops_t, stops_rgb[:, ch])
    return out


@dataclass
class EditDriftOpticsReport:
    status: str
    mode: str
    before_path: str
    after_path: str
    resolution: list[int]
    pixel_locked_silhouette_iou: float
    normalized_silhouette_iou: float
    height_scale_drift_pct: float
    center_shift_pct_xy: list[float]
    worst_caliper_z_pct: int
    worst_caliper_drift_pct: float
    background_delta_e: float
    foreground_mean_delta_e: float
    foreground_p95_delta_e: float
    foreground_mutated_pct: float
    edit_region_bbox_norm: list[float]
    structural_edge_correlation: float
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contact_sheet_path: str = ""


def run_edit_drift_optics(
    before_path: Path,
    after_path: Path,
    out_dir: Path,
    max_mutated_pct: float = 100.0,
) -> EditDriftOpticsReport:
    """Measure pixel-locked pose/proportion drift, background tint shift, and Delta-E mutation between Before & After."""
    if not (math.isfinite(max_mutated_pct) and 0.0 <= max_mutated_pct <= 100.0):
        raise ValueError(f"--max-mutated-pct must be finite and within [0, 100], got {max_mutated_pct}")
    bef = _load_2d_srgb_rgba(before_path, max_dim=1024)
    h, w, _ = bef.shape
    aft_pil = _open_pil_rgba_u8(after_path)
    if aft_pil.size != (w, h):
        aft_pil = aft_pil.resize((w, h), Image.Resampling.LANCZOS)
    aft = np.array(aft_pil, dtype=np.float32) / 255.0

    m_bef = _segment_2d_subject_mask(bef)
    m_aft = _segment_2d_subject_mask(aft)

    inter_px = int(np.sum(m_bef & m_aft))
    union_px = max(1, int(np.sum(m_bef | m_aft)))
    raw_iou = inter_px / union_px

    bx0, by0, bx1, by1 = _fg_bbox_2d(m_bef)
    ax0, ay0, ax1, ay1 = _fg_bbox_2d(m_aft)
    bh_fg = max(1, by1 - by0 + 1)
    ah_fg = max(1, ay1 - ay0 + 1)
    bw_fg = max(1, bx1 - bx0 + 1)
    aw_fg = max(1, ax1 - ax0 + 1)

    height_drift_pct = 100.0 * (ah_fg - bh_fg) / float(bh_fg)
    cx_shift_pct = 100.0 * (0.5 * (ax0 + ax1) - 0.5 * (bx0 + bx1)) / float(w)
    cy_shift_pct = 100.0 * (0.5 * (ay0 + ay1) - 0.5 * (by0 + by1)) / float(h)

    # Height-normalized silhouette IoU & 10-band Z-calipers (separating framing shift from proportion warping)
    norm_h = 384
    norm_w = 384
    fit_h = min(336, max(120, int((norm_w - 40) / max(bw_fg / bh_fg, aw_fg / ah_fg, 0.20))))

    def _norm_mask(m: np.ndarray, bb: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bb
        crop = Image.fromarray((m[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255))
        tw = max(2, min(norm_w - 8, int(round((x1 - x0 + 1) * (fit_h / max(1, y1 - y0 + 1))))))
        res = np.array(crop.resize((tw, fit_h), Image.Resampling.BILINEAR)) >= 128
        canvas_m = np.zeros((norm_h, norm_w), dtype=bool)
        yt = (norm_h - fit_h) // 2
        xl = (norm_w - tw) // 2
        canvas_m[yt : yt + fit_h, xl : xl + tw] = res
        return canvas_m

    nm_bef = _norm_mask(m_bef, (bx0, by0, bx1, by1))
    nm_aft = _norm_mask(m_aft, (ax0, ay0, ax1, ay1))
    norm_iou = int(np.sum(nm_bef & nm_aft)) / max(1, int(np.sum(nm_bef | nm_aft)))

    yt_n = (norm_h - fit_h) // 2
    worst_z = 50
    worst_z_err = 0.0
    caliper_rows: list[tuple[int, int, float]] = []
    for zp in (10, 20, 30, 40, 50, 58, 66, 74, 84, 93):
        yc = int(round((yt_n + fit_h - 1) - (zp / 100.0) * (fit_h - 1)))
        r0, r1 = max(yt_n, yc - 3), min(yt_n + fit_h, yc + 4)
        wb = float(np.mean(np.sum(nm_bef[r0:r1, :], axis=1))) / float(fit_h)
        wa = float(np.mean(np.sum(nm_aft[r0:r1, :], axis=1))) / float(fit_h)
        err = 100.0 * (wa - wb) / max(wb, 0.025) if (wb > 0.01 or wa > 0.01) else 0.0
        caliper_rows.append((zp, yc, err))
        if wb >= 0.04 and abs(err) > abs(worst_z_err):
            worst_z_err = err
            worst_z = zp

    # Composite RGBA cutouts over a shared neutral backdrop before CIE L*a*b* and Sobel comparisons
    # so hidden RGB values under alpha == 0 never create bogus Delta-E shifts.
    bg_neutral = np.array([0.5, 0.5, 0.5], dtype=np.float32)[None, None, :]
    if float(bef[:, :, 3].min()) < 0.999 or float(aft[:, :, 3].min()) < 0.999:
        bef_rgb = np.clip(bef[:, :, :3] * bef[:, :, 3:4] + bg_neutral * (1.0 - bef[:, :, 3:4]), 0.0, 1.0)
        aft_rgb = np.clip(aft[:, :, :3] * aft[:, :, 3:4] + bg_neutral * (1.0 - aft[:, :, 3:4]), 0.0, 1.0)
    else:
        bef_rgb = bef[:, :, :3]
        aft_rgb = aft[:, :, :3]

    # CIE L*a*b* Delta-E76 across foreground vs exterior background
    lab_bef = _srgb_to_lab_d65(bef_rgb)
    lab_aft = _srgb_to_lab_d65(aft_rgb)
    delta_e = np.linalg.norm(lab_aft - lab_bef, axis=2)

    bg_shared = (~m_bef) & (~m_aft)
    fg_shared = m_bef & m_aft
    fg_union = m_bef | m_aft
    bg_de = float(np.median(delta_e[bg_shared])) if np.any(bg_shared) else 0.0
    fg_mean_de = float(np.mean(delta_e[fg_union])) if np.any(fg_union) else 0.0
    fg_p95_de = float(np.percentile(delta_e[fg_union], 95)) if np.any(fg_union) else 0.0
    mutated_mask = fg_union & (delta_e > 6.0)
    mutated_pct = 100.0 * float(np.sum(mutated_mask)) / max(1, int(np.sum(fg_union)))

    strong_mut = fg_union & (delta_e > 10.0)
    if int(np.sum(strong_mut)) >= 16:
        mx0, my0, mx1, my1 = _fg_bbox_2d(strong_mut)
        edit_bbox_norm = [round(mx0 / w, 3), round(my0 / h, 3), round(mx1 / w, 3), round(my1 / h, 3)]
    else:
        edit_bbox_norm = [0.0, 0.0, 0.0, 0.0]

    # Sobel structural edge correlation (stays high on intentional color swaps, drops on anatomy hallucination)
    lum_b = 0.2126 * bef_rgb[:, :, 0] + 0.7152 * bef_rgb[:, :, 1] + 0.0722 * bef_rgb[:, :, 2]
    lum_a = 0.2126 * aft_rgb[:, :, 0] + 0.7152 * aft_rgb[:, :, 1] + 0.0722 * aft_rgb[:, :, 2]
    eb = ndimage.gaussian_filter(np.hypot(ndimage.sobel(lum_b, 1), ndimage.sobel(lum_b, 0)), sigma=1.2)
    ea = ndimage.gaussian_filter(np.hypot(ndimage.sobel(lum_a, 1), ndimage.sobel(lum_a, 0)), sigma=1.2)
    interior = ndimage.binary_erosion(fg_shared, iterations=3)
    if int(np.sum(interior)) >= 64:
        std_b = float(np.std(eb[interior]))
        std_a = float(np.std(ea[interior]))
        if std_b > 1e-4 and std_a > 1e-4:
            edge_corr = float(np.corrcoef(eb[interior], ea[interior])[0, 1])
            if not math.isfinite(edge_corr):
                edge_corr = 0.0
        elif std_b <= 1e-4 and std_a <= 1e-4:
            edge_corr = 1.0
        else:
            edge_corr = 0.0
    else:
        edge_corr = 0.0

    flags: list[str] = []
    warns: list[str] = []
    if raw_iou < 0.80:
        flags.append(f"PIXEL_LOCK_BROKEN_SILHOUETTE_DRIFT (pixel-locked IoU {raw_iou * 100:.1f}% < 80%)")
    elif raw_iou < 0.92:
        warns.append(f"MODERATE_POSE_OR_SILHOUETTE_DRIFT (pixel-locked IoU {raw_iou * 100:.1f}%)")

    if abs(height_drift_pct) > 6.0:
        flags.append(f"SUBJECT_SCALE_HEIGHT_DRIFT ({height_drift_pct:+.1f}% height change)")
    elif abs(height_drift_pct) > 2.5:
        warns.append(f"MINOR_HEIGHT_SCALE_DRIFT ({height_drift_pct:+.1f}%)")

    if abs(worst_z_err) > 16.0:
        warns.append(f"PROPORTION_CALIPER_DRIFT_AT_Z{worst_z} ({worst_z_err:+.1f}% width shift)")

    if bg_de > 10.0:
        flags.append(f"BACKGROUND_CYCLORAMA_SHIFT (backdrop median dE {bg_de:.1f} > 10.0)")
    elif bg_de > 4.5:
        warns.append(f"MINOR_BACKGROUND_TINT_DRIFT (backdrop median dE {bg_de:.1f})")

    if mutated_pct > max_mutated_pct:
        flags.append(
            f"COLLATERAL_MUTATION_EXCEEDED ({mutated_pct:.1f}% foreground changed > budget {max_mutated_pct:.1f}%; mask edit to target region)"
        )
    elif mutated_pct < 1.0 and fg_p95_de < 4.0:
        warns.append("NEAR_ZERO_EDIT_DELTA (mutated < 1.0% of foreground; prompt/denoise had minimal effect)")

    if edge_corr < 0.52:
        warns.append(f"LOW_STRUCTURAL_CREASE_RETENTION (edge corr {edge_corr:.2f}; folds/anatomy reshaped)")

    status = "FAIL" if flags else ("WARN" if warns else "PASS")
    rep = EditDriftOpticsReport(
        status=status,
        mode="edit_drift",
        before_path=str(before_path),
        after_path=str(after_path),
        resolution=[w, h],
        pixel_locked_silhouette_iou=round(raw_iou, 4),
        normalized_silhouette_iou=round(norm_iou, 4),
        height_scale_drift_pct=round(height_drift_pct, 2),
        center_shift_pct_xy=[round(cx_shift_pct, 2), round(cy_shift_pct, 2)],
        worst_caliper_z_pct=worst_z,
        worst_caliper_drift_pct=round(worst_z_err, 1),
        background_delta_e=round(bg_de, 2),
        foreground_mean_delta_e=round(fg_mean_de, 2),
        foreground_p95_delta_e=round(fg_p95_de, 2),
        foreground_mutated_pct=round(mutated_pct, 2),
        edit_region_bbox_norm=edit_bbox_norm,
        structural_edge_correlation=round(edge_corr, 4),
        flags=flags,
        warnings=warns,
    )

    # Render 4-Panel `qa_edit_drift_strip.png`
    pw = 384
    ph = max(384, min(576, int(round(pw * (h / max(1, w))))))
    bh_hdr = 56
    canvas = Image.new("RGB", (pw * 4, bh_hdr + ph), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    def _to_panel_rgb(rgba_arr: np.ndarray) -> Image.Image:
        a = rgba_arr[:, :, 3:4]
        bg = np.array([0.14, 0.15, 0.18], dtype=np.float32)[None, None, :]
        comp = np.clip(rgba_arr[:, :, :3] * a + bg * (1.0 - a), 0.0, 1.0)
        return Image.fromarray((comp * 255.0).astype(np.uint8)).resize((pw, ph), Image.Resampling.BILINEAR)

    p1 = _to_panel_rgb(bef)
    d1 = ImageDraw.Draw(p1)
    d1.rectangle((bx0 * pw / w, by0 * ph / h, bx1 * pw / w, by1 * ph / h), outline=(90, 210, 130), width=1)
    d1.text((10, 8), "1. ANCHOR (BEFORE)", fill=(240, 244, 250))
    canvas.paste(p1, (0, bh_hdr))

    p2 = _to_panel_rgb(aft)
    d2 = ImageDraw.Draw(p2)
    if edit_bbox_norm[2] > edit_bbox_norm[0]:
        d2.rectangle(
            (edit_bbox_norm[0] * pw, edit_bbox_norm[1] * ph, edit_bbox_norm[2] * pw, edit_bbox_norm[3] * ph),
            outline=(250, 195, 55),
            width=2,
        )
    d2.text((10, 8), f"2. EDITED (MUTATED {mutated_pct:.1f}%)", fill=(240, 244, 250))
    canvas.paste(p2, (pw, bh_hdr))

    # Panel 3: Pixel-Locked Silhouette Diff (Grey = Locked, Red = Added/Expanded, Cyan = Lost/Shrunk)
    diff_rgb = np.full((h, w, 3), [28, 31, 37], dtype=np.uint8)
    diff_rgb[m_bef & m_aft] = [196, 204, 216]
    diff_rgb[m_aft & (~m_bef)] = [245, 62, 62]
    diff_rgb[m_bef & (~m_aft)] = [36, 202, 246]
    p3 = Image.fromarray(diff_rgb).resize((pw, ph), Image.Resampling.NEAREST)
    d3 = ImageDraw.Draw(p3)
    d3.text((10, 8), f"3. POSE LOCK IOU: {raw_iou * 100:.1f}% (RED=+ CYAN=-)", fill=(240, 244, 250))
    d3.text((10, ph - 22), f"H DRIFT: {height_drift_pct:+.1f}% | WORST Z{worst_z}: {worst_z_err:+.1f}%", fill=(215, 222, 232))
    canvas.paste(p3, (pw * 2, bh_hdr))

    # Panel 4: CIE L*a*b* Delta-E Mutation Heatmap
    heat_rgb = (_magma_heatmap_rgb(delta_e / 32.0) * 255.0).astype(np.uint8)
    p4 = Image.fromarray(heat_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
    d4 = ImageDraw.Draw(p4)
    d4.text((10, 8), f"4. LAB DELTA-E (FG {fg_mean_de:.1f} | BG {bg_de:.1f})", fill=(245, 246, 250))
    d4.text((10, ph - 22), f"EDGE STRUCTURE CORR: {edge_corr:.2f}", fill=(235, 240, 248))
    canvas.paste(p4, (pw * 3, bh_hdr))

    st_col = (60, 230, 110) if status == "PASS" else ((245, 195, 55) if status == "WARN" else (245, 80, 80))
    draw.text(
        (14, 8),
        f"DATA OPTICS (2D EDIT DRIFT): {status} | POSE IOU: {raw_iou * 100:.1f}% | FG MUTATED: {mutated_pct:.1f}% | EDGE CORR: {edge_corr:.2f} | BG dE: {bg_de:.1f}",
        fill=st_col,
    )
    draw.text(
        (14, 29),
        f"FLAGS: {len(flags)} ({'; '.join(flags[:2]) or 'NONE'}) | WARNINGS: {len(warns)}",
        fill=(210, 218, 228),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "qa_edit_drift_strip.png"
    canvas.save(out_png)
    rep.contact_sheet_path = str(out_png)
    (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
    return rep


def _cutout_solidity_2d(mask: np.ndarray) -> float:
    """Share of the outline that the cut-out fills once small gaps are closed and holes are filled. Low = ragged cut-out."""
    m = np.pad(mask, 24)
    gap = max(2, max(mask.shape) // 64)
    solid = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=gap))
    return float(m.sum()) / max(1, int((solid | m).sum()))


def _compare_mirrored(
    a: tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]],
    b: tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]],
    panel_wh: tuple[int, int],
    stretch: bool,
) -> tuple[float, list[float], np.ndarray]:
    """Outline overlap of view a and mirrored view b, the share that differs in the first and last tenth, and a picture.

    Both get the same height. With `stretch` they also get the same width, so that framing does not hide which end differs.
    Grey = both, red = only b, cyan = only a.
    """
    pw, ph = panel_wh
    crops = [v[1][v[2][1] : v[2][3] + 1, v[2][0] : v[2][2] + 1] for v in (a, b)]
    crops[1] = crops[1][:, ::-1]
    widths = [c.shape[1] * 320.0 / max(1, c.shape[0]) for c in crops]
    shrink = min(1.0, (pw - 16) / max(widths))
    fit_h = max(2, int(round(320 * shrink)))
    both = []
    for crop, width in zip(crops, widths):
        w = max(2, int(round((max(widths) if stretch else width) * shrink)))
        small = np.array(Image.fromarray(crop.astype(np.uint8) * 255).resize((w, fit_h), Image.Resampling.BILINEAR)) >= 128
        canvas = np.zeros((ph, pw), dtype=bool)
        y, x = (ph - fit_h) // 2, (pw - w) // 2
        canvas[y : y + fit_h, x : x + w] = small
        both.append(canvas)
    ma, mb = both
    xs = np.flatnonzero((ma | mb).any(axis=0))
    ends = [0.0, 0.0]
    if len(xs):
        tenth = max(1, len(xs) // 10)
        ends = [100.0 * float((ma ^ mb)[:, e].sum()) / max(1, int((ma | mb)[:, e].sum())) for e in (xs[:tenth], xs[-tenth:])]
    panel = np.full((ph, pw, 3), [28, 31, 37], dtype=np.uint8)
    panel[ma & mb] = [196, 204, 216]
    panel[mb & ~ma] = [245, 62, 62]
    panel[ma & ~mb] = [36, 202, 246]
    return int((ma & mb).sum()) / max(1, int((ma | mb).sum())), ends, panel


def _label_panel(panel: np.ndarray, top: str, bottom: str) -> Image.Image:
    img = Image.fromarray(panel)
    draw = ImageDraw.Draw(img)
    draw.text((10, 8), top, fill=(240, 244, 250))
    draw.text((10, img.height - 22), bottom, fill=(210, 218, 228))
    return img


@dataclass
class TurnaroundOpticsReport:
    status: str
    mode: str
    views_evaluated: list[str]
    height_span_spread_pct: float
    sole_baseline_spread_pct: float
    crown_top_spread_pct: float
    front_vs_mirrored_back_iou: float | None
    vertical_landmark_shift_pct: float
    cross_view_chroma_delta_ab: float
    left_vs_mirrored_right_iou: float | None = None
    left_right_end_difference_pct: list[float] = field(default_factory=list)
    cutout_solidity: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contact_sheet_path: str = ""


def run_turnaround_optics(
    front_path: Path,
    side_path: Path,
    out_dir: Path,
    back_path: Path | None = None,
    right_path: Path | None = None,
) -> TurnaroundOpticsReport:
    """
    Audit multiview turnaround consistency (`01_front`, `02_left`, optional `03_back`) BEFORE spending
    credits on Tripo H3.1 MV / Hunyuan 3D MV: checks baseline/crown height lock, Front-vs-Mirrored-Back
    asymmetry inversion (catching flipped hats/pouches), vertical Z-band landmark drift, and whether a fourth
    `04_right` picture shows the same object as the left one. Each picture keeps its own proportions.
    """
    view_inputs: list[tuple[str, Path]] = [("FRONT", front_path), ("SIDE", side_path)]
    if back_path is not None:
        view_inputs.append(("BACK", back_path))
    if right_path is not None:
        view_inputs.append(("RIGHT", right_path))

    loaded_views: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]] = {}
    base_rgba = _load_2d_srgb_rgba(front_path, max_dim=768)
    th, tw, _ = base_rgba.shape

    heights_norm: list[float] = []
    soles_norm: list[float] = []
    crowns_norm: list[float] = []
    empty_views: list[str] = []
    solidity: dict[str, float] = {}
    picture_shapes: list[float] = []
    z_profiles_l: dict[str, np.ndarray] = {}
    z_profiles_ab: dict[str, np.ndarray] = {}

    for v_name, v_path in view_inputs:
        pil = _open_pil_rgba_u8(v_path)
        vw = max(32, int(round(pil.width * th / pil.height)))
        picture_shapes.append(pil.width / pil.height)
        if pil.size != (vw, th):
            pil = pil.resize((vw, th), Image.Resampling.LANCZOS)
        rgba = np.array(pil, dtype=np.float32) / 255.0
        fg = _segment_2d_subject_mask(rgba)
        if int(np.sum(fg)) < 32:
            empty_views.append(v_name)
        bb = _fg_bbox_2d(fg)
        # Holes in a ready cut-out are real. An opaque border means the background is still there.
        alpha = rgba[:, :, 3]
        border = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
        ready = _is_cut_out(rgba) and float(np.mean(border < 0.25)) > 0.5
        solidity[v_name] = 1.0 if ready else round(_cutout_solidity_2d(fg), 3)
        loaded_views[v_name] = (rgba, fg, bb)

        x0, y0, x1, y1 = bb
        crowns_norm.append(100.0 * y0 / float(th))
        soles_norm.append(100.0 * y1 / float(th))
        heights_norm.append(100.0 * (y1 - y0 + 1) / float(th))

        # Build 100-bin vertical Z profile (from sole=0 to crown=99) of median CIE L*a*b*
        lab = _srgb_to_lab_d65(rgba[:, :, :3])
        prof_l = np.zeros(100, dtype=np.float32)
        prof_ab = np.zeros((100, 2), dtype=np.float32)
        fh = max(1, y1 - y0 + 1)
        for zb in range(100):
            r_hi = y1 - int(round((zb / 100.0) * (fh - 1)))
            r_lo = max(y0, r_hi - max(1, fh // 80))
            r_hi = min(y1 + 1, r_hi + max(1, fh // 80))
            band_m = fg[r_lo:r_hi, :]
            if np.any(band_m):
                vals = lab[r_lo:r_hi, :][band_m]
                prof_l[zb] = float(np.median(vals[:, 0]))
                prof_ab[zb, 0] = float(np.median(vals[:, 1]))
                prof_ab[zb, 1] = float(np.median(vals[:, 2]))
        z_profiles_l[v_name] = prof_l
        z_profiles_ab[v_name] = prof_ab

    height_spread = max(heights_norm) - min(heights_norm)
    sole_spread = max(soles_norm) - min(soles_norm)
    crown_spread = max(crowns_norm) - min(crowns_norm)

    # Opposite views against each other, one of them mirrored: back catches flipped hats, pouches and weapons,
    # right catches a second side picture that shows a different object
    pw = 360
    ph = max(384, min(540, int(round(pw * (th / max(1, tw))))))
    fb_iou: float | None = None
    lr_iou: float | None = None
    lr_end_pct: list[float] = []
    diff_panels: list[Image.Image] = []
    if "BACK" in loaded_views:
        fb_iou, _, panel = _compare_mirrored(loaded_views["FRONT"], loaded_views["BACK"], (pw, ph), stretch=False)
        diff_panels.append(_label_panel(panel, f"FRONT vs MIRROR-BACK IOU: {fb_iou * 100:.1f}%", "CATCHES SWAPPED ASYMMETRIC PROPS/HATS"))
    if "RIGHT" in loaded_views:
        lr_iou, lr_end_pct, panel = _compare_mirrored(loaded_views["SIDE"], loaded_views["RIGHT"], (pw, ph), stretch=True)
        diff_panels.append(_label_panel(panel, f"LEFT vs MIRROR-RIGHT IOU: {lr_iou * 100:.1f}%", f"ENDS DIFFER BY {lr_end_pct[0]:.0f}% AND {lr_end_pct[1]:.0f}%"))

    # Estimate vertical landmark shift (lag -12..+12% Z maximizing vertical L*/chroma gradient correlation)
    f_grad_z = np.abs(np.gradient(z_profiles_l["FRONT"])) + np.linalg.norm(np.gradient(z_profiles_ab["FRONT"], axis=0), axis=1)
    max_shift_pct = 0.0
    max_chroma_dab = 0.0
    for other_k in [k for k in loaded_views if k != "FRONT"]:
        o_grad_z = np.abs(np.gradient(z_profiles_l[other_k])) + np.linalg.norm(np.gradient(z_profiles_ab[other_k], axis=0), axis=1)
        best_lag = 0
        best_score = -1e9
        # Focus on interior body landmarks Z=12%..88% (exclude extreme toe/crown tips)
        ref_seg = f_grad_z[12:88]
        ref_norm = float(np.linalg.norm(ref_seg))
        for lag in range(-10, 11):
            o_seg = o_grad_z[12 + lag : 88 + lag]
            denom = ref_norm * float(np.linalg.norm(o_seg))
            corr = float(np.dot(ref_seg, o_seg)) / denom if denom > 1e-6 else 0.0
            sc = corr - abs(lag) * 0.02
            if sc > best_score:
                best_score = sc
                best_lag = lag
        if abs(best_lag) > abs(max_shift_pct):
            max_shift_pct = float(best_lag)
        dab = float(np.hypot(
            np.median(z_profiles_ab[other_k][:, 0]) - np.median(z_profiles_ab["FRONT"][:, 0]),
            np.median(z_profiles_ab[other_k][:, 1]) - np.median(z_profiles_ab["FRONT"][:, 1]),
        ))
        max_chroma_dab = max(max_chroma_dab, dab)

    flags: list[str] = []
    warns: list[str] = []
    if empty_views:
        flags.append(f"EMPTY_TURNAROUND_VIEW ({', '.join(empty_views)})")
    ragged = [f"{v} {s:.2f}" for v, s in solidity.items() if s < 0.96 and v not in empty_views]
    shape_flags: list[str] = []
    if max(picture_shapes) > 1.02 * min(picture_shapes):
        if height_spread > 2.5 or sole_spread > 2.0:
            warns.append(f"VIEWS_FRAMED_DIFFERENTLY (the pictures have different shapes, so the height spread of {height_spread:.1f}% "
                         "may only be framing; check that the views agree in the strip)")
    elif height_spread > 6.0 or sole_spread > 4.5:
        shape_flags.append(
            f"TURNAROUND_BASELINE_OR_SCALE_MISMATCH (height spread {height_spread:.1f}%, sole spread {sole_spread:.1f}%; re-slice with slice_turnaround_upscale.py)"
        )
    elif height_spread > 2.5 or sole_spread > 2.0:
        warns.append(f"MINOR_TURNAROUND_BASELINE_DRIFT (height spread {height_spread:.1f}%, sole spread {sole_spread:.1f}%)")

    if fb_iou is not None:
        if fb_iou < 0.72:
            shape_flags.append(
                f"FRONT_BACK_ASYMMETRY_FLIP_SUSPECT (Front vs Mirrored-Back IoU {fb_iou * 100:.1f}% < 72%; check swapped hat/weapon/pouch side)"
            )
        elif fb_iou < 0.83:
            warns.append(f"FRONT_BACK_SILHOUETTE_DRIFT (Front vs Mirrored-Back IoU {fb_iou * 100:.1f}%)")

    if shape_flags and ragged:
        flags.append(f"SUBJECT_NOT_SEPARATED ({', '.join(ragged)} solid, below 0.96; the views cannot be compared until the background "
                     "and floor reflections are removed, for example with rembg. Pass transparent PNGs)")
    else:
        flags.extend(shape_flags)
        if ragged:
            warns.append(f"RAGGED_CUTOUT ({', '.join(ragged)} solid, below 0.96; remove the background first, for example with rembg)")

    if lr_iou is not None and not ragged and (lr_iou < 0.90 or max(lr_end_pct) > 10.0):
        warns.append(f"LEFT_RIGHT_DIFFER (outlines overlap {lr_iou * 100:.1f}%, ends differ by {lr_end_pct[0]:.0f}% and {lr_end_pct[1]:.0f}%; "
                     "ignore it if the object really has two different sides, else leave the right picture out or redraw it)")

    if abs(max_shift_pct) >= 6.0:
        warns.append(f"VERTICAL_LANDMARK_BELT_OR_HEM_SHIFT ({max_shift_pct:+.0f}% Z offset across views)")
    if max_chroma_dab > 14.0:
        warns.append(f"CROSS_VIEW_PALETTE_CHROMA_SHIFT (CIE LAB dAB {max_chroma_dab:.1f})")

    status = "FAIL" if flags else ("WARN" if warns else "PASS")
    rep = TurnaroundOpticsReport(
        status=status,
        mode="turnaround",
        views_evaluated=[v for v, _ in view_inputs],
        height_span_spread_pct=round(height_spread, 2),
        sole_baseline_spread_pct=round(sole_spread, 2),
        crown_top_spread_pct=round(crown_spread, 2),
        front_vs_mirrored_back_iou=round(fb_iou, 4) if fb_iou is not None else None,
        vertical_landmark_shift_pct=round(max_shift_pct, 1),
        cross_view_chroma_delta_ab=round(max_chroma_dab, 2),
        left_vs_mirrored_right_iou=round(lr_iou, 4) if lr_iou is not None else None,
        left_right_end_difference_pct=[round(e, 1) for e in lr_end_pct],
        cutout_solidity=solidity,
        flags=flags,
        warnings=warns,
    )

    # Assemble `qa_turnaround_optics_strip.png`
    n_cols = len(view_inputs) + len(diff_panels)
    bh_hdr = 56
    canvas = Image.new("RGB", (pw * n_cols, bh_hdr + ph), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    _, _, bb_front = loaded_views["FRONT"]
    for idx, (v_name, _) in enumerate(view_inputs):
        rgba, _, bb = loaded_views[v_name]
        a = rgba[:, :, 3:4]
        bg = np.array([0.14, 0.15, 0.18], dtype=np.float32)[None, None, :]
        comp = np.clip(rgba[:, :, :3] * a + bg * (1.0 - a), 0.0, 1.0)
        fit = min(pw / comp.shape[1], ph / th)
        fitted = Image.fromarray((comp * 255.0).astype(np.uint8)).resize(
            (max(1, int(comp.shape[1] * fit)), max(1, int(th * fit))), Image.Resampling.BILINEAR
        )
        y_top = (ph - fitted.height) // 2
        p_img = Image.new("RGB", (pw, ph), (18, 20, 24))
        p_img.paste(fitted, ((pw - fitted.width) // 2, y_top))
        y_crown_px, y_sole_px, vy0, vy1 = (y_top + int(round(y * fit)) for y in (bb_front[1], bb_front[3], bb[1], bb[3]))
        dp = ImageDraw.Draw(p_img)
        # Draw Front reference crown & sole green laser lines + Z=25/50/75% guides across every view!
        dp.line((0, y_crown_px, pw, y_crown_px), fill=(70, 235, 130), width=1)
        dp.line((0, y_sole_px, pw, y_sole_px), fill=(70, 235, 130), width=1)
        for zf in (0.25, 0.50, 0.75):
            yg = int(round(y_sole_px - zf * (y_sole_px - y_crown_px)))
            for xg in range(0, pw, 12):
                dp.line((xg, yg, min(pw, xg + 6), yg), fill=(110, 125, 145), width=1)
        # Draw this view's actual top/bottom ticks in amber if drifted
        if abs(vy0 - y_crown_px) > 3 or abs(vy1 - y_sole_px) > 3:
            dp.line((0, vy0, pw, vy0), fill=(250, 180, 50), width=1)
            dp.line((0, vy1, pw, vy1), fill=(250, 180, 50), width=1)
        dp.text((10, 8), f"{v_name} (H: {100.0 * (bb[3] - bb[1] + 1) / th:.1f}%)", fill=(240, 244, 250))
        canvas.paste(p_img, (idx * pw, bh_hdr))

    for idx, panel_img in enumerate(diff_panels):
        canvas.paste(panel_img, ((len(view_inputs) + idx) * pw, bh_hdr))

    st_col = (60, 230, 110) if status == "PASS" else ((245, 195, 55) if status == "WARN" else (245, 80, 80))
    fb_str = f"{fb_iou * 100:.1f}%" if fb_iou is not None else "N/A"
    draw.text(
        (14, 8),
        f"DATA OPTICS (TURNAROUND): {status} | H SPREAD: {height_spread:.1f}% | SOLE SPREAD: {sole_spread:.1f}% | F/B MIRROR IOU: {fb_str} | Z SHIFT: {max_shift_pct:+.0f}%",
        fill=st_col,
    )
    draw.text(
        (14, 29),
        f"FLAGS: {len(flags)} ({'; '.join(flags[:2]) or 'NONE'}) | WARNINGS: {len(warns)}",
        fill=(210, 218, 228),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "qa_turnaround_optics_strip.png"
    canvas.save(out_png)
    rep.contact_sheet_path = str(out_png)
    (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# 5. Game UI, HUD, 32:9 Safe-Zone, Worst-Case Backdrop, 9-Slice & Hover Optics
# ---------------------------------------------------------------------------
@dataclass
class NineSliceMetric:
    margins_px: list[int]  # [left, top, right, bottom]
    horiz_stretch_band_grad: float
    vert_stretch_band_grad: float
    center_fill_grad: float


@dataclass
class HoverStateMetric:
    hover_path: str
    hover_p95_delta_e: float
    hover_changed_ink_pct: float
    glyph_jitter_dx_dy_px: list[int]
    zero_lag_edge_corr: float


@dataclass
class UiOpticsReport:
    status: str
    mode: str
    input_path: str
    native_resolution: list[int]
    aspect_ratio: float
    is_ultrawide: bool
    has_alpha_layer: bool
    safe_zone_16x9_x_bounds_px: list[int]
    ultrawide_wing_ink_pct: float
    screen_border_clipped_edges: list[str]
    local_wcag_p25_dark_plate: float
    local_wcag_p25_snow_plate: float
    local_wcag_p25_noisy_plate: float
    worst_backdrop_wcag_p25: float
    nine_slice: NineSliceMetric | None = None
    hover_state: HoverStateMetric | None = None
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contact_sheet_path: str = ""


def _rel_luminance_srgb(rgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)


def _local_9x9_wcag_at_strokes(
    comp_srgb: np.ndarray,
    stroke_mask: np.ndarray,
    ui_rgb_srgb: np.ndarray | None = None,
    ui_alpha: np.ndarray | None = None,
    plate_srgb: np.ndarray | None = None,
) -> float:
    """
    Evaluate local 9x9 WCAG contrast between foreground UI stroke pixels and their surrounding
    background / UI outline-or-scrim pixels.
    - Returns 1.0 (never 21.0) when `stroke_mask` is empty.
    - When RGBA (`ui_rgb_srgb`, `ui_alpha`, `plate_srgb`) is supplied, evaluates local 9x9 surround
      over a locally uniform backdrop matched to each pixel's `plate_srgb` luminance so bare noisy
      background clutter never inflates WCAG contrast while real outlines, drop shadows, and scrims
      receive full credit.
    - Returns p25 (worst quartile).
    """
    if not np.any(stroke_mask):
        return 1.0

    if ui_rgb_srgb is not None and ui_alpha is not None and plate_srgb is not None:
        # Evaluate UI composited over 9 sRGB-spaced backdrop stops and interpolate by sRGB plate lightness
        # so dark-tone backdrops retain precision and plate-vs-plate clutter in the 9x9 window contributes 0.
        l_plate_s = np.clip(_rel_luminance_srgb(plate_srgb)[stroke_mask], 0.0, 1.0)
        s_plate = np.clip(linear_to_srgb(l_plate_s), 0.0, 1.0)
        stops = np.linspace(0.0, 1.0, 9, dtype=np.float32)
        a3 = ui_alpha[:, :, None]
        fg_stack = np.empty((len(stops), int(np.sum(stroke_mask))), dtype=np.float32)
        mn_stack = np.empty_like(fg_stack)
        mx_stack = np.empty_like(fg_stack)
        for idx_k, ks in enumerate(stops):
            comp_k = np.clip(ui_rgb_srgb * a3 + float(ks) * (1.0 - a3), 0.0, 1.0)
            lum_k = _rel_luminance_srgb(comp_k)
            fg_stack[idx_k] = lum_k[stroke_mask]
            mn_stack[idx_k] = ndimage.minimum_filter(lum_k, size=9, mode="nearest")[stroke_mask]
            mx_stack[idx_k] = ndimage.maximum_filter(lum_k, size=9, mode="nearest")[stroke_mask]

        pos = s_plate * float(len(stops) - 1)
        i0 = np.clip(np.floor(pos).astype(np.int32), 0, len(stops) - 2)
        i1 = i0 + 1
        frac = pos - i0
        pix_idx = np.arange(s_plate.shape[0])

        l_fg = fg_stack[i0, pix_idx] * (1.0 - frac) + fg_stack[i1, pix_idx] * frac
        l_surr_min = mn_stack[i0, pix_idx] * (1.0 - frac) + mn_stack[i1, pix_idx] * frac
        l_surr_max = mx_stack[i0, pix_idx] * (1.0 - frac) + mx_stack[i1, pix_idx] * frac

        c_dark = (np.maximum(l_fg, l_surr_min) + 0.05) / (np.minimum(l_fg, l_surr_min) + 0.05)
        c_bright = (np.maximum(l_fg, l_surr_max) + 0.05) / (np.minimum(l_fg, l_surr_max) + 0.05)
        ratios = np.maximum(c_dark, c_bright)
        return float(np.percentile(ratios, 25))

    # Opaque UI screenshot: compare foreground stroke pixel luminance against surrounding non-stroke pixels
    lum = _rel_luminance_srgb(comp_srgb)
    bg_mask = ~stroke_mask
    if np.any(bg_mask):
        bg_min_map = ndimage.minimum_filter(np.where(bg_mask, lum, 2.0), size=9, mode="nearest")
        bg_max_map = ndimage.maximum_filter(np.where(bg_mask, lum, -1.0), size=9, mode="nearest")
        l_fg = lum[stroke_mask]
        l_bg_min = bg_min_map[stroke_mask]
        l_bg_max = bg_max_map[stroke_mask]
        valid_bg = (l_bg_min <= 1.5) & (l_bg_max >= -0.5)
        l_bg_min = np.where(valid_bg, l_bg_min, l_fg)
        l_bg_max = np.where(valid_bg, l_bg_max, l_fg)
        c_dark = (np.maximum(l_fg, l_bg_min) + 0.05) / (np.minimum(l_fg, l_bg_min) + 0.05)
        c_bright = (np.maximum(l_fg, l_bg_max) + 0.05) / (np.minimum(l_fg, l_bg_max) + 0.05)
        ratios = np.maximum(c_dark, c_bright)
    else:
        ratios = np.ones(int(np.sum(stroke_mask)), dtype=np.float32)
    return float(np.percentile(ratios, 25))


def _synthesize_world_plates(h: int, w: int) -> dict[str, np.ndarray]:
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    px_y = np.arange(h, dtype=np.float32)[:, None]
    px_x = np.arange(w, dtype=np.float32)[None, :]

    # 1. Pitch-black dungeon / night interior (sRGB ~0.06..0.11)
    dark = np.broadcast_to(
        np.stack([0.10 - 0.04 * yy, 0.11 - 0.04 * yy, 0.14 - 0.05 * yy], axis=-1),
        (h, w, 3),
    ).copy()

    # 2. Blown-out bright snow / midday sky (sRGB ~0.86..0.96)
    cloud = 0.03 * np.sin(px_x * 0.012) * np.cos(px_y * 0.015)
    snow = np.clip(
        np.stack([0.93 - 0.06 * yy + cloud, 0.95 - 0.05 * yy + cloud, 0.98 - 0.03 * yy + cloud], axis=-1),
        0.0,
        1.0,
    ).astype(np.float32)

    # 3. High-frequency noisy dappled foliage / combat clutter (spatial frequencies in pixels, not [0,1] screen fraction)
    n1 = np.sin(px_x * 0.062 + px_y * 0.047) * np.cos(px_x * 0.031 - px_y * 0.071)
    n2 = np.sin(px_x * 0.137 - px_y * 0.113) * 0.5
    dapple = np.clip(0.42 + 0.24 * n1 + 0.14 * n2, 0.10, 0.82)
    noisy = np.stack([dapple * 0.88, np.clip(dapple * 1.06, 0.0, 1.0), dapple * 0.68], axis=-1).astype(np.float32)
    return {"dark": dark, "snow": snow, "noisy": noisy}


def _simulate_nine_slice_stretch(
    pil_rgba: Image.Image,
    margins: tuple[int, int, int, int],
    out_w: int,
    out_h: int,
) -> Image.Image:
    """Render an actual UMG/Slate 9-slice stretched widget preview at (out_w, out_h)."""
    w, h = pil_rgba.size
    l, t, r, b = margins
    cw_src = max(1, w - l - r)
    ch_src = max(1, h - t - b)
    cw_dst = max(1, out_w - l - r)
    ch_dst = max(1, out_h - t - b)

    dst = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    src_xs = [(0, l), (l, w - r), (w - r, w)]
    dst_xs = [(0, l), (l, l + cw_dst), (l + cw_dst, out_w)]
    src_ys = [(0, t), (t, h - b), (h - b, h)]
    dst_ys = [(0, t), (t, t + ch_dst), (t + ch_dst, out_h)]

    for (sy0, sy1), (dy0, dy1) in zip(src_ys, dst_ys):
        for (sx0, sx1), (dx0, dx1) in zip(src_xs, dst_xs):
            sw, sh = sx1 - sx0, sy1 - sy0
            dw, dh = dx1 - dx0, dy1 - dy0
            if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
                continue
            patch = pil_rgba.crop((sx0, sy0, sx1, sy1))
            if (sw, sh) != (dw, dh):
                patch = patch.resize((dw, dh), Image.Resampling.BILINEAR)
            dst.paste(patch, (dx0, dy0))
    return dst


def run_ui_optics(
    input_path: Path,
    out_dir: Path,
    nine_slice_arg: str = "",
    hover_path: Path | None = None,
) -> UiOpticsReport:
    """
    Deterministic Game UI / HUD / Menu / 9-Slice / Button-Hover Data Optics.
    """
    pil_full = _open_pil_rgba_u8(input_path)
    full_w, full_h = pil_full.size
    aspect = float(full_w) / float(max(1, full_h))
    # Only treat full-screen viewport/HUD layouts (>= 1280x500, not standalone buttons/9-slice sprites) as ultrawide monitors
    is_ultrawide = bool(aspect > 2.05 and full_w >= 1280 and full_h >= 500 and not nine_slice_arg and hover_path is None)

    # Centered 16:9 safe-zone horizontal pixel bounds on the native frame
    if aspect > (16.0 / 9.0) + 0.05:
        safe_w_full = int(round(full_h * (16.0 / 9.0)))
        safe_x0_full = (full_w - safe_w_full) // 2
        safe_x1_full = safe_x0_full + safe_w_full
    else:
        safe_x0_full, safe_x1_full = 0, full_w

    # Working resolution for fast whole-screen perceptual & backdrop analysis (up to 1920 wide)
    work_max = 1920
    if max(full_w, full_h) > work_max:
        sc = work_max / float(max(full_w, full_h))
        work_w = max(64, int(round(full_w * sc)))
        work_h = max(64, int(round(full_h * sc)))
        pil_work = pil_full.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_w, work_h = full_w, full_h
        pil_work = pil_full

    rgba = np.array(pil_work, dtype=np.float32) / 255.0
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    has_alpha = bool(
        float(alpha.min()) < 0.85
        and (float(np.mean(alpha < 0.90)) > 0.001 or int(np.sum(alpha < 0.90)) >= 4)
    )

    lum_ui = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    grad_ui = np.hypot(ndimage.sobel(lum_ui, 1) * 0.125, ndimage.sobel(lum_ui, 0) * 0.125)
    grad_alpha = np.hypot(ndimage.sobel(alpha, 1) * 0.125, ndimage.sobel(alpha, 0) * 0.125) if has_alpha else np.zeros_like(grad_ui)
    comb_edge = np.maximum(grad_ui, grad_alpha)

    if has_alpha:
        ink_mask = alpha >= 0.10
        solid_ink = alpha >= 0.50
        if np.any(solid_ink):
            thr_e = float(np.percentile(comb_edge[solid_ink], 70)) if int(np.sum(solid_ink)) >= 32 else 0.05
            stroke_mask = solid_ink & (comb_edge >= max(0.04, thr_e))
        else:
            stroke_mask = np.zeros_like(ink_mask, dtype=bool)
        if not np.any(stroke_mask) and np.any(ink_mask):
            thr_ink = float(np.percentile(comb_edge[ink_mask], 70)) if int(np.sum(ink_mask)) >= 32 else 0.02
            edge_ink = ink_mask & (comb_edge >= max(0.015, thr_ink))
            stroke_mask = edge_ink if np.any(edge_ink) else ink_mask
    else:
        # Opaque menu / HUD screenshot: segment non-backdrop UI ink + sharp text/widget strokes
        ink_mask = _segment_2d_subject_mask(rgba)
        if float(np.mean(ink_mask)) > 0.92:
            # Full-bleed 3D gameplay screenshot with HUD overlaid: use high-frequency crisp UI edges as HUD ink proxy
            thr_hud = max(0.08, float(np.percentile(comb_edge, 90)))
            ink_mask = comb_edge >= thr_hud
        thr_e = float(np.percentile(comb_edge[ink_mask], 68)) if int(np.sum(ink_mask)) >= 32 else 0.06
        stroke_mask = ink_mask & (comb_edge >= max(0.05, thr_e))
        if not np.any(stroke_mask) and np.any(ink_mask):
            stroke_mask = ink_mask

    is_empty_ui = not bool(np.any(ink_mask))

    # 1. Ultrawide 16:9 Safe-Zone & Outer Bezel Overscan Clipping Check
    sx0_w = int(round(safe_x0_full * work_w / float(full_w)))
    sx1_w = int(round(safe_x1_full * work_w / float(full_w)))
    total_ink_px = max(1, int(np.sum(ink_mask)))
    if is_ultrawide:
        wing_mask = np.zeros_like(ink_mask)
        wing_mask[:, :sx0_w] = True
        wing_mask[:, sx1_w:] = True
        wing_ink_pct = 100.0 * float(np.sum(ink_mask & wing_mask)) / float(total_ink_px)
    else:
        wing_ink_pct = 0.0

    # Screen-edge clipping (only flag on HUD/menu layouts when not evaluating a standalone 0-margin 9-slice asset)
    clipped_edges: list[str] = []
    if not nine_slice_arg:
        pad_px = 2
        if np.any(stroke_mask[:pad_px, :]):
            clipped_edges.append("top")
        if np.any(stroke_mask[work_h - pad_px :, :]):
            clipped_edges.append("bottom")
        if np.any(stroke_mask[:, :pad_px]):
            clipped_edges.append("left")
        if np.any(stroke_mask[:, work_w - pad_px :]):
            clipped_edges.append("right")

    # 2. Worst-Case Live-Backdrop Readability (3 World Plates when RGBA layer, else direct capture contrast)
    plates = _synthesize_world_plates(work_h, work_w)
    if has_alpha:
        a3 = alpha[:, :, None]
        comp_dark = rgb * a3 + plates["dark"] * (1.0 - a3)
        comp_snow = rgb * a3 + plates["snow"] * (1.0 - a3)
        comp_noisy = rgb * a3 + plates["noisy"] * (1.0 - a3)
        if is_empty_ui:
            wcag_dark = 1.0
            wcag_snow = 1.0
            wcag_noisy = 1.0
        else:
            wcag_dark = _local_9x9_wcag_at_strokes(comp_dark, stroke_mask, rgb, alpha, plates["dark"])
            wcag_snow = _local_9x9_wcag_at_strokes(comp_snow, stroke_mask, rgb, alpha, plates["snow"])
            wcag_noisy = _local_9x9_wcag_at_strokes(comp_noisy, stroke_mask, rgb, alpha, plates["noisy"])
    else:
        comp_dark = rgb
        comp_snow = rgb
        comp_noisy = rgb
        direct_wcag = 1.0 if is_empty_ui else _local_9x9_wcag_at_strokes(rgb, stroke_mask)
        wcag_dark = direct_wcag
        wcag_snow = direct_wcag
        wcag_noisy = direct_wcag

    worst_wcag = min(wcag_dark, wcag_snow, wcag_noisy)

    flags: list[str] = []
    warns: list[str] = []

    if is_empty_ui:
        flags.append("EMPTY_BLANK_UI (0 foreground UI ink pixels detected)")

    if is_ultrawide and wing_ink_pct > 1.5:
        flags.append(
            f"ULTRAWIDE_16X9_SAFE_ZONE_VIOLATION ({wing_ink_pct:.1f}% of UI ink sits outside centered 16:9 safe zone [{safe_x0_full}..{safe_x1_full} px])"
        )
    elif is_ultrawide and wing_ink_pct > 0.25:
        warns.append(f"MINOR_ULTRAWIDE_WING_BLEED ({wing_ink_pct:.2f}% UI ink outside 16:9 safe zone)")

    if clipped_edges:
        warns.append(f"UI_STROKES_TOUCH_SCREEN_BEZEL ({','.join(clipped_edges)} <= 2px from edge)")

    if not is_empty_ui:
        if has_alpha:
            if wcag_snow < 2.2:
                flags.append(
                    f"UNREADABLE_UI_OVER_BRIGHT_SNOW_BACKDROP (p25 local WCAG {wcag_snow:.2f}:1 < 2.2:1; add dark scrim, outline, or drop shadow)"
                )
            elif wcag_snow < 3.2:
                warns.append(f"LOW_CONTRAST_OVER_BRIGHT_BACKDROP (p25 local WCAG {wcag_snow:.2f}:1 < 3.2:1)")

            if wcag_dark < 2.2:
                flags.append(f"UNREADABLE_UI_OVER_DARK_BACKDROP (p25 local WCAG {wcag_dark:.2f}:1 < 2.2:1)")
            elif wcag_dark < 3.2:
                warns.append(f"LOW_CONTRAST_OVER_DARK_BACKDROP (p25 local WCAG {wcag_dark:.2f}:1 < 3.2:1)")

            if wcag_noisy < 2.2:
                flags.append(f"UNREADABLE_UI_OVER_NOISY_GAMEPLAY_CLUTTER (p25 local WCAG {wcag_noisy:.2f}:1 < 2.2:1)")
        else:
            if worst_wcag < 2.2:
                flags.append(f"LOW_UI_STROKE_CONTRAST (p25 local WCAG {worst_wcag:.2f}:1 < 2.2:1)")

    # 3. Optional 9-Slice Stretch-Band Smear Audit (--nine-slice L,T,R,B)
    ns_metric: NineSliceMetric | None = None
    ns_preview_pil: Image.Image | None = None
    if nine_slice_arg:
        parts = [float(x.strip()) for x in nine_slice_arg.split(",") if x.strip()]
        if len(parts) != 4 or not all(math.isfinite(v) for v in parts):
            raise ValueError("--nine-slice must be 4 finite comma-separated numbers: L,T,R,B (pixels or 0..0.49 fractions)")
        if all(0.0 <= v < 0.5 for v in parts) and any(0.0 < v < 1.0 for v in parts):
            ml = int(round(parts[0] * full_w))
            mt = int(round(parts[1] * full_h))
            mr = int(round(parts[2] * full_w))
            mb = int(round(parts[3] * full_h))
        else:
            ml, mt, mr, mb = [int(round(v)) for v in parts]

        if ml < 0 or mt < 0 or mr < 0 or mb < 0:
            raise ValueError(f"--nine-slice margins must be >= 0, got L={ml}, T={mt}, R={mr}, B={mb}")
        if ml + mr >= full_w or mt + mb >= full_h:
            raise ValueError(
                f"--nine-slice margins exceed image bounds ({full_w}x{full_h}): "
                f"L+R={ml + mr} (must be < {full_w}), T+B={mt + mb} (must be < {full_h})"
            )

        full_arr = np.array(pil_full, dtype=np.float32) / 255.0
        # Premultiply RGB by alpha so hidden RGB garbage under alpha == 0 never inflates stretch-band gradients
        full_pm = full_arr.copy()
        full_pm[:, :, :3] *= full_pm[:, :, 3:4]
        x0_s, x1_s = ml, full_w - mr
        y0_s, y1_s = mt, full_h - mb

        # Measure worst-scanline pixel-to-pixel variation along the top & bottom stretchable molding strips
        # (a clean horizontal 9-slice molding has ~0.000 dI/dx on every row; rivets/scrollwork spike individual scanlines!)
        h_row_means: list[float] = []
        if mt > 0 and x1_s > x0_s + 1:
            h_row_means.extend(np.mean(np.abs(np.diff(full_pm[:mt, x0_s:x1_s, :], axis=1)), axis=(1, 2)).tolist())
        if mb > 0 and x1_s > x0_s + 1:
            h_row_means.extend(np.mean(np.abs(np.diff(full_pm[full_h - mb :, x0_s:x1_s, :], axis=1)), axis=(1, 2)).tolist())
        h_grad = float(max(h_row_means)) if h_row_means else 0.0

        # Measure worst-column pixel-to-pixel variation along the left & right stretchable molding strips
        v_col_means: list[float] = []
        if ml > 0 and y1_s > y0_s + 1:
            v_col_means.extend(np.mean(np.abs(np.diff(full_pm[y0_s:y1_s, :ml, :], axis=0)), axis=(0, 2)).tolist())
        if mr > 0 and y1_s > y0_s + 1:
            v_col_means.extend(np.mean(np.abs(np.diff(full_pm[y0_s:y1_s, full_w - mr :, :], axis=0)), axis=(0, 2)).tolist())
        v_grad = float(max(v_col_means)) if v_col_means else 0.0

        c_grad = 0.0
        if x1_s > x0_s + 1 and y1_s > y0_s + 1:
            center_patch = full_pm[y0_s:y1_s, x0_s:x1_s, :]
            c_grad = 0.5 * float(np.mean(np.abs(np.diff(center_patch, axis=0))) + np.mean(np.abs(np.diff(center_patch, axis=1))))

        ns_metric = NineSliceMetric(
            margins_px=[ml, mt, mr, mb],
            horiz_stretch_band_grad=round(h_grad, 4),
            vert_stretch_band_grad=round(v_grad, 4),
            center_fill_grad=round(c_grad, 4),
        )
        if h_grad > 0.045:
            flags.append(
                f"NINE_SLICE_HORIZ_STRETCH_SMEAR (top/bottom stretch band dI/dx={h_grad:.3f} > 0.045; ornaments entered columns [{ml}..{full_w - mr}])"
            )
        elif h_grad > 0.022:
            warns.append(f"NINE_SLICE_HORIZ_BAND_TEXTURE_VARIATION (dI/dx={h_grad:.3f}; check UMG stretch preview)")

        if v_grad > 0.045:
            flags.append(
                f"NINE_SLICE_VERT_STRETCH_SMEAR (left/right stretch band dI/dy={v_grad:.3f} > 0.045; ornaments entered rows [{mt}..{full_h - mb}])"
            )
        elif v_grad > 0.022:
            warns.append(f"NINE_SLICE_VERT_BAND_TEXTURE_VARIATION (dI/dy={v_grad:.3f}; check UMG stretch preview)")

        sim_w = max(ml + mr + 64, min(960, int(round(full_w * 2.5))))
        sim_h = max(mt + mb + 64, min(540, int(round(full_h * 1.45))))
        ns_preview_pil = _simulate_nine_slice_stretch(pil_full, (ml, mt, mr, mb), sim_w, sim_h)

    # 4. Optional Button / Control Hover-Focus Visibility & Layout Jitter Audit (--hover <hover.png>)
    hov_metric: HoverStateMetric | None = None
    hov_pil_work: Image.Image | None = None
    if hover_path is not None:
        pil_hov_full = _open_pil_rgba_u8(hover_path)
        if pil_hov_full.size != (full_w, full_h):
            pil_hov_full = pil_hov_full.resize((full_w, full_h), Image.Resampling.BILINEAR)
        hov_pil_work = pil_hov_full.resize((work_w, work_h), Image.Resampling.BILINEAR) if (work_w, work_h) != (full_w, full_h) else pil_hov_full
        rgba_h = np.array(hov_pil_work, dtype=np.float32) / 255.0

        # Composite both over dark HUD backdrop before CIE LAB Delta-E so alpha glow changes register cleanly
        bg_btn = np.array([0.12, 0.13, 0.16], dtype=np.float32)[None, None, :]
        c_norm = rgb * rgba[:, :, 3:4] + bg_btn * (1.0 - rgba[:, :, 3:4])
        c_hov = rgba_h[:, :, :3] * rgba_h[:, :, 3:4] + bg_btn * (1.0 - rgba_h[:, :, 3:4])
        de_hov = np.linalg.norm(_srgb_to_lab_d65(c_hov) - _srgb_to_lab_d65(c_norm), axis=2)

        active_u = ink_mask | (rgba_h[:, :, 3] >= 0.10 if has_alpha else _segment_2d_subject_mask(rgba_h))
        p95_de = float(np.percentile(de_hov[active_u], 95)) if np.any(active_u) else 0.0
        chg_pct = 100.0 * float(np.sum(active_u & (de_hov > 5.0))) / float(max(1, int(np.sum(active_u))))

        # Sub-region interior glyph jitter detection across dx, dy in [-5..+5] px on full-res (capped 1024)
        j_max = 1024
        if max(full_w, full_h) > j_max:
            jsc = j_max / float(max(full_w, full_h))
            jw, jh = max(32, int(round(full_w * jsc))), max(32, int(round(full_h * jsc)))
            n_j = np.array(pil_full.resize((jw, jh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            h_j = np.array(pil_hov_full.resize((jw, jh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        else:
            jw, jh = full_w, full_h
            n_j = np.array(pil_full, dtype=np.float32) / 255.0
            h_j = np.array(pil_hov_full, dtype=np.float32) / 255.0

        # Composite over bg_btn using alpha before Sobel so shifted transparent icons register cleanly
        n_j_comp = n_j[:, :, :3] * n_j[:, :, 3:4] + bg_btn * (1.0 - n_j[:, :, 3:4])
        h_j_comp = h_j[:, :, :3] * h_j[:, :, 3:4] + bg_btn * (1.0 - h_j[:, :, 3:4])

        # Erode outer border by 14% so button frame glow doesn't mask interior label/icon shift!
        pad_x, pad_y = max(4, int(jw * 0.14)), max(4, int(jh * 0.18))
        ln = 0.2126 * n_j_comp[:, :, 0] + 0.7152 * n_j_comp[:, :, 1] + 0.0722 * n_j_comp[:, :, 2]
        lh = 0.2126 * h_j_comp[:, :, 0] + 0.7152 * h_j_comp[:, :, 1] + 0.0722 * h_j_comp[:, :, 2]
        en = np.hypot(ndimage.sobel(ln, 1), ndimage.sobel(ln, 0))[pad_y : jh - pad_y, pad_x : jw - pad_x]
        eh_full = np.hypot(ndimage.sobel(lh, 1), ndimage.sobel(lh, 0))

        best_dx, best_dy = 0, 0
        zero_corr = 1.0
        best_corr = -1.0
        if en.size >= 64 and float(np.std(en)) > 1e-3:
            en_zm = en - float(np.mean(en))
            en_norm = float(np.linalg.norm(en_zm))
            for dy in range(-5, 6):
                for dx in range(-5, 6):
                    ys0, ys1 = pad_y + dy, jh - pad_y + dy
                    xs0, xs1 = pad_x + dx, jw - pad_x + dx
                    if ys0 < 0 or xs0 < 0 or ys1 > jh or xs1 > jw:
                        continue
                    sub_h = eh_full[ys0:ys1, xs0:xs1]
                    sh_zm = sub_h - float(np.mean(sub_h))
                    denom = en_norm * float(np.linalg.norm(sh_zm))
                    c = float(np.sum(en_zm * sh_zm) / denom) if denom > 1e-6 else 0.0
                    if dx == 0 and dy == 0:
                        zero_corr = c
                    if c > best_corr:
                        best_corr = c
                        best_dx, best_dy = dx, dy

        if best_corr < zero_corr + 0.06:
            best_dx, best_dy = 0, 0

        # Re-evaluate hover CIE LAB Delta-E on the interior after undoing any label jitter shift (edge-clamped,
        # never toroidal np.roll) while preserving outer border pixels so frame focus-bars/glows remain intact!
        if best_dx != 0 or best_dy != 0:
            w_dx = int(round(best_dx * work_w / float(jw)))
            w_dy = int(round(best_dy * work_h / float(jh)))
            ys_clamped = np.clip(np.arange(work_h) + w_dy, 0, work_h - 1)
            xs_clamped = np.clip(np.arange(work_w) + w_dx, 0, work_w - 1)
            c_hov_aligned = c_hov[ys_clamped[:, None], xs_clamped[None, :]]
            de_hov_clean = de_hov.copy()
            w_pad_x, w_pad_y = max(4, int(work_w * 0.14)), max(4, int(work_h * 0.18))
            if work_h > 2 * w_pad_y and work_w > 2 * w_pad_x:
                de_aligned = np.linalg.norm(_srgb_to_lab_d65(c_hov_aligned) - _srgb_to_lab_d65(c_norm), axis=2)
                de_hov_clean[w_pad_y : work_h - w_pad_y, w_pad_x : work_w - w_pad_x] = np.minimum(
                    de_hov[w_pad_y : work_h - w_pad_y, w_pad_x : work_w - w_pad_x],
                    de_aligned[w_pad_y : work_h - w_pad_y, w_pad_x : work_w - w_pad_x],
                )
            p95_de = float(np.percentile(de_hov_clean[active_u], 95)) if np.any(active_u) else 0.0
            chg_pct = 100.0 * float(np.sum(active_u & (de_hov_clean > 5.0))) / float(max(1, int(np.sum(active_u))))

        native_dx = int(round(best_dx * full_w / float(jw)))
        native_dy = int(round(best_dy * full_h / float(jh)))
        hov_metric = HoverStateMetric(
            hover_path=str(hover_path),
            hover_p95_delta_e=round(p95_de, 2),
            hover_changed_ink_pct=round(chg_pct, 2),
            glyph_jitter_dx_dy_px=[native_dx, native_dy],
            zero_lag_edge_corr=round(zero_corr, 4),
        )
        if p95_de < 7.5 or chg_pct < 1.0:
            flags.append(
                f"WEAK_HOVER_OR_GAMEPAD_FOCUS_STATE (p95 dE {p95_de:.1f}, changed {chg_pct:.1f}%; controller focus hard to spot)"
            )
        if abs(native_dx) >= 1 or abs(native_dy) >= 1:
            warns.append(f"HOVER_LABEL_OR_ICON_JITTER ({native_dx:+d}x, {native_dy:+d}y px shift between Normal and Hovered)")

    status = "FAIL" if flags else ("WARN" if warns else "PASS")
    rep = UiOpticsReport(
        status=status,
        mode="ui",
        input_path=str(input_path),
        native_resolution=[full_w, full_h],
        aspect_ratio=round(aspect, 4),
        is_ultrawide=is_ultrawide,
        has_alpha_layer=has_alpha,
        safe_zone_16x9_x_bounds_px=[safe_x0_full, safe_x1_full],
        ultrawide_wing_ink_pct=round(wing_ink_pct, 2),
        screen_border_clipped_edges=clipped_edges,
        local_wcag_p25_dark_plate=round(wcag_dark, 2),
        local_wcag_p25_snow_plate=round(wcag_snow, 2),
        local_wcag_p25_noisy_plate=round(wcag_noisy, 2),
        worst_backdrop_wcag_p25=round(worst_wcag, 2),
        nine_slice=ns_metric,
        hover_state=hov_metric,
        flags=flags,
        warnings=warns,
    )

    # -----------------------------------------------------------------------
    # Assemble `qa_ui_optics_strip.png` (1536 wide, 2-Row Diagnostic Sheet):
    #   Row 1: Overview Layout + Centered 16:9 Safe-Zone Overlay (left) | 1:1 Native-Res Text/Control Crops (right)
    #   Row 2: 3 Worst-Case Gameplay Backdrop Plates (Dark | Bright Snow | Noisy Clutter, OR 9-Slice Stretch / Hover)
    # -----------------------------------------------------------------------
    sheet_w = 1536
    bh_hdr = 58
    r1_h = 420
    r2_h = 360
    canvas = Image.new("RGB", (sheet_w, bh_hdr + r1_h + r2_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    # Row 1 Left (960 x 420): Full-Frame Overview + 16:9 Safe-Zone Wings
    ov_w = 960
    ov_panel = Image.new("RGB", (ov_w, r1_h), (26, 29, 35))
    dov = ImageDraw.Draw(ov_panel)
    fit_sc = min((ov_w - 24) / float(work_w), (r1_h - 46) / float(work_h))
    disp_w = max(32, int(round(work_w * fit_sc)))
    disp_h = max(32, int(round(work_h * fit_sc)))
    ox0 = (ov_w - disp_w) // 2
    oy0 = 32 + (r1_h - 40 - disp_h) // 2

    ov_comp = np.clip(rgb * alpha[:, :, None] + np.array([0.14, 0.16, 0.20])[None, None, :] * (1.0 - alpha[:, :, None]), 0.0, 1.0)
    ov_img = Image.fromarray((ov_comp * 255.0).astype(np.uint8)).resize((disp_w, disp_h), Image.Resampling.BILINEAR)
    ov_panel.paste(ov_img, (ox0, oy0))
    dov.rectangle((ox0 - 1, oy0 - 1, ox0 + disp_w, oy0 + disp_h), outline=(95, 105, 120), width=1)

    if is_ultrawide:
        gx0 = ox0 + int(round(safe_x0_full * disp_w / float(full_w)))
        gx1 = ox0 + int(round(safe_x1_full * disp_w / float(full_w)))
        wing_col = (245, 70, 70) if wing_ink_pct > 1.5 else (65, 225, 125)
        dov.line((gx0, oy0, gx0, oy0 + disp_h), fill=wing_col, width=2)
        dov.line((gx1, oy0, gx1, oy0 + disp_h), fill=wing_col, width=2)
        dov.text((gx0 + 6, oy0 + 6), "16:9 CENTER SAFE ZONE", fill=wing_col)
        if wing_ink_pct > 0.0:
            dov.text((ox0 + 6, oy0 + 6), f"WING INK: {wing_ink_pct:.1f}%", fill=wing_col)

    if ns_metric is not None:
        ml, mt, mr, mb = ns_metric.margins_px
        lx = ox0 + int(round(ml * disp_w / float(full_w)))
        rx = ox0 + int(round((full_w - mr) * disp_w / float(full_w)))
        ty = oy0 + int(round(mt * disp_h / float(full_h)))
        by = oy0 + int(round((full_h - mb) * disp_h / float(full_h)))
        for xline in (lx, rx):
            dov.line((xline, oy0, xline, oy0 + disp_h), fill=(80, 220, 250), width=1)
        for yline in (ty, by):
            dov.line((ox0, yline, ox0 + disp_w, yline), fill=(80, 220, 250), width=1)

    dov.text(
        (12, 8),
        f"1. LAYOUT & SAFE-ZONE OVERVIEW ({full_w}X{full_h}, ASPECT {aspect:.2f}" + (" ULTRAWIDE)" if is_ultrawide else ")"),
        fill=(238, 242, 248),
    )
    canvas.paste(ov_panel, (0, bh_hdr))

    # Row 1 Right (576 x 420): Up to 4 Native 1:1 Pixel-Fidelity Detail Crops (Defeats VLM Downscale Blur!)
    cr_w = sheet_w - ov_w  # 576
    cr_panel = Image.new("RGB", (cr_w, r1_h), (22, 25, 30))
    dcr = ImageDraw.Draw(cr_panel)
    dcr.text((12, 8), "2. 1:1 NATIVE PIXEL DETAIL CROPS (NO VLM BLUR)", fill=(238, 242, 248))

    tile_cw, tile_ch = 268, 176
    density = ndimage.uniform_filter(comb_edge, size=25, mode="constant")
    picked_centers_full: list[tuple[int, int]] = []
    dens_work = density.copy()
    for _ in range(4):
        idx_max = int(np.argmax(dens_work))
        wy, wx = divmod(idx_max, work_w)
        if dens_work[wy, wx] <= 1e-4:
            break
        fx = int(round(wx * full_w / float(work_w)))
        fy = int(round(wy * full_h / float(work_h)))
        picked_centers_full.append((fx, fy))
        # Suppress neighborhood so next crop picks a distinct widget/label cluster
        sup_rx = max(12, int(round(tile_cw * work_w / float(max(1, full_w)) * 0.85)))
        sup_ry = max(12, int(round(tile_ch * work_h / float(max(1, full_h)) * 0.85)))
        dens_work[max(0, wy - sup_ry) : min(work_h, wy + sup_ry), max(0, wx - sup_rx) : min(work_w, wx + sup_rx)] = 0.0

    for c_i, (fx, fy) in enumerate(picked_centers_full):
        cx0 = max(0, min(max(0, full_w - tile_cw), fx - tile_cw // 2))
        cy0 = max(0, min(max(0, full_h - tile_ch), fy - tile_ch // 2))
        cx1 = min(full_w, cx0 + tile_cw)
        cy1 = min(full_h, cy0 + tile_ch)
        sub_rgba = pil_full.crop((cx0, cy0, cx1, cy1))
        arr_s = np.array(sub_rgba, dtype=np.float32) / 255.0
        comp_s = np.clip(arr_s[:, :, :3] * arr_s[:, :, 3:4] + 0.15 * (1.0 - arr_s[:, :, 3:4]), 0.0, 1.0)
        sub_rgb = Image.fromarray((comp_s * 255.0).astype(np.uint8))
        # If source asset itself is smaller than tile_cw x tile_ch, show 2x nearest pixel zoom!
        if sub_rgb.size[0] < tile_cw // 2 and sub_rgb.size[1] < tile_ch // 2:
            sub_rgb = sub_rgb.resize((min(tile_cw, sub_rgb.size[0] * 2), min(tile_ch, sub_rgb.size[1] * 2)), Image.Resampling.NEAREST)
        px = 12 + (c_i % 2) * (tile_cw + 14)
        py = 34 + (c_i // 2) * (tile_ch + 16)
        cr_panel.paste(sub_rgb, (px, py))
        dcr.rectangle((px - 1, py - 1, px + sub_rgb.size[0], py + sub_rgb.size[1]), outline=(85, 95, 110), width=1)
        dcr.text((px + 4, py + 4), f"@{cx0},{cy0}", fill=(195, 225, 250))

    canvas.paste(cr_panel, (ov_w, bh_hdr))

    # Row 2 (3 panels x 512 x 360):
    pw2 = 512
    y_r2 = bh_hdr + r1_h
    r2_panels: list[Image.Image] = []

    def _fit_onto_panel(rgb_arr_01: np.ndarray, title: str, badge_col: tuple[int, int, int]) -> Image.Image:
        p = Image.new("RGB", (pw2, r2_h), (24, 27, 32))
        dp = ImageDraw.Draw(p)
        sc2 = min((pw2 - 20) / float(rgb_arr_01.shape[1]), (r2_h - 42) / float(rgb_arr_01.shape[0]))
        dw2 = max(24, int(round(rgb_arr_01.shape[1] * sc2)))
        dh2 = max(24, int(round(rgb_arr_01.shape[0] * sc2)))
        im2 = Image.fromarray((np.clip(rgb_arr_01, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((dw2, dh2), Image.Resampling.BILINEAR)
        p.paste(im2, ((pw2 - dw2) // 2, 30 + (r2_h - 36 - dh2) // 2))
        dp.text((10, 8), title, fill=badge_col)
        return p

    r2_panels.append(
        _fit_onto_panel(
            comp_dark,
            f"3. DARK DUNGEON PLATE (WCAG p25 {wcag_dark:.1f}:1)",
            (90, 235, 135) if wcag_dark >= 3.2 else (245, 95, 95),
        )
    )
    r2_panels.append(
        _fit_onto_panel(
            comp_snow,
            f"4. BRIGHT SNOW/SKY PLATE (WCAG p25 {wcag_snow:.1f}:1)",
            (90, 235, 135) if wcag_snow >= 3.2 else (245, 95, 95),
        )
    )

    if ns_preview_pil is not None and ns_metric is not None:
        ns_arr = np.array(ns_preview_pil, dtype=np.float32) / 255.0
        ns_comp = ns_arr[:, :, :3] * ns_arr[:, :, 3:4] + 0.16 * (1.0 - ns_arr[:, :, 3:4])
        ok_ns = ns_metric.horiz_stretch_band_grad <= 0.045 and ns_metric.vert_stretch_band_grad <= 0.045
        r2_panels.append(
            _fit_onto_panel(
                ns_comp,
                f"5. 9-SLICE 2.5X UMG STRETCH (dX {ns_metric.horiz_stretch_band_grad:.3f} dY {ns_metric.vert_stretch_band_grad:.3f})",
                (90, 235, 135) if ok_ns else (245, 95, 95),
            )
        )
    elif hov_pil_work is not None and hov_metric is not None:
        ha = np.array(hov_pil_work, dtype=np.float32) / 255.0
        hc = ha[:, :, :3] * ha[:, :, 3:4] + 0.14 * (1.0 - ha[:, :, 3:4])
        ok_hv = (
            hov_metric.hover_p95_delta_e >= 7.5
            and hov_metric.hover_changed_ink_pct >= 1.0
            and hov_metric.glyph_jitter_dx_dy_px == [0, 0]
        )
        r2_panels.append(
            _fit_onto_panel(
                hc,
                f"5. HOVER FOCUS (dE {hov_metric.hover_p95_delta_e:.1f} | JITTER {hov_metric.glyph_jitter_dx_dy_px[0]:+d},{hov_metric.glyph_jitter_dx_dy_px[1]:+d}PX)",
                (90, 235, 135) if ok_hv else (245, 185, 65),
            )
        )
    else:
        r2_panels.append(
            _fit_onto_panel(
                comp_noisy,
                f"5. NOISY CLUTTER PLATE (WCAG p25 {wcag_noisy:.1f}:1)",
                (90, 235, 135) if wcag_noisy >= 2.5 else (245, 95, 95),
            )
        )

    for idx_p, pnl in enumerate(r2_panels):
        canvas.paste(pnl, (idx_p * pw2, y_r2))

    st_col = (60, 230, 110) if status == "PASS" else ((245, 195, 55) if status == "WARN" else (245, 80, 80))
    draw.text(
        (14, 8),
        f"DATA OPTICS (UI / MENU / HUD): {status} | {full_w}X{full_h} | WING INK: {wing_ink_pct:.1f}% | WORST PLATE WCAG p25: {worst_wcag:.2f}:1",
        fill=st_col,
    )
    draw.text(
        (14, 29),
        f"FLAGS: {len(flags)} ({'; '.join(flags[:2]) or 'NONE'}) | WARNINGS: {len(warns)}",
        fill=(210, 218, 228),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "qa_ui_optics_strip.png"
    canvas.save(out_png)
    rep.contact_sheet_path = str(out_png)
    (out_dir / "artcraft_optics_report.json").write_text(_dumps_json(asdict(rep)), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Data Optics for MaterialCraft, TextureCraft, VectorCraft, 2D I2I Edit-Drift, Multiview Turnarounds, and Game UI/Menus"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["material", "texture", "vector", "edit_drift", "turnaround", "ui"],
        help="Data Optics inspection lens",
    )
    parser.add_argument("--dir", "--input-dir", dest="dir", default="", help="Folder of exported PBR maps (for --mode material or --mode texture)")
    parser.add_argument("--mesh", default="", help="3D mesh path (.glb/.fbx/.obj) for --mode texture active-UV & seam-normal optics")
    parser.add_argument("--material", default="", help="Optional material / Texture Set / slug filter for multi-material meshes or multi-material folders")
    parser.add_argument("--no-tile-x", action="store_true", default=False, help="Skip horizontal (U/X) periodic wrap-seam check (for --mode material)")
    parser.add_argument("--no-tile-y", action="store_true", default=False, help="Skip vertical (V/Y) periodic wrap-seam check (for --mode material)")
    parser.add_argument("--mask", default="", help="Optional exported layer mask PNG (from TextureCraft `mask.export`)")
    parser.add_argument("--input", default="", help="Input PNG icon/artboard/HUD/menu/frame (for --mode vector or --mode ui)")
    parser.add_argument("--nine-slice", default="", help="Optional 9-slice margins L,T,R,B in pixels or 0..0.49 fractions (for --mode ui)")
    parser.add_argument("--hover", default="", help="Optional Hovered/Focused widget state PNG (for --mode ui focus contrast & jitter audit)")
    parser.add_argument("--before", default="", help="Anchor/Before 2D image path (for --mode edit_drift)")
    parser.add_argument("--after", default="", help="Edited/After 2D image path (for --mode edit_drift)")
    parser.add_argument(
        "--max-mutated-pct",
        type=float,
        default=100.0,
        help="Optional max allowed percent of foreground with CIE LAB dE > 6 before flagging collateral drift (e.g. 35 for localized edits)",
    )
    parser.add_argument("--front", default="", help="Front 0-deg image path (for --mode turnaround)")
    parser.add_argument("--side", default="", help="Left/Right 90-deg image path (for --mode turnaround)")
    parser.add_argument("--back", default="", help="Optional Back 180-deg image path (for --mode turnaround)")
    parser.add_argument("--right", default="", help="Optional Right 90-deg image path, compared with --side (for --mode turnaround)")
    parser.add_argument("--out-dir", default="", help="Output directory for JSON report and diagnostic strip PNG")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 when status == FAIL")
    args = parser.parse_args()

    def _require_dir(p: Path, flag_name: str) -> Path:
        if not p.is_dir():
            raise ValueError(f"{flag_name} does not exist or is not a directory: {p}")
        return p

    def _require_file(p: Path, flag_name: str) -> Path:
        if not p.is_file():
            raise ValueError(f"{flag_name} does not exist or is not a file: {p}")
        return p

    try:
        if args.mode == "material":
            if not args.dir:
                sys.stderr.write("ERROR: --mode material requires --dir <outputs_export_folder>\n")
                return 2
            in_dir = _require_dir(Path(args.dir).resolve(), "--dir")
            out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_mat_{in_dir.name}").resolve()
            rep: Any = run_material_optics(
                in_dir,
                out_dir,
                material_filter=args.material,
                tile_x=not args.no_tile_x,
                tile_y=not args.no_tile_y,
            )

        elif args.mode == "texture":
            if not args.dir or not args.mesh:
                sys.stderr.write("ERROR: --mode texture requires --dir <textures_export_folder> and --mesh <model.glb>\n")
                return 2
            in_dir = _require_dir(Path(args.dir).resolve(), "--dir")
            mesh_p = _require_file(Path(args.mesh).resolve(), "--mesh")
            mask_p = Path(args.mask).resolve() if args.mask else None
            out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_tex_{mesh_p.stem}").resolve()
            rep = run_texture_optics(in_dir, mesh_p, out_dir, mask_p, material_filter=args.material)

        elif args.mode == "vector":
            if not args.input:
                sys.stderr.write("ERROR: --mode vector requires --input <rendered_icon.png>\n")
                return 2
            in_p = _require_file(Path(args.input).resolve(), "--input")
            out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_vec_{in_p.stem}").resolve()
            rep = run_vector_optics(in_p, out_dir)

        elif args.mode == "edit_drift":
            if not args.before or not args.after:
                sys.stderr.write("ERROR: --mode edit_drift requires --before <anchor.png> and --after <edited.png>\n")
                return 2
            if not (math.isfinite(args.max_mutated_pct) and 0.0 <= args.max_mutated_pct <= 100.0):
                raise ValueError(f"--max-mutated-pct must be finite and within [0, 100], got {args.max_mutated_pct}")
            bef_p = _require_file(Path(args.before).resolve(), "--before")
            aft_p = _require_file(Path(args.after).resolve(), "--after")
            out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_drift_{aft_p.stem}").resolve()
            rep = run_edit_drift_optics(bef_p, aft_p, out_dir, max_mutated_pct=float(args.max_mutated_pct))

        elif args.mode == "turnaround":
            if not args.front or not args.side:
                sys.stderr.write("ERROR: --mode turnaround requires --front <01_front.png> and --side <02_left.png>\n")
                return 2
            front_p = _require_file(Path(args.front).resolve(), "--front")
            side_p = _require_file(Path(args.side).resolve(), "--side")
            back_p = _require_file(Path(args.back).resolve(), "--back") if args.back else None
            out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_turn_{front_p.stem}").resolve()
            right_p = _require_file(Path(args.right).resolve(), "--right") if args.right else None
            rep = run_turnaround_optics(front_p, side_p, out_dir, back_p, right_p)

        else:
            if not args.input:
                sys.stderr.write("ERROR: --mode ui requires --input <hud_menu_or_frame.png>\n")
                return 2
            in_p = _require_file(Path(args.input).resolve(), "--input")
            hov_p = _require_file(Path(args.hover).resolve(), "--hover") if args.hover else None
            out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_ui_{in_p.stem}").resolve()
            rep = run_ui_optics(in_p, out_dir, nine_slice_arg=args.nine_slice, hover_path=hov_p)

        rendered_json = _dumps_json(asdict(rep))
    except (OSError, RuntimeError, ValueError, Image.UnidentifiedImageError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2

    print(f"\n=== DATA OPTICS ({args.mode.upper()}) ===")
    print(rendered_json)
    if args.strict and rep.status == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
