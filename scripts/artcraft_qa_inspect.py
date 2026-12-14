"""
GameAssetPipeline — Agent Data Optics for ArtCraft (`MaterialCraft`, `TextureCraft`, `VectorCraft`)

Provides deterministic numerical "forensic lenses" + diagnostic contact strips over outputs cooked
by the installed ArtCraft suite (without forking upstream `storytold/*` binaries or breaking
`artcraft-launcher` auto-updates):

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

  3. `--mode vector` (`VectorCraft` `render_preview` / `file.export.png` icon, badge, or HUD asset):
     - Exact pixel ink bounding box, artboard edge clipping (`clipped_edges`), and center-of-mass balance.
     - WCAG foreground-vs-backdrop contrast ratios over both dark HUD and light parchment/map backdrops.
     - True area-integrated GPU mip downsample audit (`512px -> 64px -> 32px -> 24px`) measuring silhouette
       crispness (catching thin 1pt strokes turning into faint grey fuzz) and counter-hole survival.
     - Outputs `qa_vector_optics_strip.png` (ink bounds + 1:1 & 6x pixel-grid HUD previews on dark & light).

Usage:
  python scripts/artcraft_qa_inspect.py --mode material --dir output/mat_cobble --out-dir output/qa_cobble
  python scripts/artcraft_qa_inspect.py --mode texture --dir output/tex_shield --mesh shield.glb --mask wear_mask.png
  python scripts/artcraft_qa_inspect.py --mode vector --input icon_camp.png --out-dir output/qa_icon_camp
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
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


def load_image_float(path: Path, is_srgb_color: bool = False) -> np.ndarray:
    """
    Load 8-bit, 16-bit, or float32 image into float32 numpy array in [0..1] (shape HxWxC, C in {1,3,4}).
    If `is_srgb_color` is True, converts sRGB display values into scene-linear reflectance.
    """
    img = Image.open(path)
    arr_raw = np.array(img)

    if arr_raw.dtype == np.uint16:
        arr = arr_raw.astype(np.float32) / 65535.0
    elif arr_raw.dtype == np.int32:
        # PIL sometimes loads 16-bit grayscale PNG (`I`) as int32 [0..65535]
        max_v = float(arr_raw.max()) if arr_raw.size > 0 else 255.0
        denom = 65535.0 if max_v > 255.0 else 255.0
        arr = np.clip(arr_raw.astype(np.float32) / denom, 0.0, 1.0)
    elif arr_raw.dtype == np.uint8:
        arr = arr_raw.astype(np.float32) / 255.0
    else:
        arr = arr_raw.astype(np.float32)

    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim == 3 and arr.shape[2] == 2:
        # Grayscale + Alpha -> expand to RGBA
        arr = np.concatenate([np.repeat(arr[:, :, :1], 3, axis=2), arr[:, :, 1:2]], axis=2)

    if is_srgb_color and arr.shape[2] >= 3:
        arr = arr.copy()
        arr[:, :, :3] = srgb_to_linear(arr[:, :, :3])
    return arr


def discover_pbr_maps(folder: Path) -> dict[str, Path]:
    """Auto-classify exported PBR texture files inside `folder` by semantic usage."""
    exts = {".png", ".tif", ".tiff", ".tga", ".bmp", ".webp", ".jpg", ".jpeg", ".exr"}
    files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])
    found: dict[str, Path] = {}

    patterns: list[tuple[str, tuple[str, ...]]] = [
        ("baseColor", ("basecolor", "base_color", "albedo", "diffuse", "_bc", "_col", "color")),
        ("normal", ("normal", "_norm", "_nrm", "_nor")),
        ("orm", ("_orm", "occlusionroughnessmetallic", "metallicroughness", "_mr")),
        ("roughness", ("roughness", "_rough", "_rgh")),
        ("metallic", ("metallic", "metalness", "_metal", "_met")),
        ("height", ("height", "displacement", "_disp", "_hgt")),
        ("ambientOcclusion", ("ambientocclusion", "ambient_occlusion", "_ao", "occlusion")),
        ("emissive", ("emissive", "emission", "_emit")),
    ]

    for f in files:
        stem = f.stem.lower()
        for key, tokens in patterns:
            if key not in found and any(tok in stem for tok in tokens):
                found[key] = f
                break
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
    if compute_tiling and w >= 16 and h >= 16:
        # Compare periodic wrap jump |col[0] - col[W-1]| to immediate interior neighbor step
        wrap_x = float(np.mean(np.abs(scalar_img[:, 0] - scalar_img[:, -1])))
        inner_x = 0.5 * (
            float(np.mean(np.abs(scalar_img[:, 1] - scalar_img[:, 0])))
            + float(np.mean(np.abs(scalar_img[:, -1] - scalar_img[:, -2])))
        )
        # Add noise floor (0.004) so near-constant smooth channels don't divide by ~0
        rx = (wrap_x + 0.003) / (inner_x + 0.003)

        wrap_y = float(np.mean(np.abs(scalar_img[0, :] - scalar_img[-1, :])))
        inner_y = 0.5 * (
            float(np.mean(np.abs(scalar_img[1, :] - scalar_img[0, :])))
            + float(np.mean(np.abs(scalar_img[-1, :] - scalar_img[-2, :])))
        )
        ry = (wrap_y + 0.003) / (inner_y + 0.003)
        seam_ratio = max(rx, ry)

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
def run_material_optics(in_dir: Path, out_dir: Path) -> MaterialOpticsReport:
    maps = discover_pbr_maps(in_dir)
    rep = MaterialOpticsReport(status="PASS", mode="material", input_dir=str(in_dir))
    if not maps:
        rep.status = "FAIL"
        rep.flags.append(f"NO_PBR_MAPS_FOUND_IN_DIR ({in_dir})")
        return rep

    bc_lin: np.ndarray | None = None
    rough_arr: np.ndarray | None = None
    metal_arr: np.ndarray | None = None
    norm_arr: np.ndarray | None = None
    height_arr: np.ndarray | None = None

    if "baseColor" in maps:
        p = maps["baseColor"]
        rgba = load_image_float(p, is_srgb_color=True)
        bc_lin = rgba[:, :, :3]
        lum = 0.2126 * bc_lin[:, :, 0] + 0.7152 * bc_lin[:, :, 1] + 0.0722 * bc_lin[:, :, 2]
        rep.channels.append(compute_channel_optics("baseColor", p.name, lum, compute_tiling=True))

    if "orm" in maps:
        p = maps["orm"]
        orm = load_image_float(p, is_srgb_color=False)
        if orm.shape[2] >= 3:
            if "ambientOcclusion" not in maps:
                rep.channels.append(compute_channel_optics("ambientOcclusion", f"{p.name}[R]", orm[:, :, 0]))
            if "roughness" not in maps:
                rough_arr = orm[:, :, 1]
                rep.channels.append(compute_channel_optics("roughness", f"{p.name}[G]", rough_arr))
            if "metallic" not in maps:
                metal_arr = orm[:, :, 2]
                rep.channels.append(compute_channel_optics("metallic", f"{p.name}[B]", metal_arr))

    if "roughness" in maps:
        p = maps["roughness"]
        rough_arr = load_image_float(p, is_srgb_color=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("roughness", p.name, rough_arr))

    if "metallic" in maps:
        p = maps["metallic"]
        metal_arr = load_image_float(p, is_srgb_color=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("metallic", p.name, metal_arr))

    if "height" in maps:
        p = maps["height"]
        height_arr = load_image_float(p, is_srgb_color=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("height", p.name, height_arr))

    if "ambientOcclusion" in maps:
        p = maps["ambientOcclusion"]
        ao_arr = load_image_float(p, is_srgb_color=False)[:, :, 0]
        rep.channels.append(compute_channel_optics("ambientOcclusion", p.name, ao_arr))

    if "normal" in maps:
        p = maps["normal"]
        n_raw = load_image_float(p, is_srgb_color=False)[:, :, :3]
        norm_arr = n_raw * 2.0 - 1.0
        n_mag = np.linalg.norm(norm_arr, axis=2)
        xy_tilt = np.hypot(norm_arr[:, :, 0], norm_arr[:, :, 1])
        ch_opt = compute_channel_optics("normal_tilt", p.name, xy_tilt, compute_tiling=True)
        # Check wrap seam directly on nx, ny components too
        wrap_nx = (float(np.mean(np.abs(norm_arr[:, 0, 0] - norm_arr[:, -1, 0]))) + 0.004) / (
            float(np.mean(np.abs(norm_arr[:, 1, 0] - norm_arr[:, 0, 0]))) + 0.004
        )
        wrap_ny = (float(np.mean(np.abs(norm_arr[0, :, 1] - norm_arr[-1, :, 1]))) + 0.004) / (
            float(np.mean(np.abs(norm_arr[1, :, 1] - norm_arr[0, :, 1]))) + 0.004
        )
        ch_opt.tile_wrap_seam_ratio = round(max(ch_opt.tile_wrap_seam_ratio, wrap_nx, wrap_ny), 3)
        rep.channels.append(ch_opt)
        bad_unit = float(np.mean((n_mag < 0.80) | (n_mag > 1.20)) * 100.0)
        if bad_unit > 2.0:
            rep.flags.append(f"INVALID_NON_UNIT_NORMALS ({bad_unit:.1f}% texels outside |N| in 0.8..1.2)")
        if ch_opt.std_dev < 0.010 and ch_opt.max_val < 0.025:
            rep.warnings.append("FLAT_BLANK_NORMAL_MAP (near-zero XY normal relief)")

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
        if metal_arr is not None and metal_arr.shape == lum.shape:
            diel_mask = metal_arr < 0.15
            raw_metal_mask = metal_arr > 0.85
            grey_metal_pct = float(np.mean((metal_arr >= 0.15) & (metal_arr <= 0.85)) * 100.0)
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

    # Panel 1: Roll by (H/2, W/2) so wrap seams intersect dead-center
    shifted = np.roll(np.roll(src_np, panel_sz // 2, axis=0), panel_sz // 2, axis=1)
    p1 = Image.fromarray(shifted)
    d1 = ImageDraw.Draw(p1)
    mid = panel_sz // 2
    # Draw edge-tick markers pointing at the wrap seam cross without covering the center pixels
    for seg in ((0, mid, 26, mid), (panel_sz - 26, mid, panel_sz, mid), (mid, 0, mid, 26), (mid, panel_sz - 26, mid, panel_sz)):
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
    (out_dir / "artcraft_optics_report.json").write_text(json.dumps(asdict(rep), indent=2), encoding="utf-8")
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
    pos=np.array(pos_tris, dtype=np.float32),
    uv=np.array(uv_tris, dtype=np.float32),
    nrm=np.array(norm_tris, dtype=np.float32),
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
        subprocess.run(
            [blender_exe, "--background", "--factory-startup", "--python", str(script_file), "--", str(mesh_path), str(npz_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with np.load(npz_path) as data:
            pos = data["pos"].copy()
            uv = data["uv"].copy()
            nrm = data["nrm"].copy()
            mat_idx = data["mat_idx"].copy()
            mat_names = [str(x) for x in data["mat_names"].tolist()]

    chosen_mat = material_filter.strip()
    # Auto-detect TextureCraft per-Texture-Set export (`<mesh>_<MaterialName>_<Channel>.png`) on multi-material meshes
    if not chosen_mat and len(mat_names) > 1 and map_filenames:
        joined_files = " ".join(f.lower() for f in map_filenames)
        matches = [m for m in mat_names if m and m.lower() in joined_files]
        if len(matches) == 1:
            chosen_mat = matches[0]

    if chosen_mat:
        target_ids = [i for i, m in enumerate(mat_names) if m.lower() == chosen_mat.lower() or chosen_mat.lower() in m.lower()]
        if target_ids:
            keep = np.isin(mat_idx, target_ids)
            if np.any(keep):
                return pos[keep], uv[keep], nrm[keep], mat_names[target_ids[0]]

    return pos, uv, nrm, "ALL"


def _rasterize_uv_mask(uv_tris: np.ndarray, res: int = 512) -> np.ndarray:
    img = Image.new("L", (res, res), 0)
    draw = ImageDraw.Draw(img)
    for tri in uv_tris:
        # Image Y=0 is top; glTF/Blender UV V=0 is bottom -> flip V (`1.0 - v`)
        pts = [(float(u % 1.0) * (res - 1), (1.0 - float(v % 1.0)) * (res - 1)) for u, v in tri]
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
            px = int((float(uv_pt[0]) % 1.0) * (w - 1))
            py = int((1.0 - (float(uv_pt[1]) % 1.0)) * (h - 1))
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
            (float(uv_tris[ta, ia0, 0] % 1.0), 1.0 - float(uv_tris[ta, ia0, 1] % 1.0)),
            (float(uv_tris[ta, ia1, 0] % 1.0), 1.0 - float(uv_tris[ta, ia1, 1] % 1.0)),
            (float(uv_tris[tb, ib0, 0] % 1.0), 1.0 - float(uv_tris[tb, ib0, 1] % 1.0)),
            (float(uv_tris[tb, ib1, 0] % 1.0), 1.0 - float(uv_tris[tb, ib1, 1] % 1.0)),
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
    maps = discover_pbr_maps(in_dir)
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

    eval_res = min(1024, max(256, tex_w))
    uv_mask = _rasterize_uv_mask(uv_tris, res=eval_res)
    uv_cov_pct = float(np.mean(uv_mask) * 100.0)

    # Connected UV islands & inter-island minimum gutter distance (scaled to actual texture resolution!)
    labeled, num_islands = ndimage.label(uv_mask)
    min_gutter_px = float(tex_w)
    if num_islands >= 2:
        # Nearest island label & distance from background pixels; along Voronoi boundaries between two different
        # islands i != j, total island-to-island gap is ~2 * boundary_dist!
        dists, nearest_idx = ndimage.distance_transform_edt(~uv_mask, return_indices=True)
        nearest_lbl = labeled[nearest_idx[0], nearest_idx[1]]
        # Boundary background pixels whose right or bottom neighbor belongs to a DIFFERENT non-zero island
        diff_x = (nearest_lbl[:, :-1] != nearest_lbl[:, 1:]) & (~uv_mask[:, :-1]) & (~uv_mask[:, 1:])
        diff_y = (nearest_lbl[:-1, :] != nearest_lbl[1:, :]) & (~uv_mask[:-1, :]) & (~uv_mask[1:, :])
        ridge_dists: list[float] = []
        if np.any(diff_x):
            ridge_dists.append(float(np.percentile(dists[:, :-1][diff_x] + dists[:, 1:][diff_x], 5.0)))
        if np.any(diff_y):
            ridge_dists.append(float(np.percentile(dists[:-1, :][diff_y] + dists[1:, :][diff_y], 5.0)))
        if ridge_dists:
            min_gutter_px = min(ridge_dists) * (tex_w / eval_res)
    elif num_islands <= 1:
        min_gutter_px = float(tex_w)

    conv, seam_med, seam_p90, seam_segs = ("No Normal Map", 0.0, 0.0, [])
    norm_raw: np.ndarray | None = None
    if "normal" in maps:
        norm_raw = load_image_float(maps["normal"], is_srgb_color=False)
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
    )

    # Evaluate active-UV channels strictly inside `uv_mask`
    def _resize_to_eval(arr_2d: np.ndarray) -> np.ndarray:
        if arr_2d.shape == (eval_res, eval_res):
            return arr_2d
        pil_f = Image.fromarray(arr_2d.astype(np.float32), mode="F").resize((eval_res, eval_res), Image.Resampling.BILINEAR)
        return np.array(pil_f, dtype=np.float32)

    bc_eval: np.ndarray | None = None
    rough_eval: np.ndarray | None = None
    if "baseColor" in maps:
        bc_full = load_image_float(maps["baseColor"], is_srgb_color=True)[:, :, :3]
        lum = 0.2126 * bc_full[:, :, 0] + 0.7152 * bc_full[:, :, 1] + 0.0722 * bc_full[:, :, 2]
        lum_ev = _resize_to_eval(lum)
        rep.active_uv_channels.append(compute_channel_optics("baseColor_on_uv", maps["baseColor"].name, lum_ev, uv_mask, False))
        bc_srgb_u8 = (np.clip(linear_to_srgb(bc_full), 0.0, 1.0) * 255.0).astype(np.uint8)
        bc_eval = np.array(Image.fromarray(bc_srgb_u8).resize((eval_res, eval_res), Image.Resampling.BILINEAR))

    if "roughness" in maps:
        r_ev = _resize_to_eval(load_image_float(maps["roughness"], False)[:, :, 0])
        rough_eval = r_ev
        rep.active_uv_channels.append(compute_channel_optics("roughness_on_uv", maps["roughness"].name, r_ev, uv_mask, False))
    elif "orm" in maps:
        orm = load_image_float(maps["orm"], False)
        if orm.shape[2] >= 2:
            r_ev = _resize_to_eval(orm[:, :, 1])
            rough_eval = r_ev
            rep.active_uv_channels.append(compute_channel_optics("roughness_on_uv", f"{maps['orm'].name}[G]", r_ev, uv_mask, False))

    # Optional exported smart-material / generator layer mask (`command_run mask.export`)
    mask_eval: np.ndarray | None = None
    if mask_path is not None and mask_path.is_file():
        rep.mask_file = mask_path.name
        m_ev = _resize_to_eval(load_image_float(mask_path, False)[:, :, 0])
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
    (out_dir / "artcraft_optics_report.json").write_text(json.dumps(asdict(rep), indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# LENS 3: VectorCraft Multi-Scale HUD Icon, Pin & Badge Optics (`--mode vector`)
# ---------------------------------------------------------------------------
def _count_enclosed_counter_holes(ink_mask: np.ndarray) -> int:
    """Count background holes completely enclosed inside foreground ink (e.g. eye/keyhole cutouts)."""
    bg = ~ink_mask
    labeled_bg, n_comp = ndimage.label(bg)
    if n_comp <= 1:
        return 0
    border_labels = (
        set(labeled_bg[0, :].tolist())
        | set(labeled_bg[-1, :].tolist())
        | set(labeled_bg[:, 0].tolist())
        | set(labeled_bg[:, -1].tolist())
    )
    border_labels.discard(0)
    min_hole_px = max(1, int(ink_mask.size * 0.0004))
    holes = 0
    for lbl in range(1, n_comp + 1):
        if lbl not in border_labels and int(np.sum(labeled_bg == lbl)) >= min_hole_px:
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
        rgb_srgb = rgba[:, :, :3]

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
        (out_dir / "artcraft_optics_report.json").write_text(json.dumps(asdict(rep), indent=2), encoding="utf-8")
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

    # WCAG relative luminance on ink pixels
    rgb_lin = srgb_to_linear(rgb_srgb)
    lum_map = 0.2126 * rgb_lin[:, :, 0] + 0.7152 * rgb_lin[:, :, 1] + 0.0722 * rgb_lin[:, :, 2]
    ink_lums = lum_map[alpha > 0.45] if np.any(alpha > 0.45) else lum_map[ink_mask]
    fg_p75 = float(np.percentile(ink_lums, 75.0))
    fg_p25 = float(np.percentile(ink_lums, 25.0))

    dark_hud_lum = 0.018  # dark slate game HUD
    light_map_lum = 0.78  # parchment / bright daytime map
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
    elif wcag_dark < 2.8:
        rep.warnings.append(f"LOW_CONTRAST_ON_DARK_HUD ({wcag_dark:.2f}:1 < 2.8:1; add light rim/stroke if used on dark HUD)")
    elif wcag_light < 2.8:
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
    (out_dir / "artcraft_optics_report.json").write_text(json.dumps(asdict(rep), indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Agent Data Optics for MaterialCraft, TextureCraft, and VectorCraft")
    parser.add_argument("--mode", required=True, choices=["material", "texture", "vector"], help="ArtCraft inspection lens")
    parser.add_argument("--dir", "--input-dir", dest="dir", default="", help="Folder of exported PBR maps (for --mode material or --mode texture)")
    parser.add_argument("--mesh", default="", help="3D mesh path (.glb/.fbx/.obj) for --mode texture active-UV & seam-normal optics")
    parser.add_argument("--material", default="", help="Optional material / Texture Set name filter for multi-material meshes (auto-detected when omitted)")
    parser.add_argument("--mask", default="", help="Optional exported layer mask PNG (from TextureCraft `mask.export`)")
    parser.add_argument("--input", default="", help="Input rendered PNG icon/artboard (for --mode vector)")
    parser.add_argument("--out-dir", default="", help="Output directory for artcraft_optics_report.json and diagnostic strip PNG")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 when status == FAIL")
    args = parser.parse_args()

    if args.mode == "material":
        if not args.dir:
            sys.stderr.write("ERROR: --mode material requires --dir <outputs_export_folder>\n")
            return 2
        in_dir = Path(args.dir).resolve()
        out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_mat_{in_dir.name}").resolve()
        rep: Any = run_material_optics(in_dir, out_dir)

    elif args.mode == "texture":
        if not args.dir or not args.mesh:
            sys.stderr.write("ERROR: --mode texture requires --dir <textures_export_folder> and --mesh <model.glb>\n")
            return 2
        in_dir = Path(args.dir).resolve()
        mesh_p = Path(args.mesh).resolve()
        mask_p = Path(args.mask).resolve() if args.mask else None
        out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_tex_{mesh_p.stem}").resolve()
        rep = run_texture_optics(in_dir, mesh_p, out_dir, mask_p, material_filter=args.material)

    else:
        if not args.input:
            sys.stderr.write("ERROR: --mode vector requires --input <rendered_icon.png>\n")
            return 2
        in_p = Path(args.input).resolve()
        out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"optics_vec_{in_p.stem}").resolve()
        rep = run_vector_optics(in_p, out_dir)

    print(f"\n=== ARTCRAFT DATA OPTICS ({args.mode.upper()}) ===")
    print(json.dumps(asdict(rep), indent=2))
    if args.strict and rep.status == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
