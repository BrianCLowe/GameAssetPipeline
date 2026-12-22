"""
GameAssetPipeline — Gate 2: Zero-Compile Unreal Engine 5.9 Headless GPU Buffer & Motion QA Validator

Verifies what the UE 5.9 D3D12 GPU *actually* rendered for an imported StaticMesh, SkeletalMesh,
modular Actor Blueprint, or AnimToTexture (VAT) crowd mesh by reading back raw float32/float16
G-Buffer and HDR render targets (`SCS_SceneDepth`, `SCS_Normal`, `SCS_BaseColor`,
`SCS_SceneColorHDR`, `SCS_FinalToneCurveHDR`) across multiple camera angles and animation frames.

Requires ZERO custom C++ plugin compilation (works in any stock Epic Launcher UE 5.9 project via
`UKismetRenderingLibrary`), and automatically upgrades to include D3D12 `GPUSkinCache` VRAM
triangle-fold, edge-stretch, and modular Body<->Face seam metrics when `AgentDataOptics` or
`PhysicsDirector` is enabled in the host project.

Catches silent post-import GPU defects that CPU asset checks and single PNG screenshots miss:
  - `WorldGridMaterial` grey checkerboard fallbacks (missing Substrate root pins, Nanite/Skeletal/ISM usage flags, broken Fab parents)
  - Interior background depth pinholes & 1-px seam cracks (glTF + Nanite UV splits, collapsed filigree, modular neck gaps)
  - Out-of-range PBR Lumen albedos (coal-black < 0.015 or snow-white > 0.85 blowing out GI)
  - Frozen GPU animation / broken `AnimToTexture` WPO shaders (0 cm depth motion across clip phases)
  - Auto-rig skinning spikes & cross-limb skirt tears (silhouette bbox explosions & detached 1-px depth needles)

Usage (from normal Windows Python / terminal — auto-launches UnrealEditor-Cmd.exe headlessly):
  python scripts/ue_gpu_asset_qa.py --uproject "C:/Path/To/Game.uproject" --asset "/Game/Art/Props/SM_Relic" --out-dir output/ue_qa_relic
  python scripts/ue_gpu_asset_qa.py --uproject "C:/Path/To/Game.uproject" --asset "/Game/Chars/SK_Guard" --anim "/Game/Anims/AS_Walk" --out-dir output/ue_qa_guard
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any
import zlib

ENV_CONFIG_KEY = "UE_GPU_ASSET_QA_CONFIG_JSON"


# ---------------------------------------------------------------------------
# Pure-Stdlib PNG Writer + 5x7 Bitmap Font (Zero pip Dependencies Inside UE 5.9!)
# ---------------------------------------------------------------------------
_FONT_5X7: dict[str, list[str]] = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "00110", "00110"],
    ",": ["00000", "00000", "00000", "00000", "00000", "00100", "01000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "%": ["11001", "11010", "00100", "00100", "01011", "10011", "00000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
}


def _linear_to_srgb_byte(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 1.0:
        return 255
    s = v * 12.92 if v <= 0.0031308 else (1.055 * (v ** (1.0 / 2.4)) - 0.055)
    return max(0, min(255, int(s * 255.0 + 0.5)))


def _draw_text_rgb_bytes(
    buf: bytearray,
    width: int,
    height: int,
    text: str,
    x0: int,
    y0: int,
    rgb: tuple[int, int, int] = (238, 242, 248),
    scale: int = 2,
) -> None:
    cx = x0
    r, g, b = rgb
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    for sy in range(scale):
                        py = y0 + gy * scale + sy
                        if py < 0 or py >= height:
                            continue
                        row_off = py * width * 3
                        for sx in range(scale):
                            px = cx + gx * scale + sx
                            if 0 <= px < width:
                                idx = row_off + px * 3
                                buf[idx] = r
                                buf[idx + 1] = g
                                buf[idx + 2] = b
        cx += 6 * scale


def _write_rgb_png(path: Path, width: int, height: int, rgb_bytes: bytes | bytearray) -> None:
    """Write a 24-bit RGB PNG using only Python stdlib `zlib` + `struct`."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    stride = width * 3
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        start = y * stride
        raw_rows.extend(rgb_bytes[start : start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png_data = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_data)


# ---------------------------------------------------------------------------
# Report Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ViewGbufferMetric:
    view_name: str
    yaw_deg: float
    foreground_pixels: int
    foreground_coverage_pct: float
    interior_pinhole_pixels: int
    detached_spike_needle_pixels: int
    base_color_mean_lum: float
    dark_coal_albedo_ratio: float
    blown_white_albedo_ratio: float
    checkerboard_suspect_score: float
    world_normal_variation_deg: float
    pre_tonemap_hdr_p99_lum: float
    post_tonemap_mean_lum: float
    highlight_clip_ratio: float
    shadow_crush_ratio: float


@dataclass
class MotionGpuMetric:
    anim_asset_path: str
    sampled_phases: int
    mean_depth_delta_rms_cm: float
    max_bbox_area_ratio_vs_rest: float
    max_detached_needle_pixels: int


@dataclass
class UEGpuAssetQAReport:
    status: str  # "PASS", "WARN", "FAIL"
    asset_path: str
    asset_class: str
    material_slot_count: int
    world_grid_fallback_slots: list[str] = field(default_factory=list)
    has_masked_materials: bool = False
    nanite_enabled: bool = False
    bounds_extent_cm: list[float] = field(default_factory=list)
    views: list[ViewGbufferMetric] = field(default_factory=list)
    motion: MotionGpuMetric | None = None
    data_optics_vram_stamp: dict[str, Any] | None = None
    modular_seam_audit: dict[str, Any] | None = None
    physics_painter_vram_stamp: dict[str, Any] | None = None
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gpu_contact_sheet_path: str = ""


# ---------------------------------------------------------------------------
# Host CLI Launcher (Outside Unreal -> Spawns UnrealEditor-Cmd.exe Headlessly)
# ---------------------------------------------------------------------------
def _find_ue_editor_cmd() -> str | None:
    candidates = [
        os.environ.get("UE_EDITOR_CMD", ""),
        r"C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe",
        r"C:\Program Files\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor-Cmd.exe",
        r"C:\Program Files\Epic Games\UE_5.7\Engine\Binaries\Win64\UnrealEditor-Cmd.exe",
    ]
    return next((p for p in candidates if p and os.path.isfile(p)), None)


def _check_running_interactive_editor() -> bool:
    """Return True if an interactive UnrealEditor.exe GUI process is currently open."""
    if os.name != "nt":
        return False
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq UnrealEditor.exe", "/NH"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return "unrealeditor.exe" in out.lower()
    except Exception:
        return False


def _build_ue_command(
    ue_cmd: str,
    uproject: Path,
    dpcvars: str,
    script_path: Path,
    *,
    is_windows: bool | None = None,
) -> str | list[str]:
    """
    Build the UnrealEditor-Cmd.exe invocation with clean -ExecutePythonScript="<path>" quoting.
    Per UE 5.9 EditorPythonExecuter.cpp:211-223, FCommandLine must see '"' immediately after '='
    so paths containing spaces are parsed via FParse::QuotedString instead of truncated by FParse::Token.
    """
    script_posix = script_path.resolve().as_posix()
    base_cmd = [
        ue_cmd,
        str(uproject),
        "-AllowCommandletRendering",
        "-Unattended",
        "-NoSplash",
        "-NoLoadingScreen",
        "-NoSound",
        "-ini:Engine:[DevOptions.Shaders]:bAllowAsynchronousShaderCompiling=False",
        f"-DPCVars={dpcvars}",
    ]
    use_win = (os.name == "nt") if is_windows is None else is_windows
    if use_win:
        # On Windows, subprocess.run(str) passes the exact string to CreateProcessW without
        # list2cmdline escaping the inner quotes around script_posix.
        return f'{subprocess.list2cmdline(base_cmd)} -ExecutePythonScript="{script_posix}"'
    return [*base_cmd, f'-ExecutePythonScript="{script_posix}"']


def _detect_signed_gbuffer_normals(norm_samples: list[Any], fg_mask: list[bool]) -> bool:
    """
    Detect once per frame whether an SCS_Normal buffer stores signed [-1, +1] world normals
    versus [0, 1]-encoded normals. Any foreground component < -0.01 (or > 1.01) immediately
    proves signed encoding; if all foreground pixels happen to fall in the positive octant,
    compare mean unit-length error of raw (r, g, b) vs remapped (2r-1, 2g-1, 2b-1).
    """
    signed_err = 0.0
    unorm_err = 0.0
    count = 0
    for idx, is_fg in enumerate(fg_mask):
        if not is_fg:
            continue
        nc = norm_samples[idx]
        r, g, b = float(nc.r), float(nc.g), float(nc.b)
        if r < -0.01 or g < -0.01 or b < -0.01 or r > 1.01 or g > 1.01 or b > 1.01:
            return True
        raw_len = math.sqrt(r * r + g * g + b * b)
        ur, ug, ub = r * 2.0 - 1.0, g * 2.0 - 1.0, b * 2.0 - 1.0
        u_len = math.sqrt(ur * ur + ug * ug + ub * ub)
        signed_err += abs(raw_len - 1.0)
        unorm_err += abs(u_len - 1.0)
        count += 1
    if count == 0:
        return True
    return signed_err <= unorm_err


def _decode_gbuffer_normals(
    norm_samples: list[Any],
    fg_mask: list[bool],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], bool]:
    """
    Uniformly decode all foreground SCS_Normal pixels using frame-wide encoding detection
    (eliminating the per-pixel positive-octant bug that rotated (+,+,+) world normals by 55-90 deg).
    Returns (decoded_normals_full_frame, valid_fg_norm_vecs, is_signed).
    """
    is_signed = _detect_signed_gbuffer_normals(norm_samples, fg_mask)
    decoded_normals: list[tuple[float, float, float]] = [(0.0, 0.0, 1.0)] * len(fg_mask)
    norm_vecs: list[tuple[float, float, float]] = []
    for idx, is_fg in enumerate(fg_mask):
        if not is_fg:
            continue
        nc = norm_samples[idx]
        nx, ny, nz = float(nc.r), float(nc.g), float(nc.b)
        if not is_signed:
            nx, ny, nz = nx * 2.0 - 1.0, ny * 2.0 - 1.0, nz * 2.0 - 1.0
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen > 1e-4:
            unit_n = (nx / nlen, ny / nlen, nz / nlen)
            decoded_normals[idx] = unit_n
            norm_vecs.append(unit_n)
    return decoded_normals, norm_vecs, is_signed


def _build_cli_parser(*, require_uproject: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 2 UE 5.9 Headless GPU G-Buffer & Motion QA Validator")
    parser.add_argument("--uproject", required=require_uproject, default="", help="Path to target .uproject file")
    parser.add_argument(
        "--asset",
        required=require_uproject,
        default="",
        help="UE asset package path (e.g. /Game/Art/SM_Prop or /Game/Chars/SK_Hero)",
    )
    parser.add_argument("--anim", default="", help="Optional UAnimSequence path for multi-frame GPU motion & skinning-spike QA")
    parser.add_argument("--out-dir", default="", help="Output directory for ue_gpu_qa_report.json and qa_ue_gpu_strip.png")
    parser.add_argument("--res", type=int, default=384, help="Per-tile G-Buffer capture resolution (default: 384)")
    parser.add_argument("--warmup-frames", type=int, default=14, help="Warmup captures per view for VT/PSO/Lumen convergence")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if QA status == FAIL")
    return parser


def _select_primary_skeletal_component(skel_comps: list[Any], skm_editor_sub: Any = None) -> Any | None:
    """
    Deterministically pick the primary body SkeletalMeshComponent on a multi-component Actor:
      1. Name containing 'body' (excluding 'face'/'hair'/'groom'/facial accessories)
      2. Root driver component (no leader_pose_component)
      3. Largest LOD0 vertex count (or bounds diagonal fallback)
      4. Deterministic alphabetical component name
    """
    if not skel_comps:
        return None
    exclude_tokens = ("face", "hair", "beard", "eyebrow", "eyelash", "mustache", "fuzz", "groom")

    def _sort_key(comp: Any) -> tuple[int, int, int, str]:
        name = str(comp.get_name()).lower() if hasattr(comp, "get_name") else ""
        is_body = ("body" in name) and not any(tok in name for tok in exclude_tokens)
        leader = None
        try:
            leader = comp.get_editor_property("leader_pose_component")
        except Exception:
            leader = getattr(comp, "leader_pose_component", None)
        has_no_leader = leader is None

        vert_count = 0
        try:
            skm = (
                comp.get_skeletal_mesh_asset()
                if hasattr(comp, "get_skeletal_mesh_asset")
                else comp.get_editor_property("skinned_asset")
            )
            if skm is not None:
                if skm_editor_sub is not None and hasattr(skm_editor_sub, "get_num_verts"):
                    vert_count = int(skm_editor_sub.get_num_verts(skm, 0))
                elif hasattr(skm, "get_num_verts"):
                    vert_count = int(skm.get_num_verts(0))
                elif hasattr(skm, "get_bounds"):
                    b = skm.get_bounds()
                    vert_count = int(float(b.box_extent.length()) * 100.0)
        except Exception:
            vert_count = 0
        return (0 if is_body else 1, 0 if has_no_leader else 1, -vert_count, name)

    return min(skel_comps, key=_sort_key)


def _compute_worldgrid_checkerboard_score(
    base_samples: list[Any],
    fg_mask: list[bool],
    width: int,
    height: int,
    min_ps_instructions: int | None = None,
) -> tuple[float, float, float, float]:
    """
    Compute foreground BaseColor stats AND spatial checkerboard WorldGridMaterial detection score.
    Returns `(bc_mean, dark_ratio, white_ratio, checker_score)`.

    UE5's WorldGridMaterial renders strictly achromatic (mean_sat < 0.003) two-tone linear grey
    squares (~0.103 dark & ~0.119 light, mean ~0.111, std ~0.008) with tight bimodal clustering
    and sharp adjacent-pixel luminance transitions between flat tile interiors — distinguishing it
    from smooth matte neutral-grey concrete/stone props with identical mean & std.
    """
    n_total = width * height
    lum_grid = [-1.0] * n_total
    bc_lums: list[float] = []
    bc_sats: list[float] = []

    for idx, is_fg in enumerate(fg_mask):
        if not is_fg:
            continue
        bc = base_samples[idx]
        br, bg, bb = float(bc.r), float(bc.g), float(bc.b)
        lum = 0.2126 * br + 0.7152 * bg + 0.0722 * bb
        lum_grid[idx] = lum
        bc_lums.append(lum)
        cmax = max(br, bg, bb)
        cmin = min(br, bg, bb)
        bc_sats.append((cmax - cmin) / max(cmax, 1e-4))

    if not bc_lums:
        return 0.0, 0.0, 0.0, 0.0

    n_fg = len(bc_lums)
    bc_mean = sum(bc_lums) / n_fg
    dark_ratio = sum(1 for v in bc_lums if v < 0.015) / n_fg
    white_ratio = sum(1 for v in bc_lums if v > 0.85) / n_fg
    mean_sat = sum(bc_sats) / n_fg
    bc_var = sum((v - bc_mean) ** 2 for v in bc_lums) / n_fg
    bc_std = math.sqrt(bc_var)

    # Fast reject if chromatic or clearly outside WorldGridMaterial's achromatic linear-grey band
    if mean_sat >= 0.04 or bc_std < 0.0035:
        return bc_mean, dark_ratio, white_ratio, 0.0

    if mean_sat < 0.003 and 0.090 <= bc_mean <= 0.135 and 0.0040 <= bc_std <= 0.032:
        low_vals = [v for v in bc_lums if v < bc_mean]
        high_vals = [v for v in bc_lums if v >= bc_mean]
        low_frac = len(low_vals) / n_fg
        bimodal_ok = False
        worldgrid_tones_ok = False
        if 0.20 <= low_frac <= 0.80 and low_vals and high_vals:
            low_mean = sum(low_vals) / len(low_vals)
            high_mean = sum(high_vals) / len(high_vals)
            gap = high_mean - low_mean
            low_std = math.sqrt(sum((v - low_mean) ** 2 for v in low_vals) / len(low_vals))
            high_std = math.sqrt(sum((v - high_mean) ** 2 for v in high_vals) / len(high_vals))
            within_std = 0.5 * (low_std + high_std)
            # Tight two-mode separation: WorldGrid tiles sit near ~0.103 and ~0.119 (gap ~0.016)
            bimodal_ok = (0.009 <= gap <= 0.032) and ((within_std / max(gap, 1e-6)) < 0.42)
            worldgrid_tones_ok = (0.088 <= low_mean <= 0.114) and (0.110 <= high_mean <= 0.136)

        # Measure 4-connected spatial neighbor transitions across foreground
        pair_count = 0
        flat_pairs = 0
        step_pairs = 0
        cross_step_pairs = 0
        for y in range(height):
            row = y * width
            for x in range(width):
                idx = row + x
                l0 = lum_grid[idx]
                if l0 < 0.0:
                    continue
                if x + 1 < width:
                    l1 = lum_grid[idx + 1]
                    if l1 >= 0.0:
                        pair_count += 1
                        dl = abs(l0 - l1)
                        if dl <= 0.0025:
                            flat_pairs += 1
                        elif dl >= 0.008:
                            step_pairs += 1
                            if (l0 < bc_mean) != (l1 < bc_mean):
                                cross_step_pairs += 1
                if y + 1 < height:
                    l2 = lum_grid[idx + width]
                    if l2 >= 0.0:
                        pair_count += 1
                        dl = abs(l0 - l2)
                        if dl <= 0.0025:
                            flat_pairs += 1
                        elif dl >= 0.008:
                            step_pairs += 1
                            if (l0 < bc_mean) != (l2 < bc_mean):
                                cross_step_pairs += 1

        if pair_count > 0:
            flat_ratio = flat_pairs / pair_count
            cross_step_ratio = cross_step_pairs / pair_count
            step_ratio = step_pairs / pair_count
        else:
            flat_ratio = cross_step_ratio = step_ratio = 0.0

        spatial_checker_ok = (
            cross_step_ratio >= 0.012
            and ((flat_ratio + step_ratio) >= 0.72 or cross_step_ratio >= 0.10)
        )
        low_instr_hint = (min_ps_instructions is not None) and (min_ps_instructions <= 45)

        if bimodal_ok and worldgrid_tones_ok and spatial_checker_ok:
            return bc_mean, dark_ratio, white_ratio, 0.95
        if bimodal_ok and worldgrid_tones_ok and low_instr_hint:
            return bc_mean, dark_ratio, white_ratio, 0.92
        if spatial_checker_ok and worldgrid_tones_ok:
            return bc_mean, dark_ratio, white_ratio, 0.12

    # Smooth/noisy matte grey stone/concrete fails bimodal + spatial step evidence -> keep score low
    return bc_mean, dark_ratio, white_ratio, min(0.05, bc_std * (1.0 - min(1.0, mean_sat * 12.0)))


def _run_host_cli() -> int:
    parser = _build_cli_parser(require_uproject=True)
    args = parser.parse_args()

    uproject = Path(args.uproject).resolve()
    if not uproject.is_file():
        sys.stderr.write(f"ERROR: .uproject not found: {uproject}\n")
        return 2

    if _check_running_interactive_editor():
        sys.stderr.write(
            "ERROR: Interactive UnrealEditor.exe is currently running. Close UnrealEditor.exe before running "
            "headless UnrealEditor-Cmd.exe GPU validation (or call ue_gpu_asset_qa.inspect_ue_asset() via unreal-mcp).\n"
        )
        return 3

    ue_cmd = _find_ue_editor_cmd()
    if not ue_cmd:
        sys.stderr.write("ERROR: UnrealEditor-Cmd.exe not found. Set UE_EDITOR_CMD environment variable.\n")
        return 2

    slug = args.asset.rstrip("/").split("/")[-1]
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"ue_qa_{slug}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "asset_path": args.asset,
        "anim_path": args.anim,
        "out_dir": str(out_dir),
        "res": max(128, min(1024, args.res)),
        "warmup_frames": max(4, min(48, args.warmup_frames)),
        "strict": bool(args.strict),
    }
    env = os.environ.copy()
    env[ENV_CONFIG_KEY] = json.dumps(cfg)

    dpcvars = ",".join([
        "Editor.AsyncTextureCompilation=0",
        "r.TextureStreaming=0",
        "r.Streaming.AllowFastForceResident=1",
        "r.PSOPrecache.ProxyCreationStrategy=0",
        "r.AsyncPipelineCompile=0",
        "r.RayTracing.NonBlockingPipelineCreation=0",
        "r.Streaming.FullyLoadUsedTextures=1",
        "r.vt.FeedbackLatency=1",
        "r.VT.AsyncPageRequestTask=0",
    ])
    report_file = out_dir / "ue_gpu_qa_report.json"
    if report_file.exists():
        report_file.unlink()

    cmd = _build_ue_command(ue_cmd, uproject, dpcvars, Path(__file__))
    print(f"[Gate 2 UE 5.9 GPU QA] Launching headless UE 5.9 for {args.asset} ...", flush=True)
    proc = subprocess.run(cmd, env=env)
    if not report_file.is_file():
        sys.stderr.write(
            f"ERROR: Headless UE 5.9 run exited (code={proc.returncode}) without producing ue_gpu_qa_report.json.\n"
        )
        return proc.returncode if proc.returncode != 0 else 1

    data = json.loads(report_file.read_text(encoding="utf-8"))
    print("\n=== GATE 2 UE 5.9 GPU QA REPORT ===")
    print(json.dumps(data, indent=2))
    if proc.returncode != 0:
        if args.strict and data.get("status") == "FAIL" and proc.returncode == 1:
            return 1
        sys.stderr.write(
            f"ERROR: Headless UE 5.9 exited with non-zero code {proc.returncode} (crash or unhandled error).\n"
        )
        return proc.returncode
    if args.strict and data.get("status") == "FAIL":
        return 1
    return 0


# ---------------------------------------------------------------------------
# In-Engine UE 5.9 Python GPU Buffer Readback & Analysis
# ---------------------------------------------------------------------------
def _analyze_depth_mask(
    fg_mask: list[bool],
    depths_cm: list[float],
    w: int,
    h: int,
    coplanar_tol_cm: float = 2.5,
    normals_xyz: list[tuple[float, float, float]] | None = None,
) -> tuple[int, int, tuple[int, int, int, int], list[bool]]:
    """
    Flood-fill exterior background from image borders to find true coplanar interior seam pinholes/cracks
    (distinguishing real 3D air pockets between weapons/hair/flaps at different depths from true surface cracks
    where opposite sides share nearly identical 3D depth), count isolated <=1-neighbor foreground spike needles,
    and compute foreground 2D bounding box.
    """
    total = w * h
    exterior_bg = [False] * total
    q: deque[int] = deque()

    # Seed all border background pixels
    for x in range(w):
        top = x
        bot = (h - 1) * w + x
        if not fg_mask[top] and not exterior_bg[top]:
            exterior_bg[top] = True
            q.append(top)
        if not fg_mask[bot] and not exterior_bg[bot]:
            exterior_bg[bot] = True
            q.append(bot)
    for y in range(h):
        left = y * w
        right = y * w + (w - 1)
        if not fg_mask[left] and not exterior_bg[left]:
            exterior_bg[left] = True
            q.append(left)
        if not fg_mask[right] and not exterior_bg[right]:
            exterior_bg[right] = True
            q.append(right)

    while q:
        idx = q.popleft()
        x = idx % w
        y = idx // w
        # 8-connected exterior flood-fill so 1-px diagonal air gaps between spread fingers/toes connect to exterior sky
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                ni = ny * w + nx
                if not fg_mask[ni] and not exterior_bg[ni]:
                    exterior_bg[ni] = True
                    q.append(ni)

    # True UV/modular seam pinholes & cracks are tiny enclosed background holes (<= 16 px) OR 1-px hairline
    # slits where foreground pixels on opposite sides sit on the SAME continuous 3D surface (|dA - dB| <= coplanar_tol_cm),
    # filtering out genuine 3D air gaps between hair strands, weapons, straps, or skirt flaps and the body behind them.
    visited_hole = [False] * total
    pinhole_mask = [False] * total
    pinhole_count = 0

    for idx in range(total):
        if fg_mask[idx] or exterior_bg[idx] or visited_hole[idx]:
            continue
        comp: list[int] = []
        border_depths: list[float] = []
        hq: deque[int] = deque([idx])
        visited_hole[idx] = True
        while hq:
            ci = hq.popleft()
            comp.append(ci)
            cx = ci % w
            cy = ci // w
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    ni = ny * w + nx
                    if fg_mask[ni]:
                        border_depths.append(depths_cm[ni])
                    elif not exterior_bg[ni] and not visited_hole[ni]:
                        visited_hole[ni] = True
                        hq.append(ni)
        if len(comp) <= 18 and len(border_depths) >= 4:
            border_depths.sort()
            # Compare 15th vs 85th percentile of surrounding foreground surface depth
            d_lo = border_depths[int(len(border_depths) * 0.15)]
            d_hi = border_depths[int(len(border_depths) * 0.85)]
            if (d_hi - d_lo) <= coplanar_tol_cm:
                pinhole_count += len(comp)
                for ci in comp:
                    pinhole_mask[ci] = True

    # Catch open hairline 1-px coplanar cracks inside foreground.
    # When WorldNormals are available, require opposite sides of the 1-px slit to share aligned surface normals
    # (dot >= 0.55): true UV/modular seam cracks share one continuous surface normal, whereas 1-px air gaps between
    # two adjacent rounded fingers or toes have opposing grazing normals (dot <= 0.25).
    def _normals_aligned(ia: int, ib: int) -> bool:
        if normals_xyz is None:
            return True
        na = normals_xyz[ia]
        nb = normals_xyz[ib]
        return (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]) >= 0.55

    for y in range(2, h - 2):
        row = y * w
        for x in range(2, w - 2):
            idx = row + x
            if fg_mask[idx] or pinhole_mask[idx]:
                continue
            horiz_slit = (
                fg_mask[idx - 1]
                and fg_mask[idx + 1]
                and fg_mask[idx - 2]
                and fg_mask[idx + 2]
                and abs(depths_cm[idx - 1] - depths_cm[idx + 1]) <= coplanar_tol_cm
                and _normals_aligned(idx - 1, idx + 1)
            )
            vert_slit = (
                fg_mask[idx - w]
                and fg_mask[idx + w]
                and fg_mask[idx - 2 * w]
                and fg_mask[idx + 2 * w]
                and abs(depths_cm[idx - w] - depths_cm[idx + w]) <= coplanar_tol_cm
                and _normals_aligned(idx - w, idx + w)
            )
            if horiz_slit or vert_slit:
                pinhole_mask[idx] = True
                pinhole_count += 1

    # Count isolated detached 1-px skinning-spike needles & foreground bbox
    min_x, max_x = w, -1
    min_y, max_y = h, -1
    needle_px = 0
    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            idx = row + x
            if not fg_mask[idx]:
                continue
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            nbrs = (
                fg_mask[idx - 1]
                + fg_mask[idx + 1]
                + fg_mask[idx - w]
                + fg_mask[idx + w]
                + fg_mask[idx - w - 1]
                + fg_mask[idx - w + 1]
                + fg_mask[idx + w - 1]
                + fg_mask[idx + w + 1]
            )
            if nbrs <= 1:
                needle_px += 1

    bbox = (min_x, min_y, max_x, max_y) if max_x >= min_x else (0, 0, 0, 0)
    return pinhole_count, needle_px, bbox, pinhole_mask


def inspect_ue_asset(
    asset_path: str,
    out_dir: str | Path,
    anim_path: str = "",
    res: int = 384,
    warmup_frames: int = 14,
) -> UEGpuAssetQAReport:
    """Run inside UE 5.9 Python (Commandlet with -AllowCommandletRendering or live Editor)."""
    import unreal

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    asset = unreal.load_asset(asset_path)
    if not asset:
        rep = UEGpuAssetQAReport(
            status="FAIL",
            asset_path=asset_path,
            asset_class="Missing",
            material_slot_count=0,
            flags=[f"ASSET_NOT_FOUND ({asset_path})"],
        )
        (out_path / "ue_gpu_qa_report.json").write_text(json.dumps(asdict(rep), indent=2, allow_nan=False), encoding="utf-8")
        return rep

    asset_cls = asset.get_class().get_name()
    ue_sub = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    skm_ed_sub = (
        unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
        if hasattr(unreal, "SkeletalMeshEditorSubsystem")
        else None
    )

    # Use an isolated transient blank map in headless/commandlet mode so startup-map sun/fog/PPVs
    # never double-light HDR captures; also hide any pre-existing world lights/fog/PPVs & restore in finally.
    is_headless_run = bool(os.environ.get(ENV_CONFIG_KEY, "").strip()) or any(
        a.lower().startswith(("-allowcommandletrendering", "-executepythonscript", "-unattended", "-run="))
        for a in sys.argv
    )
    world = None
    if is_headless_run and hasattr(unreal, "EditorLoadingAndSavingUtils"):
        try:
            world = unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        except Exception as exc:
            unreal.log_warning(f"[Gate2] EditorLoadingAndSavingUtils.new_blank_map(False) note: {exc}")
    if world is None:
        world = ue_sub.get_editor_world()

    spawned_actors: list[Any] = []
    rts_to_release: list[Any] = []
    hidden_env_actors: list[tuple[Any, dict[str, Any]]] = []
    stage_origin = unreal.Vector(0.0, 0.0, 65000.0)

    # Temporarily disable/hide any pre-existing world lighting, fog, atmosphere, or post-process volumes
    env_classes = tuple(
        cls
        for cls in (
            getattr(unreal, "Light", None),
            getattr(unreal, "SkyLight", None),
            getattr(unreal, "DirectionalLight", None),
            getattr(unreal, "SkyAtmosphere", None),
            getattr(unreal, "ExponentialHeightFog", None),
            getattr(unreal, "VolumetricCloud", None),
            getattr(unreal, "PostProcessVolume", None),
        )
        if cls is not None
    )
    if env_classes and actor_sub is not None:
        try:
            for existing_act in actor_sub.get_all_level_actors():
                if existing_act is None or not isinstance(existing_act, env_classes):
                    continue
                saved: dict[str, Any] = {}
                if hasattr(unreal, "PostProcessVolume") and isinstance(existing_act, unreal.PostProcessVolume):
                    try:
                        saved["ppv_enabled"] = bool(existing_act.get_editor_property("enabled"))
                        existing_act.set_editor_property("enabled", False)
                    except Exception:
                        pass
                else:
                    try:
                        saved["hidden_in_game"] = bool(existing_act.is_hidden())
                        existing_act.set_actor_hidden_in_game(True)
                    except Exception:
                        pass
                    try:
                        if hasattr(existing_act, "is_temporarily_hidden_in_editor"):
                            saved["hidden_in_editor"] = bool(existing_act.is_temporarily_hidden_in_editor(False))
                        existing_act.set_is_temporarily_hidden_in_editor(True)
                    except Exception:
                        pass
                    comp_vis: list[tuple[Any, bool]] = []
                    try:
                        for sc in existing_act.get_components_by_class(unreal.SceneComponent):
                            comp_vis.append((sc, bool(sc.is_visible())))
                            sc.set_visibility(False, False)
                    except Exception:
                        pass
                    if comp_vis:
                        saved["comp_vis"] = comp_vis
                if saved:
                    hidden_env_actors.append((existing_act, saved))
        except Exception as exc:
            unreal.log_warning(f"[Gate2] Pre-existing world lighting isolation note: {exc}")

    try:
        # 1. Spawn target asset into isolated high-altitude studio rig
        target_actor = None
        target_skel_comp = None
        nanite_on = False
        mat_interfaces: list[tuple[str, Any]] = []

        if isinstance(asset, unreal.StaticMesh):
            ns = asset.get_editor_property("nanite_settings")
            nanite_on = bool(getattr(ns, "enabled", False))
            target_actor = actor_sub.spawn_actor_from_class(
                unreal.StaticMeshActor, stage_origin, unreal.Rotator(0.0, 0.0, 0.0), transient=True
            )
            spawned_actors.append(target_actor)
            sm_comp = target_actor.static_mesh_component
            sm_comp.set_mobility(unreal.ComponentMobility.MOVABLE)
            sm_comp.set_static_mesh(asset)
            for idx in range(sm_comp.get_num_materials()):
                mat_interfaces.append((f"Slot_{idx}", sm_comp.get_material(idx)))

        elif isinstance(asset, unreal.SkeletalMesh):
            target_actor = actor_sub.spawn_actor_from_class(
                unreal.SkeletalMeshActor, stage_origin, unreal.Rotator(0.0, 0.0, 0.0), transient=True
            )
            spawned_actors.append(target_actor)
            target_skel_comp = target_actor.skeletal_mesh_component
            target_skel_comp.set_mobility(unreal.ComponentMobility.MOVABLE)
            target_skel_comp.set_skeletal_mesh_asset(asset)
            target_skel_comp.set_update_animation_in_editor(True)
            target_skel_comp.set_forced_lod(1)
            for idx in range(target_skel_comp.get_num_materials()):
                mat_interfaces.append((f"Slot_{idx}", target_skel_comp.get_material(idx)))

        elif isinstance(asset, unreal.Blueprint):
            gen_cls = asset.generated_class()
            if gen_cls is None:
                rep = UEGpuAssetQAReport(
                    status="FAIL",
                    asset_path=asset_path,
                    asset_class=asset_cls,
                    material_slot_count=0,
                    flags=[f"BLUEPRINT_NO_GENERATED_CLASS ({asset_path})"],
                )
                (out_path / "ue_gpu_qa_report.json").write_text(json.dumps(asdict(rep), indent=2, allow_nan=False), encoding="utf-8")
                return rep
            target_actor = actor_sub.spawn_actor_from_class(
                gen_cls, stage_origin, unreal.Rotator(0.0, 0.0, 0.0), transient=True
            )
            if target_actor is None:
                rep = UEGpuAssetQAReport(
                    status="FAIL",
                    asset_path=asset_path,
                    asset_class=asset_cls,
                    material_slot_count=0,
                    flags=[
                        f"BLUEPRINT_ACTOR_SPAWN_FAILED ({asset_path}: {gen_cls.get_name()} could not be spawned as Actor)"
                    ],
                )
                (out_path / "ue_gpu_qa_report.json").write_text(json.dumps(asdict(rep), indent=2, allow_nan=False), encoding="utf-8")
                return rep
            spawned_actors.append(target_actor)
            mesh_comps_sorted = sorted(
                list(target_actor.get_components_by_class(unreal.MeshComponent)),
                key=lambda c: str(c.get_name()).lower(),
            )
            skel_comps = [c for c in mesh_comps_sorted if isinstance(c, unreal.SkeletalMeshComponent)]
            target_skel_comp = _select_primary_skeletal_component(skel_comps, skm_editor_sub=skm_ed_sub)
            for skc in skel_comps:
                skc.set_update_animation_in_editor(True)
            for comp in mesh_comps_sorted:
                for idx in range(comp.get_num_materials()):
                    mat_interfaces.append((f"{comp.get_name()}[{idx}]", comp.get_material(idx)))
        else:
            raise ValueError(f"Unsupported UE asset type for GPU QA: {asset_cls}")

        if target_actor is None:
            rep = UEGpuAssetQAReport(
                status="FAIL",
                asset_path=asset_path,
                asset_class=asset_cls,
                material_slot_count=0,
                flags=[f"ACTOR_SPAWN_FAILED ({asset_path})"],
            )
            (out_path / "ue_gpu_qa_report.json").write_text(json.dumps(asdict(rep), indent=2, allow_nan=False), encoding="utf-8")
            return rep

        # Audit material slots for WorldGridMaterial fallback & BLEND_Masked cutouts (hair cards, lace, chainmail)
        fallback_slots: list[str] = []
        has_masked_mats = False
        for slot_label, mat_iface in mat_interfaces:
            if not mat_iface:
                fallback_slots.append(f"{slot_label}:None")
                continue
            try:
                if mat_iface.get_blend_mode() in (
                    unreal.BlendMode.BLEND_MASKED,
                    unreal.BlendMode.BLEND_TRANSLUCENT,
                ):
                    has_masked_mats = True
            except Exception:
                pass
            base_mat = mat_iface.get_base_material()
            base_name = base_mat.get_name() if base_mat else "None"
            if "WorldGridMaterial" in base_name or "DefaultMaterial" in base_name:
                fallback_slots.append(f"{slot_label}:{base_name}")

        # Compute world bounds of spawned target_actor
        box_origin, box_extent = target_actor.get_actor_bounds(only_colliding_components=False)
        radius_cm = max(float(box_extent.length()), 15.0)
        fov_deg = 36.0
        cam_dist_cm = (radius_cm * 1.24) / max(math.sin(math.radians(fov_deg * 0.5)), 0.15)
        fg_max_depth_cm = cam_dist_cm + radius_cm * 3.5

        # 2. Spawn standardized 3-point studio lookdev directional lights
        def _spawn_dir_light(pitch: float, yaw: float, intensity: float, cast_shadows: bool) -> Any:
            la = actor_sub.spawn_actor_from_class(
                unreal.DirectionalLight,
                stage_origin + unreal.Vector(0.0, 0.0, 500.0),
                unreal.Rotator(0.0, 0.0, 0.0),
                transient=True,
            )
            la.set_actor_rotation(unreal.Rotator(roll=0.0, pitch=pitch, yaw=yaw), False)
            spawned_actors.append(la)
            lc = la.light_component
            lc.set_mobility(unreal.ComponentMobility.MOVABLE)
            lc.set_intensity(intensity)
            lc.set_cast_shadows(cast_shadows)
            lc.set_editor_property("contact_shadow_length", 0.0)
            return la

        _spawn_dir_light(pitch=-28.0, yaw=145.0, intensity=5.5, cast_shadows=True)
        _spawn_dir_light(pitch=-14.0, yaw=-135.0, intensity=2.4, cast_shadows=False)
        _spawn_dir_light(pitch=-25.0, yaw=-25.0, intensity=3.2, cast_shadows=False)

        # 3. Spawn SceneCapture2D with PRM_USE_SHOW_ONLY_LIST so background depth is 100% clean
        cap_actor = actor_sub.spawn_actor_from_class(
            unreal.SceneCapture2D, stage_origin, unreal.Rotator(0.0, 0.0, 0.0), transient=True
        )
        spawned_actors.append(cap_actor)
        cap = cap_actor.capture_component2d
        cap.set_editor_property("primitive_render_mode", unreal.SceneCapturePrimitiveRenderMode.PRM_USE_SHOW_ONLY_LIST)
        cap.clear_show_only_components()
        cap.show_only_actor_components(target_actor, True)
        cap.set_editor_property("capture_every_frame", False)
        cap.set_editor_property("capture_on_movement", False)
        cap.set_editor_property("always_persist_rendering_state", True)
        cap.set_editor_property("override_virtual_texture_throttle", True)
        cap.set_editor_property("fov_angle", fov_deg)
        cap.set_editor_property("post_process_blend_weight", 1.0)

        pp = cap.get_editor_property("post_process_settings")
        pp.set_editor_property("override_auto_exposure_method", True)
        pp.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_BASIC)
        pp.set_editor_property("override_auto_exposure_min_brightness", True)
        pp.set_editor_property("auto_exposure_min_brightness", 1.0)
        pp.set_editor_property("override_auto_exposure_max_brightness", True)
        pp.set_editor_property("auto_exposure_max_brightness", 1.0)
        pp.set_editor_property("override_motion_blur_amount", True)
        pp.set_editor_property("motion_blur_amount", 0.0)
        amb_cube = unreal.load_asset("/Engine/MapTemplates/Sky/DaylightAmbientCubemap")
        if amb_cube:
            pp.set_editor_property("ambient_cubemap", amb_cube)
            pp.set_editor_property("override_ambient_cubemap_intensity", True)
            pp.set_editor_property("ambient_cubemap_intensity", 0.85)
        cap.set_editor_property("post_process_settings", pp)

        rt_f32 = unreal.RenderingLibrary.create_render_target2d(
            world, res, res, unreal.TextureRenderTargetFormat.RTF_RGBA32F, unreal.LinearColor(0, 0, 0, 0), False, False
        )
        rt_f16 = unreal.RenderingLibrary.create_render_target2d(
            world, res, res, unreal.TextureRenderTargetFormat.RTF_RGBA16F, unreal.LinearColor(0, 0, 0, 0), False, False
        )
        rts_to_release.extend([rt_f32, rt_f16])

        def _aim_camera(yaw_deg: float, elev_deg: float = 8.0) -> None:
            yr = math.radians(yaw_deg)
            er = math.radians(elev_deg)
            horiz = cam_dist_cm * math.cos(er)
            cam_pos = unreal.Vector(
                float(box_origin.x + horiz * math.cos(yr)),
                float(box_origin.y + horiz * math.sin(yr)),
                float(box_origin.z + cam_dist_cm * math.sin(er)),
            )
            look_rot = unreal.MathLibrary.find_look_at_rotation(cam_pos, box_origin)
            cap_actor.set_actor_location_and_rotation(cam_pos, look_rot, False, False)

        def _capture_raw(source_enum: Any, rt: Any, warmup: int = 1) -> list[Any]:
            cap.set_editor_property("capture_source", source_enum)
            cap.set_editor_property("texture_target", rt)
            for _ in range(max(1, warmup)):
                cap.capture_scene()
            return list(unreal.RenderingLibrary.read_render_target_raw_pixel_area(world, rt, 0, 0, res, res, False))

        # Rigged UE5 SkeletalMeshes face +Y by convention (yaw 90), while props/StaticMeshes often face +X (yaw 0).
        # Always put the straight-on Front silhouette in Column 1, 3/4 Oblique in Column 2, and 90-deg Profile in Column 3.
        if target_skel_comp is not None:
            views_spec = [
                ("FRONT_Y90", 90.0),
                ("OBLIQUE_52", 52.0),
                ("SIDE_X0", 0.0),
            ]
        else:
            views_spec = [
                ("FRONT_X0", 0.0),
                ("OBLIQUE_38", 38.0),
                ("SIDE_Y90", 90.0),
            ]
        coplanar_tol = max(2.0, radius_cm * 0.018)

        view_metrics: list[ViewGbufferMetric] = []
        front_buffers: dict[str, Any] = {}
        lit_tiles_rgb: list[bytearray] = []
        min_ps_instructions: int | None = None

        for v_idx, (v_name, v_yaw) in enumerate(views_spec):
            _aim_camera(v_yaw, elev_deg=8.0)
            if v_idx == 0:
                # Fire 1 prime capture so UE 5.9 auto-applies any lazy MATUSAGE_Nanite / MATUSAGE_SkeletalMesh flags,
                # synchronously finish both FMaterialShaderMap compilation (get_statistics) and FTextureCompilingManager +
                # full Mip-0 residency (set_force_mip_levels_to_be_resident), then toggle visibility to recreate FSceneProxy!
                _capture_raw(unreal.SceneCaptureSource.SCS_FINAL_TONE_CURVE_HDR, rt_f16, warmup=1)
                for slot_label, mat_iface in mat_interfaces:
                    if not mat_iface:
                        continue
                    try:
                        mat_iface.set_force_mip_levels_to_be_resident(True, True, 30.0, 0, True)
                    except Exception:
                        pass
                    try:
                        used_tex = unreal.MaterialEditingLibrary.get_material_used_textures(mat_iface)
                        tex_desc = [
                            f"{t.get_name()}({int(t.blueprint_get_built_texture_size().x)}x{int(t.blueprint_get_built_texture_size().y)},vt={bool(t.get_editor_property('virtual_texture_streaming'))})"
                            for t in used_tex
                            if t
                        ]
                    except Exception as tex_exc:
                        tex_desc = [f"tex_err:{tex_exc}"]
                    try:
                        st = unreal.MaterialEditingLibrary.get_statistics(mat_iface)
                        ps_instr = int(st.num_pixel_shader_instructions)
                        if ps_instr > 0:
                            min_ps_instructions = (
                                ps_instr if min_ps_instructions is None else min(min_ps_instructions, ps_instr)
                            )
                        unreal.log(
                            f"[Gate2] {slot_label} ({mat_iface.get_path_name()}): ps_instr={ps_instr}, samplers={st.num_samplers}, textures={tex_desc}"
                        )
                        if ps_instr <= 0 and f"{slot_label}:CompileFailed" not in fallback_slots:
                            fallback_slots.append(f"{slot_label}:CompileFailed")
                    except Exception as comp_exc:
                        fallback_slots.append(f"{slot_label}:CompileError({comp_exc})")
                for comp in target_actor.get_components_by_class(unreal.MeshComponent):
                    comp.set_visibility(False, True)
                    comp.set_visibility(True, True)
                cap.clear_show_only_components()
                cap.show_only_actor_components(target_actor, True)
            # Warmup full shading pipeline first so PSOs and Virtual Textures converge
            final_samples = _capture_raw(unreal.SceneCaptureSource.SCS_FINAL_TONE_CURVE_HDR, rt_f16, warmup=warmup_frames)
            hdr_samples = _capture_raw(unreal.SceneCaptureSource.SCS_SCENE_COLOR_HDR, rt_f16, warmup=1)
            depth_samples = _capture_raw(unreal.SceneCaptureSource.SCS_SCENE_DEPTH, rt_f32, warmup=1)
            norm_samples = _capture_raw(unreal.SceneCaptureSource.SCS_NORMAL, rt_f32, warmup=1)
            base_samples = _capture_raw(unreal.SceneCaptureSource.SCS_BASE_COLOR, rt_f16, warmup=1)

            total_px = res * res
            depth_floats = [float(d.r) for d in depth_samples]
            fg_mask = [0.05 < dv < fg_max_depth_cm for dv in depth_floats]
            fg_count = sum(fg_mask)
            decoded_normals, norm_vecs, norm_is_signed = _decode_gbuffer_normals(norm_samples, fg_mask)
            pinholes, needles, _, pinhole_mask = _analyze_depth_mask(
                fg_mask, depth_floats, res, res, coplanar_tol, normals_xyz=decoded_normals
            )

            # Foreground photometric & G-Buffer statistics (with spatial checkerboard WorldGridMaterial verification)
            bc_mean, dark_ratio, white_ratio, checker_score = _compute_worldgrid_checkerboard_score(
                base_samples, fg_mask, res, res, min_ps_instructions=min_ps_instructions
            )
            hdr_lums: list[float] = []
            fin_lums: list[float] = []

            for idx, is_fg in enumerate(fg_mask):
                if not is_fg:
                    continue
                hc = hdr_samples[idx]
                hdr_lums.append(0.2126 * float(hc.r) + 0.7152 * float(hc.g) + 0.0722 * float(hc.b))

                fc = final_samples[idx]
                fin_lums.append(0.2126 * float(fc.r) + 0.7152 * float(fc.g) + 0.0722 * float(fc.b))

            n_fg = max(1, len(fin_lums))

            if hdr_lums:
                hdr_sorted = sorted(hdr_lums)
                hdr_p99 = hdr_sorted[min(len(hdr_sorted) - 1, int(len(hdr_sorted) * 0.99))]
            else:
                hdr_p99 = 0.0

            fin_mean = sum(fin_lums) / n_fg if fin_lums else 0.0
            clip_ratio = sum(1 for v in fin_lums if v >= 0.985) / n_fg if fin_lums else 0.0
            crush_ratio = sum(1 for v in fin_lums if v <= 0.012) / n_fg if fin_lums else 0.0

            # Angular normal spread (deg)
            if len(norm_vecs) >= 8:
                mx = sum(v[0] for v in norm_vecs) / len(norm_vecs)
                my = sum(v[1] for v in norm_vecs) / len(norm_vecs)
                mz = sum(v[2] for v in norm_vecs) / len(norm_vecs)
                ml = max(1e-5, math.sqrt(mx * mx + my * my + mz * mz))
                mx, my, mz = mx / ml, my / ml, mz / ml
                ang_sum = sum(
                    math.degrees(math.acos(max(-1.0, min(1.0, v[0] * mx + v[1] * my + v[2] * mz))))
                    for v in norm_vecs
                )
                norm_spread_deg = ang_sum / len(norm_vecs)
            else:
                norm_spread_deg = 0.0

            view_metrics.append(
                ViewGbufferMetric(
                    view_name=v_name,
                    yaw_deg=v_yaw,
                    foreground_pixels=fg_count,
                    foreground_coverage_pct=round(100.0 * fg_count / total_px, 2),
                    interior_pinhole_pixels=pinholes,
                    detached_spike_needle_pixels=needles,
                    base_color_mean_lum=round(bc_mean, 4),
                    dark_coal_albedo_ratio=round(dark_ratio, 4),
                    blown_white_albedo_ratio=round(white_ratio, 4),
                    checkerboard_suspect_score=round(checker_score, 4),
                    world_normal_variation_deg=round(norm_spread_deg, 2),
                    pre_tonemap_hdr_p99_lum=round(hdr_p99, 4),
                    post_tonemap_mean_lum=round(fin_mean, 4),
                    highlight_clip_ratio=round(clip_ratio, 4),
                    shadow_crush_ratio=round(crush_ratio, 4),
                )
            )

            # Build lit sRGB tile over dark slate cyclorama
            lit_tile = bytearray(res * res * 3)
            for idx in range(total_px):
                y_row = idx // res
                bg_byte = int(46 - 14 * (y_row / max(1, res - 1)))
                if fg_mask[idx]:
                    fc = final_samples[idx]
                    lit_tile[idx * 3] = _linear_to_srgb_byte(float(fc.r))
                    lit_tile[idx * 3 + 1] = _linear_to_srgb_byte(float(fc.g))
                    lit_tile[idx * 3 + 2] = _linear_to_srgb_byte(float(fc.b))
                else:
                    lit_tile[idx * 3] = bg_byte
                    lit_tile[idx * 3 + 1] = bg_byte + 2
                    lit_tile[idx * 3 + 2] = bg_byte + 6
            _draw_text_rgb_bytes(lit_tile, res, res, f"LIT {v_name}", 10, 10, (235, 240, 248), scale=2)
            lit_tiles_rgb.append(lit_tile)

            if v_idx == 0:
                front_buffers = {
                    "fg_mask": fg_mask,
                    "pinhole_mask": pinhole_mask,
                    "base": base_samples,
                    "norm": norm_samples,
                    "norm_is_signed": norm_is_signed,
                    "decoded_normals": decoded_normals,
                    "depth": depth_samples,
                }

        # 4. Optional Automatic AgentDataOptics / PhysicsDirector C++ VRAM & Modular Seam Hook (Zero-Plugin Safe!)
        # Run BEFORE the animation sweep so Body, Face, and all followers remain in exact bind pose matching
        # box_origin / radius_cm (never comparing a posed Body against a bind-pose Face).
        ado_stamp: dict[str, Any] | None = None
        seam_audit: dict[str, Any] | None = None
        optics_warnings: list[str] = []
        optics_sub = None
        optics_provider = None
        for sub_name in ("AgentDataOpticsSubsystem", "PhysicsDirectorAgentSubsystem", "PhysicsPainterAgentSubsystem"):
            if hasattr(unreal, sub_name):
                try:
                    cand_sub = unreal.get_editor_subsystem(getattr(unreal, sub_name))
                    if cand_sub is not None:
                        optics_sub = cand_sub
                        optics_provider = sub_name
                        break
                except Exception as exc:
                    optics_warnings.append(f"OPTICS_SUBSYSTEM_LOAD_ERROR ({sub_name}: {type(exc).__name__}: {exc})")

        target_prim_comp = target_skel_comp
        if target_prim_comp is None and target_actor is not None:
            mesh_comps = sorted(
                list(target_actor.get_components_by_class(unreal.MeshComponent)),
                key=lambda c: str(c.get_name()).lower(),
            )
            if mesh_comps:
                target_prim_comp = mesh_comps[0]

        if optics_sub is not None and target_prim_comp is not None:
            try:
                v_res = None
                if hasattr(optics_sub, "run_mesh_data_optics"):
                    v_res = optics_sub.run_mesh_data_optics(
                        target_prim_comp,
                        box_origin,
                        unreal.Vector(0.0, 1.0, 0.0),
                        radius_cm,
                    )
                elif target_skel_comp is not None and hasattr(optics_sub, "validate_actual_rendered_mesh"):
                    v_res = optics_sub.validate_actual_rendered_mesh(
                        target_skel_comp,
                        box_origin,
                        unreal.Vector(0.0, 1.0, 0.0),
                        radius_cm,
                    )
                if v_res is not None:
                    folded_tris = int(
                        getattr(
                            v_res,
                            "gpu_folded_or_degenerate_triangle_count",
                            getattr(v_res, "gpu_folded_or_inverted_triangle_count", 0),
                        )
                    )
                    ado_stamp = {
                        "provider": optics_provider,
                        "read_gpu_skincache_vram": bool(getattr(v_res, "read_actual_gpu_skin_cache_vram", False)),
                        "folded_or_inverted_tris": folded_tris,
                        "max_edge_stretch_ratio": round(float(getattr(v_res, "gpu_max_edge_stretch_ratio", 1.0)), 4),
                        "gbuffer_pinholes": int(getattr(v_res, "gbuffer_background_pinhole_pixel_count", 0)),
                    }
            except Exception as exc:
                ado_stamp = None
                optics_warnings.append(f"DATA_OPTICS_VRAM_ERROR ({optics_provider}: {type(exc).__name__}: {exc})")

            # Optional modular Body <-> Face multi-LOD seam differential check for MetaHuman / modular Blueprints
            if target_actor is not None and hasattr(optics_sub, "run_modular_seam_differential_optics"):
                try:
                    body_c = face_c = None
                    for skc in sorted(
                        list(target_actor.get_components_by_class(unreal.SkeletalMeshComponent)),
                        key=lambda c: str(c.get_name()).lower(),
                    ):
                        nm = skc.get_name().lower()
                        if nm == "body":
                            body_c = skc
                        elif nm == "face":
                            face_c = skc
                    if body_c is not None and face_c is not None:
                        seam_png = (out_path / "ue_gpu_modular_seam_diff.png").as_posix()
                        s_res = optics_sub.run_modular_seam_differential_optics(body_c, face_c, 384, seam_png, True)
                        seam_audit = {
                            "provider": optics_provider,
                            "passed": bool(getattr(s_res, "passed", True)),
                            "primary_seam_cause": str(getattr(s_res, "primary_seam_cause", "NONE")),
                            "failure_codes": list(getattr(s_res, "failure_codes", [])),
                            "vram_position_gap_p95_mm": round(float(getattr(s_res, "vram_position_gap_p95_mm", 0.0)), 4),
                            "vram_normal_divergence_p95_deg": round(float(getattr(s_res, "vram_normal_divergence_p95_deg", 0.0)), 3),
                            "worst_lod_normal_divergence_p95_deg": round(float(getattr(s_res, "worst_lod_normal_divergence_p95_deg", 0.0)), 3),
                            "background_crack_pixels": int(getattr(s_res, "background_crack_pixel_count", 0)),
                            "contact_shadow_contrib_p95": round(float(getattr(s_res, "contact_shadow_contribution_p95", 0.0)), 4),
                            "diagnostic_strip_png": seam_png,
                        }
                except Exception as exc:
                    seam_audit = None
                    optics_warnings.append(f"MODULAR_SEAM_AUDIT_ERROR ({optics_provider}: {type(exc).__name__}: {exc})")

        # 5. Optional Multi-Frame GPU Motion & Skinning-Spike Proof (SkeletalMesh + AnimSequence)
        motion_metric: MotionGpuMetric | None = None
        anim_missing = False
        anim_no_skel_warning = ""
        if anim_path:
            anim_asset = unreal.load_asset(anim_path)
            if not anim_asset:
                anim_missing = True
            elif target_skel_comp is None:
                anim_no_skel_warning = (
                    f"ANIM_IGNORED_NO_SKELETAL_COMPONENT ({anim_path}: asset {asset_cls} has no SkeletalMeshComponent)"
                )
            else:
                _aim_camera(38.0, elev_deg=8.0)
                try:
                    play_len = float(anim_asset.get_play_length())
                except Exception:
                    play_len = float(anim_asset.get_editor_property("sequence_length"))
                play_len = max(0.05, play_len)

                phases = [0.0, 0.25, 0.50, 0.75]
                phase_depths: list[list[float]] = []
                bbox_areas: list[int] = []
                max_needles = 0
                all_skc = list(target_actor.get_components_by_class(unreal.SkeletalMeshComponent))

                for ph in phases:
                    t_sec = ph * play_len
                    # Toggle mode -> OverrideAnimationData runs C++ InitializeAnimScriptInstance + TickAnimation(0) + RefreshBoneTransforms,
                    # and visibility toggle recreates scene proxies so GPU skinning buffers (and followers) update synchronously!
                    target_skel_comp.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
                    target_skel_comp.override_animation_data(anim_asset, False, False, t_sec, 0.0)
                    for skc in all_skc:
                        skc.set_visibility(False, True)
                        skc.set_visibility(True, True)
                    d_samp = _capture_raw(unreal.SceneCaptureSource.SCS_SCENE_DEPTH, rt_f32, warmup=2)
                    d_vals = [float(x.r) if 0.05 < float(x.r) < fg_max_depth_cm else fg_max_depth_cm for x in d_samp]
                    fg_m = [v < fg_max_depth_cm for v in d_vals]
                    _, ndl, bb, _ = _analyze_depth_mask(fg_m, d_vals, res, res, coplanar_tol)
                    max_needles = max(max_needles, ndl)
                    area = max(1, (bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1)) if bb[2] >= bb[0] else 1
                    bbox_areas.append(area)
                    phase_depths.append(d_vals)

                # Compute RMS depth delta across consecutive phases on union of foreground pixels
                rms_list: list[float] = []
                for i in range(1, len(phase_depths)):
                    d0, d1 = phase_depths[i - 1], phase_depths[i]
                    diffs = [
                        (a - b) ** 2
                        for a, b in zip(d0, d1)
                        if (a < fg_max_depth_cm or b < fg_max_depth_cm)
                    ]
                    if diffs:
                        rms_list.append(math.sqrt(sum(diffs) / len(diffs)))

                mean_rms = sum(rms_list) / len(rms_list) if rms_list else 0.0
                max_area_ratio = max(bbox_areas) / max(1, bbox_areas[0])
                motion_metric = MotionGpuMetric(
                    anim_asset_path=anim_path,
                    sampled_phases=len(phases),
                    mean_depth_delta_rms_cm=round(mean_rms, 3),
                    max_bbox_area_ratio_vs_rest=round(max_area_ratio, 3),
                    max_detached_needle_pixels=max_needles,
                )

        # 6. Evaluate Pass / Warn / Fail Rules
        rep = UEGpuAssetQAReport(
            status="PASS",
            asset_path=asset_path,
            asset_class=asset_cls,
            material_slot_count=len(mat_interfaces),
            world_grid_fallback_slots=fallback_slots,
            has_masked_materials=has_masked_mats,
            nanite_enabled=nanite_on,
            bounds_extent_cm=[round(float(box_extent.x), 2), round(float(box_extent.y), 2), round(float(box_extent.z), 2)],
            views=view_metrics,
            motion=motion_metric,
            data_optics_vram_stamp=ado_stamp,
            modular_seam_audit=seam_audit,
            physics_painter_vram_stamp=ado_stamp,
        )

        if fallback_slots:
            rep.flags.append(f"WORLD_GRID_FALLBACK_MATERIAL ({', '.join(fallback_slots)})")
        if anim_missing:
            rep.flags.append(f"ANIM_ASSET_NOT_FOUND ({anim_path})")
        if anim_no_skel_warning:
            rep.warnings.append(anim_no_skel_warning)
        if optics_warnings:
            rep.warnings.extend(optics_warnings)

        for vm in view_metrics:
            if vm.foreground_pixels < max(32, int(res * res * 0.005)):
                rep.flags.append(f"{vm.view_name}_EMPTY_OR_INVISIBLE_ON_GPU ({vm.foreground_pixels} px)")
                continue
            if not has_masked_mats:
                if vm.interior_pinhole_pixels > 4:
                    rep.flags.append(f"{vm.view_name}_INTERIOR_DEPTH_PINHOLES_OR_SEAM_CRACKS ({vm.interior_pinhole_pixels} px)")
                elif vm.interior_pinhole_pixels > 0:
                    rep.warnings.append(f"{vm.view_name}_MINOR_INTERIOR_PINHOLES ({vm.interior_pinhole_pixels} px)")
            elif vm.interior_pinhole_pixels > max(90, int(vm.foreground_pixels * 0.06)):
                rep.warnings.append(
                    f"{vm.view_name}_HEAVY_MASKED_CUTOUT_PINHOLES ({vm.interior_pinhole_pixels} px across BLEND_Masked slots)"
                )

            if vm.detached_spike_needle_pixels > 10:
                rep.flags.append(f"{vm.view_name}_DETACHED_GEOMETRY_SPIKE_NEEDLES ({vm.detached_spike_needle_pixels} px)")

            if vm.checkerboard_suspect_score >= 0.90 and not fallback_slots:
                rep.flags.append(
                    f"{vm.view_name}_UNCOMPILED_OR_WORLDGRID_FALLBACK_G_BUFFER (achromatic 0.111 WorldGrid checkerboard detected on GPU)"
                )
            elif vm.checkerboard_suspect_score > 0.085 and not fallback_slots:
                rep.warnings.append(f"{vm.view_name}_GREY_CHECKERBOARD_FALLBACK_SUSPECT (score {vm.checkerboard_suspect_score:.3f})")

            # Note: under UE 5.9 Substrate (r.Substrate=1), SCS_BaseColor outputs DiffuseAlbedo = BaseColor * (1 - Metallic),
            # which is physically 0.0 on pure metals while specular F0 lights the asset brightly in FinalColor/SceneColorHDR.
            if vm.dark_coal_albedo_ratio > 0.35 and vm.post_tonemap_mean_lum < 0.08:
                rep.warnings.append(f"{vm.view_name}_COAL_BLACK_PBR_ALBEDO ({vm.dark_coal_albedo_ratio * 100:.1f}% < 0.015 linear)")
            if vm.blown_white_albedo_ratio > 0.25:
                rep.warnings.append(f"{vm.view_name}_BLOWN_WHITE_PBR_ALBEDO ({vm.blown_white_albedo_ratio * 100:.1f}% > 0.85 linear)")

        if motion_metric is not None:
            if motion_metric.mean_depth_delta_rms_cm < 0.20:
                rep.flags.append(
                    f"FROZEN_GPU_ANIMATION_ZERO_MOTION (RMS depth delta {motion_metric.mean_depth_delta_rms_cm:.3f} cm)"
                )
            if motion_metric.max_bbox_area_ratio_vs_rest > 2.35:
                rep.flags.append(
                    f"SKINNING_EXPLOSION_BBOX_SPIKE (frame bbox {motion_metric.max_bbox_area_ratio_vs_rest:.2f}x rest)"
                )
            if motion_metric.max_detached_needle_pixels > 14:
                rep.flags.append(
                    f"ANIMATED_SKINNING_NEEDLE_SPIKES ({motion_metric.max_detached_needle_pixels} detached px)"
                )

        if ado_stamp and ado_stamp.get("folded_or_inverted_tris", 0) > 25:
            rep.warnings.append(f"VRAM_FOLDED_TRIANGLES ({ado_stamp['folded_or_inverted_tris']})")

        if seam_audit and not seam_audit.get("passed", True):
            seam_codes = [str(c) for c in (seam_audit.get("failure_codes") or []) if str(c).strip()]
            codes_suffix = f" codes=[{', '.join(seam_codes)}]" if seam_codes else ""
            rep.flags.append(
                f"MODULAR_SEAM_DEFECT ({seam_audit.get('primary_seam_cause', 'UNKNOWN')}: "
                f"gapP95={seam_audit.get('vram_position_gap_p95_mm', 0.0):.2f}mm, "
                f"worstLodNormP95={seam_audit.get('worst_lod_normal_divergence_p95_deg', 0.0):.1f}deg, "
                f"cracks={seam_audit.get('background_crack_pixels', 0)}){codes_suffix}"
            )
            for code in seam_codes:
                if code not in ("NONE", "OK", "PASS") and code not in rep.flags:
                    rep.flags.append(code)

        rep.status = "FAIL" if rep.flags else ("WARN" if rep.warnings else "PASS")

        # 7. Stitch 3x2 Diagnostic GPU Buffer Sheet (Row 1: 3 Lit Angles; Row 2: BaseColor | WorldNormal | Depth+Pinholes)
        row2_tiles: list[bytearray] = []
        if front_buffers:
            fg_m = front_buffers["fg_mask"]
            ph_m = front_buffers["pinhole_mask"]
            base_s = front_buffers["base"]
            norm_s = front_buffers["norm"]
            norm_signed_frame = bool(front_buffers.get("norm_is_signed", True))
            dep_s = front_buffers["depth"]

            bc_tile = bytearray(res * res * 3)
            nm_tile = bytearray(res * res * 3)
            dp_tile = bytearray(res * res * 3)

            fg_depths = [float(dep_s[i].r) for i, f in enumerate(fg_m) if f]
            d_min = min(fg_depths) if fg_depths else (cam_dist_cm - radius_cm)
            d_span = max(1.0, (max(fg_depths) - d_min) if fg_depths else (2.0 * radius_cm))

            for idx in range(res * res):
                if fg_m[idx]:
                    bc = base_s[idx]
                    bc_tile[idx * 3] = _linear_to_srgb_byte(float(bc.r))
                    bc_tile[idx * 3 + 1] = _linear_to_srgb_byte(float(bc.g))
                    bc_tile[idx * 3 + 2] = _linear_to_srgb_byte(float(bc.b))

                    nc = norm_s[idx]
                    nx, ny, nz = float(nc.r), float(nc.g), float(nc.b)
                    if norm_signed_frame:
                        nx, ny, nz = nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5
                    nm_tile[idx * 3] = max(0, min(255, int(nx * 255.0 + 0.5)))
                    nm_tile[idx * 3 + 1] = max(0, min(255, int(ny * 255.0 + 0.5)))
                    nm_tile[idx * 3 + 2] = max(0, min(255, int(nz * 255.0 + 0.5)))

                    dn = 1.0 - max(0.0, min(1.0, (float(dep_s[idx].r) - d_min) / d_span))
                    db = int(55 + dn * 190)
                    dp_tile[idx * 3] = db
                    dp_tile[idx * 3 + 1] = db
                    dp_tile[idx * 3 + 2] = min(255, db + 10)
                elif ph_m[idx]:
                    # Highlight interior pinholes / seam cracks in bright diagnostic red!
                    dp_tile[idx * 3] = 255
                    dp_tile[idx * 3 + 1] = 32
                    dp_tile[idx * 3 + 2] = 32
                else:
                    for t in (bc_tile, nm_tile, dp_tile):
                        t[idx * 3] = 24
                        t[idx * 3 + 1] = 26
                        t[idx * 3 + 2] = 30

            _draw_text_rgb_bytes(bc_tile, res, res, "GBUFFER BASECOLOR", 10, 10, (235, 240, 248), scale=2)
            _draw_text_rgb_bytes(nm_tile, res, res, "GBUFFER WORLDNORMAL", 10, 10, (235, 240, 248), scale=2)
            _draw_text_rgb_bytes(dp_tile, res, res, "FLOAT32 DEPTH + PINHOLES", 10, 10, (235, 240, 248), scale=2)
            row2_tiles = [bc_tile, nm_tile, dp_tile]

        if len(lit_tiles_rgb) == 3 and len(row2_tiles) == 3:
            banner_h = 56
            sheet_w = res * 3
            sheet_h = banner_h + res * 2
            sheet = bytearray(sheet_w * sheet_h * 3)
            for i in range(0, banner_h * sheet_w * 3, 3):
                sheet[i] = 18
                sheet[i + 1] = 20
                sheet[i + 2] = 24

            st_rgb = (55, 225, 105) if rep.status == "PASS" else ((245, 195, 50) if rep.status == "WARN" else (245, 75, 75))
            _draw_text_rgb_bytes(
                sheet,
                sheet_w,
                sheet_h,
                f"GATE 2 UE5.9 GPU QA: {rep.status} | {asset_cls} | SLOTS: {rep.material_slot_count}",
                14,
                10,
                st_rgb,
                scale=2,
            )
            _draw_text_rgb_bytes(
                sheet,
                sheet_w,
                sheet_h,
                f"PINHOLES: {sum(v.interior_pinhole_pixels for v in view_metrics)} | FLAGS: {len(rep.flags)} WARN: {len(rep.warnings)}",
                14,
                32,
                (210, 218, 230),
                scale=2,
            )

            for r_idx, tiles in enumerate((lit_tiles_rgb, row2_tiles)):
                y_base = banner_h + r_idx * res
                for c_idx, tile in enumerate(tiles):
                    x_base = c_idx * res
                    for ty in range(res):
                        dst_off = ((y_base + ty) * sheet_w + x_base) * 3
                        src_off = ty * res * 3
                        sheet[dst_off : dst_off + res * 3] = tile[src_off : src_off + res * 3]

            png_path = out_path / "qa_ue_gpu_strip.png"
            _write_rgb_png(png_path, sheet_w, sheet_h, sheet)
            rep.gpu_contact_sheet_path = str(png_path)

        (out_path / "ue_gpu_qa_report.json").write_text(json.dumps(asdict(rep), indent=2, allow_nan=False), encoding="utf-8")
        return rep

    finally:
        for rt in rts_to_release:
            try:
                unreal.RenderingLibrary.release_render_target2d(rt)
            except Exception:
                pass
        for act in reversed(spawned_actors):
            try:
                actor_sub.destroy_actor(act)
            except Exception:
                pass
        for env_act, saved in reversed(hidden_env_actors):
            try:
                if "ppv_enabled" in saved:
                    env_act.set_editor_property("enabled", saved["ppv_enabled"])
                if "hidden_in_game" in saved:
                    env_act.set_actor_hidden_in_game(saved["hidden_in_game"])
                if "hidden_in_editor" in saved:
                    env_act.set_is_temporarily_hidden_in_editor(saved["hidden_in_editor"])
                for sc, was_vis in saved.get("comp_vis", []):
                    try:
                        sc.set_visibility(was_vis, False)
                    except Exception:
                        pass
            except Exception:
                pass


def _resolve_in_engine_config(argv: list[str] | None = None) -> dict[str, Any] | None:
    """Resolve run config inside Unreal from ENV_CONFIG_KEY or direct -ExecutePythonScript CLI args."""
    raw = os.environ.get(ENV_CONFIG_KEY, "").strip()
    if raw:
        return json.loads(raw)
    parser = _build_cli_parser(require_uproject=False)
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not args.asset:
        return None
    slug = args.asset.rstrip("/").split("/")[-1]
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"ue_qa_{slug}").resolve()
    return {
        "asset_path": args.asset,
        "anim_path": args.anim,
        "out_dir": str(out_dir),
        "res": max(128, min(1024, int(args.res))),
        "warmup_frames": max(4, min(48, int(args.warmup_frames))),
        "strict": bool(args.strict),
    }


def _run_inside_unreal_from_env() -> int:
    cfg = _resolve_in_engine_config()
    if cfg is None:
        msg = (
            f"[Gate2] ERROR: Neither {ENV_CONFIG_KEY} nor --asset CLI argument was provided. "
            'Pass --asset "/Game/Path/To/Asset" (and optional --out-dir, --anim, --res, --warmup-frames, --strict).'
        )
        try:
            import unreal as _ue_log

            _ue_log.log_error(msg)
        except Exception:
            pass
        sys.stderr.write(msg + "\n")
        return 2
    rep = inspect_ue_asset(
        asset_path=cfg["asset_path"],
        out_dir=cfg["out_dir"],
        anim_path=cfg.get("anim_path", ""),
        res=int(cfg.get("res", 384)),
        warmup_frames=int(cfg.get("warmup_frames", 14)),
    )
    if cfg.get("strict") and rep.status == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    try:
        import unreal as _ue_probe  # noqa: F401
        _in_ue = True
    except ImportError:
        _in_ue = False

    if _in_ue:
        sys.exit(_run_inside_unreal_from_env())
    else:
        sys.exit(_run_host_cli())
