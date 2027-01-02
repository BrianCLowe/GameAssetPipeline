"""
GameAssetPipeline — Gate 1: Headless Blender 5.3 3D Mesh, Topology & PBR QA Inspector

Loads a generated or polished 3D asset (.glb, .gltf, .fbx, .obj, .blend) in headless Blender 5.3
BEFORE spending credits on auto-rigging (Meshy) or importing into Unreal Engine 5.9, and produces:
  1. `mesh_qa_report.json` — Deterministic 3D geometry, cross-section Z-slice loop counts
     (catching webbed thighs and fused inner-arm/torso bridges), floating-island audit,
     hard-surface bevel/razor-edge audit, and PBR texture de-muddying telemetry
     (baked-AO shadow mud correlation, flat dummy roughness detection, normal map checks).
     `surface_optics` holds the measurements of scripts/surface_optics.py: ripple in reflections, parts facing inwards,
     triangles on unpainted texture, and which features (glow, glass, moving parts) really exist.
  2. `qa_mesh_aov_strip.png` — Uncamouflaged 4-Row x 4-Angle Contact Sheet:
       - Row 1: RAW CLAY (pure triangle geometry, NO albedo or normal-map camouflage)
       - Row 2: SHADING NORMALS (world-space normals including active normal maps, flagging seam flips)
       - Row 3: LIT PBR BEAUTY (neutral 3-point softbox studio lighting)
       - Row 4: REFLECTION STRIPES (smooth panels show clean bands, rippled ones break them up; back faces are magenta)
     across `Front (0 deg) | Oblique (35 deg) | Left (90 deg) | Back (180 deg)`.
  3. Optional `qa_reference_match_strip.png` + `reference_views` telemetry (`--ref-front`, `--ref-side`, `--ref-back`,
     `--ref-top`, `--ref-front-three-quarter`, `--ref-rear-three-quarter`; the angled cameras are found from the outline):
       - Isotropic height-normalized Silhouette `IoU`, Overfill (Red = trim) & Underfill (Cyan = expand) %
       - 10-band Horizontal Z-Slice Calliper Width Error Table (`Z = 10%..93%`)
       - Interior Crease/Landmark Chamfer Alignment & CIE `L*a*b*` Chromaticity Delta.

Can be invoked EITHER directly from standard Python (auto-launches Blender 5.3 headlessly)
OR via `scripts/run_blender.ps1`:
  python scripts/mesh_qa_inspect.py --input model.glb --mode auto --out-dir output/qa_knight
  powershell -File scripts/run_blender.ps1 scripts/mesh_qa_inspect.py --input model.glb --mode biped
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _relaunch_inside_blender_if_needed() -> None:
    """Allow running `python scripts/mesh_qa_inspect.py ...` directly outside Blender."""
    try:
        import bpy  # noqa: F401
        return
    except ImportError:
        pass

    candidates = [
        os.environ.get("BLENDER_EXE", ""),
        r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
    ]
    blender_exe = next((p for p in candidates if p and os.path.isfile(p)), None)
    if not blender_exe:
        from shutil import which
        blender_exe = which("blender")
    if not blender_exe:
        sys.stderr.write("ERROR: Blender 5.3 executable not found. Set BLENDER_EXE or install Blender 5.3.\n")
        sys.exit(2)

    script_path = str(Path(__file__).resolve())
    import tempfile
    cache_dir = Path(__file__).resolve().parent / "Output" / "OptixCache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "GameAssetPipeline_OptixCache"
        cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OPTIX_CACHE_PATH", str(cache_dir))

    cmd = [
        blender_exe,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        script_path,
        "--",
        *sys.argv[1:],
    ]
    proc = subprocess.run(cmd, env=env)
    sys.exit(proc.returncode)


_relaunch_inside_blender_if_needed()

# Safe inside Blender Python from here down
import addon_utils  # noqa: E402
import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.kdtree import KDTree  # noqa: E402

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import garment_fit_optics  # noqa: E402
import character_roi_optics  # noqa: E402
import optics_draw  # noqa: E402
import reference_pose  # noqa: E402
import surface_optics  # noqa: E402

# Median ripple of glossy panels (scripts/surface_optics.py), in degrees. Calibrated 2027-01-02: scripted car 0.07,
# smooth balls and boxes 0.00, a 1 m ball with 2 mm lumps 0.32, Tripo car with visibly broken reflections 2.2.
RIPPLE_WARN_DEG = 0.8

# Calibrated Tier-1 character thresholds — overridden by scripts/optics_thresholds.json ["mesh_tier1"].
# Locked 2026-12-19 via scripts/calibration/run_calibration.py across 17 character corpus cases.
TIER1_CHARACTER_THRESHOLDS = {
    "face_3d_symmetry_p95_mm": {"warn": 2.0, "fail": 4.0},
    "face_depth_mirror_p95_mm": {"warn": 2.0, "fail": 4.0},
    "face_laplacian_roughness_p90": {"warn": 0.42, "fail": 0.48},
    "face_laplacian_umbrella_p90_mm": {"warn": 0.42, "fail": 0.50},
}


def _load_tier1_thresholds() -> dict:
    p = Path(_SCRIPTS_DIR) / "optics_thresholds.json"
    th = {k: dict(v) for k, v in TIER1_CHARACTER_THRESHOLDS.items()}
    try:
        data = json.loads(p.read_text(encoding="utf-8")).get("mesh_tier1", {})
        for k, v in data.items():
            if isinstance(v, dict) and k in th:
                th[k].update({kk: float(vv) for kk, vv in v.items() if kk in ("warn", "fail")})
    except (OSError, ValueError):
        pass
    return th


# ---------------------------------------------------------------------------
# Minimal 5x7 Pure-NumPy Bitmap Font (Zero PIL Dependency Inside Blender!)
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
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
}


def _draw_text_top_down(
    canvas: np.ndarray,
    text: str,
    x0: int,
    y0: int,
    color: tuple[float, float, float, float] = (0.94, 0.95, 0.97, 1.0),
    scale: int = 2,
) -> None:
    """Draw crisp bitmap text onto an (H, W, 4) top-down float32 RGBA canvas."""
    h, w, _ = canvas.shape
    cx = x0
    col = np.array(color, dtype=np.float32)
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    py0 = y0 + gy * scale
                    py1 = min(h, py0 + scale)
                    px0 = cx + gx * scale
                    px1 = min(w, px0 + scale)
                    if 0 <= py0 < h and 0 <= px0 < w:
                        canvas[py0:py1, px0:px1] = col
        cx += 6 * scale


# ---------------------------------------------------------------------------
# Dataclasses for Structured JSON Output
# ---------------------------------------------------------------------------
@dataclass
class SliceLoopMetric:
    label: str
    height_fraction: float
    z_m: float
    loop_count: int
    total_perimeter_m: float


@dataclass
class PbrSlotMetric:
    material_name: str
    has_base_color_tex: bool = False
    has_roughness_tex: bool = False
    has_metallic_tex: bool = False
    has_normal_tex: bool = False
    base_color_pixels_read: bool = False
    roughness_pixels_read: bool = False
    normal_pixels_read: bool = False
    normal_colorspace: str = ""
    base_color_mean_lum: float = 0.0
    dark_albedo_ratio: float = 0.0
    bright_hotspot_ratio: float = 0.0
    roughness_mean: float = 0.5
    roughness_std: float = 0.0
    normal_xy_std: float = 0.0
    normal_green_mean_bias: float = 0.0


@dataclass
class ZCaliperSlice:
    z_pct: int
    ref_span_norm: float
    mesh_span_norm: float
    width_error_pct: float


@dataclass
class ReferenceViewMetric:
    view_name: str  # "FRONT", "SIDE", "BACK", "TOP", "FRONT_THREE_QUARTER", "REAR_THREE_QUARTER"
    reference_path: str
    auto_mirrored_horizontal: bool
    silhouette_iou: float
    overfill_excess_pct: float
    underfill_missing_pct: float
    ref_aspect_w_over_h: float
    mesh_aspect_w_over_h: float
    aspect_error_pct: float
    interior_crease_alignment: float
    chroma_delta_ab: float
    lightness_bias_l: float
    worst_caliper_z_pct: int
    worst_caliper_error_pct: float
    z_calipers: list[ZCaliperSlice] = field(default_factory=list)
    camera_yaw_deg: float = 0.0
    camera_pitch_deg: float = 0.0
    reference_quarter_turns: int = 0
    reference_cutout_solidity: float = 1.0


@dataclass
class MeshQAReport:
    status: str  # "PASS", "WARN", "FAIL"
    input_path: str
    resolved_mode: str  # "biped", "prop", "hard_surface"
    mesh_object_count: int
    has_armature: bool
    bone_count: int
    vertex_count: int
    triangle_count: int
    uv_layer_count: int
    material_slot_count: int
    bounds_min_m: list[float]
    bounds_max_m: list[float]
    size_xyz_m: list[float]
    sole_z_offset_mm: float
    center_xy_offset_mm: float
    width_to_depth_ratio: float
    bilateral_x_symmetry_ratio: float
    welded_island_count: int
    largest_island_tri_fraction: float
    floating_trash_island_count: int
    non_manifold_edge_ratio: float
    inconsistent_winding_edge_ratio: float
    open_boundary_edge_count: int
    torn_seam_edge_count: int
    torn_rim_edge_count: int
    degenerate_triangle_count: int
    radial_outward_normal_score: float
    unbeveled_sharp_edge_ratio: float
    baked_ao_mud_correlation: float
    slice_loops: list[SliceLoopMetric] = field(default_factory=list)
    pbr_slots: list[PbrSlotMetric] = field(default_factory=list)
    reference_views: list[ReferenceViewMetric] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    aov_contact_sheet_path: str = ""
    reference_contact_sheet_path: str = ""
    ref_body_path: str = ""
    garment_fit: dict = field(default_factory=dict)
    garment_fit_strip_path: str = ""
    bbox_x_symmetry_ratio: float = 1.0  # legacy bounding-box-only ratio (== bilateral_x_symmetry_ratio)
    face_3d_symmetry_p95_mm: float | None = None
    body_3d_symmetry_p95_mm: float | None = None
    face_laplacian_roughness_p90: float | None = None
    face_laplacian_umbrella_p90_mm: float | None = None
    face_depth_mirror_p95_mm: float | None = None
    character_roi: dict = field(default_factory=dict)
    surface_optics: dict = field(default_factory=dict)
    face_roi_strip_path: str = ""
    hand_roi_strip_path: str = ""
    roi_dir: str = ""


# ---------------------------------------------------------------------------
# Scene Reset & Asset Import
# ---------------------------------------------------------------------------
def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_asset(input_path: Path) -> None:
    ext = input_path.suffix.lower()
    filepath = str(input_path)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=filepath)
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=filepath)
    else:
        raise ValueError(f"Unsupported 3D asset extension: {ext}")


def append_blend_asset(input_path: Path) -> list[bpy.types.Object]:
    """Append visible objects from the primary scene of a .blend file into the current scene."""
    existing_scenes = set(bpy.data.scenes)
    with bpy.data.libraries.load(str(input_path), link=False) as (data_from, data_to):
        if data_from.scenes:
            primary_scene = "Scene" if "Scene" in data_from.scenes else data_from.scenes[0]
            data_to.scenes = [primary_scene]
        else:
            data_to.objects = list(data_from.objects)

    appended: list[bpy.types.Object] = []
    cur_scene = bpy.context.scene
    scene_col = cur_scene.collection

    loaded_scenes = [s for s in (getattr(data_to, "scenes", None) or []) if s is not None and s not in existing_scenes]
    if loaded_scenes:
        src_scene = loaded_scenes[0]
        vl = src_scene.view_layers[0] if len(src_scene.view_layers) > 0 else None
        seen_ptrs: set[int] = set()
        if vl is not None:
            def _collect_visible(lc, out_list):
                if lc.exclude or lc.hide_viewport or lc.collection.hide_viewport:
                    return
                for o in lc.collection.objects:
                    ptr = o.as_pointer()
                    if ptr in seen_ptrs:
                        continue
                    if o.hide_viewport or o.hide_get(view_layer=vl):
                        continue
                    seen_ptrs.add(ptr)
                    out_list.append(o)
                for child in lc.children:
                    _collect_visible(child, out_list)

            _collect_visible(vl.layer_collection, appended)
        else:
            for o in src_scene.objects:
                ptr = o.as_pointer()
                if not o.hide_viewport and ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    appended.append(o)

        for obj in appended:
            try:
                scene_col.objects.link(obj)
            except RuntimeError:
                pass

        extra_objs = [o for o in list(src_scene.objects) if o.as_pointer() not in seen_ptrs]
        try:
            bpy.data.scenes.remove(src_scene, do_unlink=True)
        except Exception:
            pass
        for o in extra_objs:
            try:
                if o.users == 0:
                    bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError:
                pass
    else:
        for obj in (getattr(data_to, "objects", None) or []):
            if obj is None:
                continue
            try:
                scene_col.objects.link(obj)
            except RuntimeError:
                pass
            appended.append(obj)

    bpy.context.view_layer.update()
    return appended


# ---------------------------------------------------------------------------
# Evaluated Depsgraph World-Space BMesh Extraction & Topology Analysis
# ---------------------------------------------------------------------------
def build_combined_world_bmesh(mesh_objs: list[bpy.types.Object]) -> tuple[bmesh.types.BMesh, int]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm_combined = bmesh.new()
    max_uv_layers = 0

    for obj in mesh_objs:
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        if not eval_mesh:
            continue
        max_uv_layers = max(max_uv_layers, len(eval_mesh.uv_layers))
        bm_part = bmesh.new()
        bm_part.from_mesh(eval_mesh)
        bm_part.transform(eval_obj.matrix_world)
        if eval_obj.matrix_world.to_3x3().determinant() < 0.0:
            bmesh.ops.reverse_faces(bm_part, faces=bm_part.faces[:])
        bmesh.ops.triangulate(bm_part, faces=bm_part.faces[:])

        # Append into combined bmesh via temporary mesh datablock
        tmp_mesh = bpy.data.meshes.new("_qa_tmp_part")
        bm_part.to_mesh(tmp_mesh)
        bm_part.free()
        bm_combined.from_mesh(tmp_mesh)
        bpy.data.meshes.remove(tmp_mesh)
        eval_obj.to_mesh_clear()

    bm_combined.verts.ensure_lookup_table()
    bm_combined.edges.ensure_lookup_table()
    bm_combined.faces.ensure_lookup_table()
    return bm_combined, max_uv_layers


def count_torn_seam_edges(bm: bmesh.types.BMesh) -> tuple[int, int]:
    """Count open edges that run alongside another open edge, the two sides of a crack: all of them, and those on torn rims.

    Decimating a mesh whose vertices are still split along UV seams pulls the sides apart. The open
    rim of a cup or hem has no second rim within half an edge length, so it is not counted. Neither are the two
    rims of a narrow strip or card, which are joined by the faces between them.

    Both sides of a crack were one surface, so their edges run in opposite directions and they never face each other; a seam on
    a sharp corner can turn by a right angle or a little more. Separate pieces that only touch or overlap, as in models built
    from many parts, do this only here and there, so a rim counts as torn when a quarter of its edges do.
    That leaves about 300 of 150,000 open edges on a scripted car, against half or more on deliberately torn models.
    Only the nearest other rim counts: taking any rim in reach finds 2% more real tears and about six times more touching pieces.
    """
    rims = [e for e in bm.edges if e.is_boundary]
    if len(rims) < 2:
        return 0, 0
    tree = KDTree(len(rims) * 5)
    for i, e in enumerate(rims):
        a, b = e.verts[0].co, e.verts[1].co
        for k in range(5):
            tree.insert(a.lerp(b, k / 4.0), i)
    tree.balance()

    def along(e: bmesh.types.BMEdge) -> Vector:
        """Direction in which the edge's only face runs along it."""
        loop = e.link_loops[0]
        return (loop.link_loop_next.vert.co - loop.vert.co).normalized()

    min_facing, max_along = math.cos(math.radians(107.0)), -0.9
    torn: set[bmesh.types.BMEdge] = set()
    for e in rims:
        a, b = e.verts
        mid = (a.co + b.co) * 0.5
        joined = {v for w in e.link_faces[0].verts for f in w.link_faces for v in f.verts}
        near = [(d, j) for _, j, d in tree.find_range(mid, e.calc_length() * 0.5) if joined.isdisjoint(rims[j].link_faces[0].verts)]
        if near:
            other = rims[min(near)[1]]
            if e.link_faces[0].normal.dot(other.link_faces[0].normal) > min_facing and along(e).dot(along(other)) < max_along:
                torn.add(e)
    on_torn_rims = 0
    left = set(rims)
    while left:
        stack, rim = [left.pop()], []
        while stack:
            e = stack.pop()
            rim.append(e)
            for n in (n for v in e.verts for n in v.link_edges if n in left):
                left.discard(n)
                stack.append(n)
        hits = sum(e in torn for e in rim)
        on_torn_rims += hits if hits >= 0.25 * len(rim) else 0
    return len(torn), on_torn_rims


def compute_welded_islands_and_topology(
    bm_raw: bmesh.types.BMesh,
    diag_m: float,
) -> dict[str, Any]:
    """Weld 0.2 mm coincident UV-seam vertices to analyze true 3D connected islands & creases."""
    bm = bm_raw.copy()
    bad_verts = [
        v for v in bm.verts
        if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z))
    ]
    if bad_verts:
        bmesh.ops.delete(bm, geom=bad_verts, context="VERTS")
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0002)
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    total_faces = len(bm.faces)
    if total_faces == 0:
        bm.free()
        return {
            "welded_island_count": 0,
            "largest_island_tri_fraction": 0.0,
            "floating_trash_island_count": 0,
            "non_manifold_edge_ratio": 0.0,
            "inconsistent_winding_edge_ratio": 0.0,
            "open_boundary_edge_count": 0,
            "torn_seam_edge_count": 0,
            "torn_rim_edge_count": 0,
            "degenerate_triangle_count": 0,
            "radial_outward_normal_score": 1.0,
            "unbeveled_sharp_edge_ratio": 0.0,
            "bm_welded": bmesh.new(),
        }

    # Connected face islands via shared welded vertices
    visited = [False] * total_faces
    island_face_counts: list[int] = []
    island_diags: list[float] = []
    island_faces_list: list[list[int]] = []

    for f_idx, f in enumerate(bm.faces):
        if visited[f_idx]:
            continue
        stack = [f]
        visited[f_idx] = True
        count = 0
        f_indices: list[int] = []
        min_v = Vector((1e9, 1e9, 1e9))
        max_v = Vector((-1e9, -1e9, -1e9))
        while stack:
            cur = stack.pop()
            count += 1
            f_indices.append(cur.index)
            for v in cur.verts:
                co = v.co
                min_v.x = min(min_v.x, co.x)
                min_v.y = min(min_v.y, co.y)
                min_v.z = min(min_v.z, co.z)
                max_v.x = max(max_v.x, co.x)
                max_v.y = max(max_v.y, co.y)
                max_v.z = max(max_v.z, co.z)
                for lf in v.link_faces:
                    if not visited[lf.index]:
                        visited[lf.index] = True
                        stack.append(lf)
        island_face_counts.append(count)
        island_diags.append((max_v - min_v).length)
        island_faces_list.append(f_indices)

    largest_tris = max(island_face_counts) if island_face_counts else 0
    largest_frac = largest_tris / max(1, total_faces)

    # Distinguish true mid-air floating trash crumbs from attached sub-parts (eyeballs, buttons, a mirror on its stem):
    # attachment spreads outwards from the major islands, so a small part may hang on another small part, while crumbs that
    # only have each other stay trash.
    trash_count = 0
    gap_thresh = max(0.015, diag_m * 0.015)
    if len(island_face_counts) > 1:
        largest_idx = max(range(len(island_face_counts)), key=lambda k: (island_face_counts[k], island_diags[k]))
        fresh = [k for k, idg in enumerate(island_diags) if k == largest_idx or idg >= diag_m * 0.065]
        loose = sorted(set(range(len(island_diags))) - set(fresh))
        all_verts = [v.co.copy() for v in bm.verts] if loose else []
        samples = {k: [bm.faces[fi].calc_center_median() for fi in island_faces_list[k][:: max(1, len(island_faces_list[k]) // 48)]] for k in loose}
        while fresh and loose:
            bvh = BVHTree.FromPolygons(all_verts, [tuple(v.index for v in bm.faces[fi].verts) for k in fresh for fi in island_faces_list[k]])
            fresh = [k for k in loose if any(bvh.find_nearest(pt, gap_thresh)[0] is not None for pt in samples[k])]
            loose = sorted(set(loose) - set(fresh))
        trash_count = len(loose)

    # Edge manifold & sharp-edge bevel audit
    total_edges = max(1, len(bm.edges))
    non_manifold_edges = 0
    open_boundary_edges = 0
    inconsistent_winding_edges = 0
    interior_edges = 0
    unbeveled_sharp_edges = 0
    sharp_rad = math.radians(55.0)
    min_bevel_strip_area_ratio = 0.22  # bevel support strips have narrow adjacent faces

    for e in bm.edges:
        lf = e.link_faces
        n_lf = len(lf)
        if n_lf > 2 or n_lf == 0:
            non_manifold_edges += 1
        elif n_lf == 1:
            open_boundary_edges += 1
        elif n_lf == 2:
            interior_edges += 1
            if not e.is_contiguous:
                inconsistent_winding_edges += 1
            f0, f1 = lf[0], lf[1]
            if f0.normal.length_squared > 1e-10 and f1.normal.length_squared > 1e-10:
                angle = f0.normal.angle(f1.normal, 0.0)
                if angle > sharp_rad:
                    e_len = e.calc_length()
                    if e_len > diag_m * 0.015:
                        # Check whether either neighboring face is a narrow bevel chamfer strip
                        h0 = (2.0 * f0.calc_area()) / max(e_len, 1e-6)
                        h1 = (2.0 * f1.calc_area()) / max(e_len, 1e-6)
                        if min(h0, h1) > max(diag_m * 0.012, e_len * min_bevel_strip_area_ratio):
                            unbeveled_sharp_edges += 1

    # Degenerate triangles & outward winding check
    centroid = Vector((0.0, 0.0, 0.0))
    for v in bm.verts:
        centroid += v.co
    centroid /= max(1, len(bm.verts))

    degen_tris = 0
    outward_weighted = 0.0
    area_total = 0.0
    for f in bm.faces:
        area = f.calc_area()
        if area < 1e-10:
            degen_tris += 1
            continue
        radial = f.calc_center_median() - centroid
        if radial.length_squared > 1e-9 and f.normal.length_squared > 1e-9:
            dot_val = f.normal.normalized().dot(radial.normalized())
            outward_weighted += (1.0 if dot_val >= -0.05 else 0.0) * area
            area_total += area

    outward_score = outward_weighted / max(area_total, 1e-9)

    torn_edges, torn_rim_edges = count_torn_seam_edges(bm)
    return {
        "welded_island_count": len(island_face_counts),
        "largest_island_tri_fraction": round(largest_frac, 4),
        "floating_trash_island_count": trash_count,
        "non_manifold_edge_ratio": round(non_manifold_edges / total_edges, 5),
        "inconsistent_winding_edge_ratio": round(inconsistent_winding_edges / max(1, interior_edges), 5),
        "open_boundary_edge_count": open_boundary_edges,
        "torn_seam_edge_count": torn_edges,
        "torn_rim_edge_count": torn_rim_edges,
        "degenerate_triangle_count": degen_tris,
        "radial_outward_normal_score": round(outward_score, 4),
        "unbeveled_sharp_edge_ratio": round(unbeveled_sharp_edges / max(1, interior_edges), 4),
        "bm_welded": bm,
    }


def compute_z_slice_loops(
    bm_welded: bmesh.types.BMesh,
    z_min: float,
    z_max: float,
    min_loop_perim_m: float,
) -> list[SliceLoopMetric]:
    """Slice horizontal Z planes to count closed polygon loops (catches webbed thighs/arms)."""
    height = max(z_max - z_min, 1e-4)
    slices_spec = [
        ("ankles_10pct", 0.10),
        ("knees_28pct", 0.28),
        ("upper_thighs_44pct", 0.44),
        ("waist_58pct", 0.58),
        ("chest_arms_73pct", 0.73),
        ("head_90pct", 0.90),
    ]
    results: list[SliceLoopMetric] = []

    for label, frac in slices_spec:
        z_val = z_min + frac * height
        bm_slice = bm_welded.copy()
        res = bmesh.ops.bisect_plane(
            bm_slice,
            geom=bm_slice.verts[:] + bm_slice.edges[:] + bm_slice.faces[:],
            dist=1e-5,
            plane_co=(0.0, 0.0, z_val),
            plane_no=(0.0, 0.0, 1.0),
            clear_outer=True,
            clear_inner=True,
        )
        cut_edges = [el for el in res.get("geom_cut", []) if isinstance(el, bmesh.types.BMEdge)]
        # Connected components among cut_edges
        vert_to_edges: dict[int, list[bmesh.types.BMEdge]] = {}
        for e in cut_edges:
            for v in e.verts:
                vert_to_edges.setdefault(v.index, []).append(e)

        visited_edges: set[int] = set()
        valid_loops = 0
        total_perim = 0.0
        for e in cut_edges:
            if e.index in visited_edges:
                continue
            stack = [e]
            visited_edges.add(e.index)
            perim = 0.0
            while stack:
                ce = stack.pop()
                perim += ce.calc_length()
                for v in ce.verts:
                    for ne in vert_to_edges.get(v.index, []):
                        if ne.index not in visited_edges:
                            visited_edges.add(ne.index)
                            stack.append(ne)
            if perim >= min_loop_perim_m:
                valid_loops += 1
                total_perim += perim

        results.append(
            SliceLoopMetric(
                label=label,
                height_fraction=frac,
                z_m=round(z_val, 4),
                loop_count=valid_loops,
                total_perimeter_m=round(total_perim, 4),
            )
        )
        bm_slice.free()

    return results


# ---------------------------------------------------------------------------
# PBR Texture De-Muddying & Baked-AO Correlation Audit
# ---------------------------------------------------------------------------
_SKIP_TRACE_SOCKETS = frozenset({"Factor", "Fac", "Strength"})


def _trace_upstream_image_and_channel(
    socket: bpy.types.NodeSocket,
    visited: set[int] | None = None,
) -> tuple[bpy.types.Image | None, int | None]:
    """Trace upstream from a BSDF input socket to find a feeding Image Texture and channel (0,1,2)."""
    if visited is None:
        visited = set()
    if not socket or not socket.is_linked:
        return None, None

    link = socket.links[0]
    from_node = link.from_node
    from_sock = link.from_socket
    node_ptr = from_node.as_pointer()
    if node_ptr in visited:
        return None, None
    visited.add(node_ptr)

    # Do NOT classify a Bump height map as a tangent-space normal map
    if from_node.type == "BUMP" or getattr(from_node, "bl_idname", "") == "ShaderNodeBump":
        return None, None

    if from_node.type == "TEX_IMAGE" and getattr(from_node, "image", None):
        return from_node.image, None

    if from_node.type in ("SEPXYZ", "SEPRGB", "SEPARATE_COLOR"):
        ch_map = {"R": 0, "Red": 0, "X": 0, "G": 1, "Green": 1, "Y": 1, "B": 2, "Blue": 2, "Z": 2}
        ch = ch_map.get(from_sock.name)
        for inp in from_node.inputs:
            if inp.is_linked and inp.name not in _SKIP_TRACE_SOCKETS:
                img, _ = _trace_upstream_image_and_channel(inp, visited)
                if img is not None:
                    return img, ch

    for inp in from_node.inputs:
        if inp.is_linked and inp.name not in _SKIP_TRACE_SOCKETS:
            img, ch = _trace_upstream_image_and_channel(inp, visited)
            if img is not None:
                return img, ch

    return None, None


def _image_to_numpy_rgba(img: bpy.types.Image, max_dim: int = 512) -> np.ndarray | None:
    if getattr(img, "source", "") == "TILED":
        return None
    w, h = img.size[0], img.size[1]
    if w <= 0 or h <= 0:
        return None
    expected = w * h * 4
    if len(img.pixels) != expected:
        return None
    arr = np.empty(expected, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((h, w, 4))
    stride_y = max(1, h // max_dim)
    stride_x = max(1, w // max_dim)
    return arr[::stride_y, ::stride_x, :]


def _is_srgb_byte_image(img: bpy.types.Image) -> bool:
    return (not img.is_float) and ("srgb" in img.colorspace_settings.name.lower())


def inspect_pbr_materials_and_baked_ao(
    mesh_objs: list[bpy.types.Object],
    bm_welded: bmesh.types.BMesh,
    diag_m: float,
) -> tuple[list[PbrSlotMetric], float]:
    """Inspect Principled BSDF textures and measure concavity-to-dark-albedo mud correlation."""
    seen_mats: dict[int, bpy.types.Material] = {}
    mat_textures: dict[int, tuple[bpy.types.Image, bpy.types.Image | None, int]] = {}

    for obj in mesh_objs:
        for slot in obj.material_slots:
            if slot.material and slot.material.as_pointer() not in seen_mats:
                seen_mats[slot.material.as_pointer()] = slot.material

    slot_metrics: list[PbrSlotMetric] = []
    for mat_ptr, mat in seen_mats.items():
        m = PbrSlotMetric(material_name=mat.name)
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt else None
        if bsdf:
            base_img, _ = _trace_upstream_image_and_channel(bsdf.inputs.get("Base Color"))
            rough_img, rough_ch = _trace_upstream_image_and_channel(bsdf.inputs.get("Roughness"))
            metal_img, metal_ch = _trace_upstream_image_and_channel(bsdf.inputs.get("Metallic"))
            norm_img, _ = _trace_upstream_image_and_channel(bsdf.inputs.get("Normal"))

            resolved_metal_ch = metal_ch if metal_ch is not None else (2 if metal_img == rough_img else 0)

            if base_img is not None:
                m.has_base_color_tex = True
                mat_textures[mat_ptr] = (base_img, metal_img, resolved_metal_ch)
                rgba = _image_to_numpy_rgba(base_img)
                if rgba is not None:
                    m.base_color_pixels_read = True
                    mask = rgba[:, :, 3] > 0.05
                    rgb = rgba[mask, :3] if np.any(mask) else rgba[:, :, :3].reshape(-1, 3)
                    # Blender `img.pixels` for 8-bit sRGB textures returns raw sRGB [0..1]; linearize before luminance
                    if _is_srgb_byte_image(base_img):
                        rgb = optics_draw.srgb_to_linear(rgb)
                    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
                    m.base_color_mean_lum = round(float(np.mean(lum)), 4)
                    m.dark_albedo_ratio = round(float(np.mean(lum < 0.025)), 4)
                    m.bright_hotspot_ratio = round(float(np.mean(lum > 0.92)), 4)
            else:
                bc = bsdf.inputs["Base Color"].default_value
                m.base_color_mean_lum = round(0.2126 * bc[0] + 0.7152 * bc[1] + 0.0722 * bc[2], 4)

            if rough_img is not None:
                m.has_roughness_tex = True
                rgba = _image_to_numpy_rgba(rough_img)
                if rgba is not None:
                    m.roughness_pixels_read = True
                    ch_idx = rough_ch if rough_ch is not None else 1 if rough_img == metal_img else 0
                    r_vals = rgba[:, :, ch_idx]
                    m.roughness_mean = round(float(np.mean(r_vals)), 4)
                    m.roughness_std = round(float(np.std(r_vals)), 4)
            else:
                m.roughness_mean = round(float(bsdf.inputs["Roughness"].default_value), 4)
                m.roughness_std = 0.0

            m.has_metallic_tex = metal_img is not None

            if norm_img is not None:
                m.has_normal_tex = True
                m.normal_colorspace = norm_img.colorspace_settings.name
                rgba = _image_to_numpy_rgba(norm_img)
                if rgba is not None:
                    m.normal_pixels_read = True
                    nx = rgba[:, :, 0] * 2.0 - 1.0
                    ny = rgba[:, :, 1] * 2.0 - 1.0
                    m.normal_xy_std = round(float(0.5 * (np.std(nx) + np.std(ny))), 4)
                    m.normal_green_mean_bias = round(float(np.mean(ny)), 4)

        slot_metrics.append(m)

    # Baked-AO shadow mud correlation on UV-mapped vertices (stratified per part, material, and metallic tier)
    mud_corr = 0.0
    if mat_textures and len(bm_welded.faces) > 0:
        mud_corr = _estimate_baked_ao_albedo_correlation(
            mesh_objs, mat_textures, bm_welded, diag_m
        )

    return slot_metrics, round(mud_corr, 4)


def _estimate_baked_ao_albedo_correlation(
    mesh_objs: list[bpy.types.Object],
    mat_textures: dict[int, tuple[bpy.types.Image, bpy.types.Image | None, int]],
    bm_welded: bmesh.types.BMesh,
    diag_m: float,
) -> float:
    """
    Cast short hemisphere AO rays from sampled UV-mapped surface points; positive correlation
    between geometric occlusion and dark BaseColor proves baked shadow 'mud' in albedo.
    """
    img_cache: dict[int, np.ndarray | None] = {}

    def _get_full_rgba(img: bpy.types.Image | None) -> np.ndarray | None:
        if img is None:
            return None
        ptr = img.as_pointer()
        if ptr in img_cache:
            return img_cache[ptr]
        if getattr(img, "source", "") == "TILED":
            img_cache[ptr] = None
            return None
        iw, ih = img.size[0], img.size[1]
        if iw <= 0 or ih <= 0:
            img_cache[ptr] = None
            return None
        expected = iw * ih * 4
        if len(img.pixels) != expected:
            img_cache[ptr] = None
            return None
        raw = np.empty(expected, dtype=np.float32)
        img.pixels.foreach_get(raw)
        arr = raw.reshape((ih, iw, 4))
        img_cache[ptr] = arr
        return arr

    # Per-material lookup: mat_ptr -> (base_arr, base_is_srgb_byte, met_arr, metal_ch, mat_id)
    mat_arrs: dict[int, tuple[np.ndarray, bool, np.ndarray | None, int, int]] = {}
    for mat_id, (mat_ptr, (base_img, metal_img, metal_ch)) in enumerate(mat_textures.items()):
        base_arr = _get_full_rgba(base_img)
        if base_arr is None:
            continue
        met_arr = _get_full_rgba(metal_img)
        mat_arrs[mat_ptr] = (base_arr, _is_srgb_byte_image(base_img), met_arr, metal_ch, mat_id)

    if not mat_arrs:
        return 0.0

    bvh = BVHTree.FromBMesh(bm_welded, epsilon=1e-5)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    # Golden-spiral hemisphere directions in local tangent frame
    hemi_dirs_local: list[Vector] = []
    n_rays = 10
    for i in range(n_rays):
        z = (i + 0.5) / n_rays
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = i * 2.39996323
        hemi_dirs_local.append(Vector((r * math.cos(phi), r * math.sin(phi), z)))

    occlusions: list[float] = []
    darknesses: list[float] = []
    stratum_keys: list[tuple[int, int, int]] = []
    ray_dist = max(diag_m * 0.18, 0.05)
    eps_offset = max(diag_m * 0.0025, 0.0008)
    global_comp_offset = 0
    total_mesh_tris = 0
    for o in mesh_objs:
        if not any(s.material is not None and s.material.as_pointer() in mat_arrs for s in o.material_slots):
            continue
        eo = o.evaluated_get(depsgraph)
        me_cnt = eo.to_mesh()
        if me_cnt:
            if me_cnt.uv_layers.active:
                me_cnt.calc_loop_triangles()
                total_mesh_tris += len(me_cnt.loop_triangles)
            eo.to_mesh_clear()
    total_mesh_tris = max(1, total_mesh_tris)
    target_total_samples = 600

    for obj in mesh_objs:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        if not me or not me.uv_layers.active:
            if me:
                eval_obj.to_mesh_clear()
            continue

        slots = eval_obj.material_slots if len(eval_obj.material_slots) else obj.material_slots
        slot_lookup = [
            mat_arrs.get(slot.material.as_pointer()) if slot.material is not None else None
            for slot in slots
        ]
        if not any(slot_lookup):
            eval_obj.to_mesh_clear()
            continue

        # Identify 3D connected vertex components so separate parts in a 1-drawcall atlas
        # (e.g., bright steel blade vs bronze crossguard vs dark leather grip) are demeaned per part,
        # while a continuous baked-lit character/prop mesh stays in a single 3D component.
        n_verts = len(me.vertices)
        v_comp = [-1] * n_verts
        adj: list[list[int]] = [[] for _ in range(n_verts)]
        for e in me.edges:
            va, vb = e.vertices[0], e.vertices[1]
            adj[va].append(vb)
            adj[vb].append(va)
        local_cid = 0
        for vi in range(n_verts):
            if v_comp[vi] != -1:
                continue
            cid = global_comp_offset + local_cid
            local_cid += 1
            v_comp[vi] = cid
            stack = [vi]
            while stack:
                cur = stack.pop()
                for nb in adj[cur]:
                    if v_comp[nb] == -1:
                        v_comp[nb] = cid
                        stack.append(nb)
        global_comp_offset += local_cid

        me.calc_loop_triangles()
        uv_data = me.uv_layers.active.data
        mw = eval_obj.matrix_world
        mw_norm = mw.to_3x3().inverted_safe().transposed()
        tris = me.loop_triangles
        obj_budget = min(
            target_total_samples,
            max(32, int(round(target_total_samples * (len(tris) / max(1, total_mesh_tris))))),
        )
        step = max(1, len(tris) // obj_budget)

        for t_idx in range(0, len(tris), step):
            tri = tris[t_idx]
            mat_idx = tri.material_index
            if mat_idx < 0 or mat_idx >= len(slot_lookup):
                continue
            mat_entry = slot_lookup[mat_idx]
            if mat_entry is None:
                continue
            base_arr, base_is_srgb, met_arr, metal_ch, mat_id = mat_entry
            h, w = base_arr.shape[0], base_arr.shape[1]

            v0 = mw @ me.vertices[tri.vertices[0]].co
            v1 = mw @ me.vertices[tri.vertices[1]].co
            v2 = mw @ me.vertices[tri.vertices[2]].co
            center = (v0 + v1 + v2) / 3.0
            n_world = (mw_norm @ tri.normal).normalized()
            if n_world.length_squared < 0.5:
                continue

            uv0 = uv_data[tri.loops[0]].uv
            uv1 = uv_data[tri.loops[1]].uv
            uv2 = uv_data[tri.loops[2]].uv
            uv_c = (uv0 + uv1 + uv2) / 3.0
            if not (math.isfinite(uv_c.x) and math.isfinite(uv_c.y)):
                continue
            px = min(w - 1, max(0, int((uv_c.x % 1.0) * (w - 1))))
            py = min(h - 1, max(0, int((uv_c.y % 1.0) * (h - 1))))
            rgb = base_arr[py, px, :3]
            if base_is_srgb:
                rgb = optics_draw.srgb_to_linear(rgb)
            lum = float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])

            # Build orthonormal tangent frame around n_world
            up_ref = Vector((0.0, 0.0, 1.0)) if abs(n_world.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            t_axis = up_ref.cross(n_world).normalized()
            b_axis = n_world.cross(t_axis).normalized()
            origin = center + n_world * eps_offset

            hits = 0
            for ld in hemi_dirs_local:
                w_dir = (t_axis * ld.x + b_axis * ld.y + n_world * ld.z).normalized()
                hit_loc, _, _, _ = bvh.ray_cast(origin, w_dir, ray_dist)
                if hit_loc is not None:
                    hits += 1

            occlusions.append(hits / n_rays)
            darknesses.append(1.0 - min(1.0, lum))
            comp_id = v_comp[tri.vertices[0]] if n_verts > 0 else 0
            if met_arr is not None:
                mh_sz, mw_sz = met_arr.shape[0], met_arr.shape[1]
                mpx = min(mw_sz - 1, max(0, int((uv_c.x % 1.0) * (mw_sz - 1))))
                mpy = min(mh_sz - 1, max(0, int((uv_c.y % 1.0) * (mh_sz - 1))))
                mval = float(met_arr[mpy, mpx, min(3, max(0, metal_ch))])
                mtier = 2 if mval >= 0.72 else (1 if mval >= 0.32 else 0)
            else:
                mtier = 0
            stratum_keys.append((comp_id, mat_id, mtier))

        eval_obj.to_mesh_clear()

    if len(occlusions) < 24:
        return 0.0
    occ_arr = np.array(occlusions, dtype=np.float32)
    drk_arr = np.array(darknesses, dtype=np.float32)

    # Pooled within-stratum (3D connected part x material x PBR metallic tier) correlation:
    # Eliminates multi-part / smart-material Simpson's paradox (silver blade vs bronze hilt vs dielectric cavity dirt)
    # while preserving 100% of continuous baked-shadow lighting gradients across single-mesh AI characters/props.
    groups: dict[tuple[int, int, int], list[int]] = {}
    for idx, sk in enumerate(stratum_keys):
        groups.setdefault(sk, []).append(idx)

    dm_occ_parts: list[np.ndarray] = []
    dm_drk_parts: list[np.ndarray] = []
    for idxs in groups.values():
        if len(idxs) < 12:
            continue
        o_sub = occ_arr[idxs]
        d_sub = drk_arr[idxs]
        if float(np.std(o_sub)) < 0.04 or float(np.std(d_sub)) < 0.015:
            continue
        dm_occ_parts.append(o_sub - float(np.mean(o_sub)))
        dm_drk_parts.append(d_sub - float(np.mean(d_sub)))

    if dm_occ_parts:
        all_dm_o = np.concatenate(dm_occ_parts)
        all_dm_d = np.concatenate(dm_drk_parts)
        denom = float(np.sqrt(np.sum(all_dm_o * all_dm_o) * np.sum(all_dm_d * all_dm_d)))
        if denom > 1e-8:
            c = float(np.sum(all_dm_o * all_dm_d) / denom)
            return 0.0 if math.isnan(c) else c
        return 0.0

    if float(np.std(occ_arr)) < 0.04 or float(np.std(drk_arr)) < 0.02:
        return 0.0
    c_all = float(np.corrcoef(occ_arr, drk_arr)[0, 1])
    return 0.0 if math.isnan(c_all) else c_all


# ---------------------------------------------------------------------------
# 4-Row x 4-Angle Diagnostic AOV Contact Sheet Renderer (Clay / Normal / PBR / Reflection Stripes)
# ---------------------------------------------------------------------------
def _create_clay_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("_QA_RawClay")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.36, 0.37, 0.39, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_world_normal_override_material(src_mat: bpy.types.Material | None) -> bpy.types.Material:
    """Emit encoded World Shading Normal (0.5 * N + 0.5) including src_mat's wired Normal Map!"""
    mat = bpy.data.materials.new("_QA_ShadingNormal")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    vec_mul_add = nt.nodes.new("ShaderNodeVectorMath")
    vec_mul_add.operation = "MULTIPLY_ADD"
    vec_mul_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    vec_mul_add.inputs[2].default_value = (0.5, 0.5, 0.5)

    # Check if src_mat has a normal map image wired
    norm_img = None
    if src_mat and src_mat.node_tree:
        bsdf = next((n for n in src_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            norm_img, _ = _trace_upstream_image_and_channel(bsdf.inputs.get("Normal"))

    if norm_img is not None and (getattr(norm_img, "source", "") == "TILED" or (norm_img.size[0] > 0 and norm_img.size[1] > 0)):
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = norm_img
        nmap_node = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex_node.outputs["Color"], nmap_node.inputs["Color"])
        nt.links.new(nmap_node.outputs["Normal"], vec_mul_add.inputs[0])
    else:
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geom.outputs["Normal"], vec_mul_add.inputs[0])

    nt.links.new(vec_mul_add.outputs["Vector"], emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def _build_reflection_stripe_material(src_mat: bpy.types.Material | None) -> bpy.types.Material:
    """Mirror of a striped room, 12 degrees of tilt to a stripe pair, with back faces in magenta."""
    mat = bpy.data.materials.new("_QA_Stripes")
    nt = mat.node_tree
    nt.nodes.clear()

    def node(kind: str, operation: str = "", **values: Any) -> bpy.types.Node:
        n = nt.nodes.new(kind)
        if operation:
            n.operation = operation
        for name, v in values.items():
            n.inputs[int(name[1:])].default_value = v
        return n

    def link(a: bpy.types.NodeSocket, b: bpy.types.NodeSocket) -> None:
        nt.links.new(a, b)

    geom = node("ShaderNodeNewGeometry")
    normal = geom.outputs["Normal"]
    nodes = src_mat.node_tree.nodes if src_mat and src_mat.node_tree else []
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    norm_img = _trace_upstream_image_and_channel(bsdf.inputs.get("Normal"))[0] if bsdf else None
    if norm_img is not None:
        tex, nmap = node("ShaderNodeTexImage"), node("ShaderNodeNormalMap")
        tex.image = norm_img
        link(tex.outputs["Color"], nmap.inputs["Color"])
        normal = nmap.outputs["Normal"]
    away = node("ShaderNodeVectorMath", "MULTIPLY", _1=(-1.0, -1.0, -1.0))
    mirror = node("ShaderNodeVectorMath", "REFLECT")
    split = node("ShaderNodeSeparateXYZ")
    tilt = node("ShaderNodeMath", "ARCSINE")
    wave = node("ShaderNodeMath", "MULTIPLY", _1=360.0 / 12.0)
    sine = node("ShaderNodeMath", "SINE")
    stripe = node("ShaderNodeMapRange", _1=-0.25, _2=0.25, _3=0.06, _4=0.75)
    mix = node("ShaderNodeMix")
    mix.data_type = "RGBA"
    glow, out = node("ShaderNodeEmission"), node("ShaderNodeOutputMaterial")
    link(geom.outputs["Incoming"], away.inputs[0])
    link(away.outputs[0], mirror.inputs[0])
    link(normal, mirror.inputs[1])
    link(mirror.outputs[0], split.inputs[0])
    link(split.outputs["Z"], tilt.inputs[0])
    link(tilt.outputs[0], wave.inputs[0])
    link(wave.outputs[0], sine.inputs[0])
    link(sine.outputs[0], stripe.inputs[0])
    link(geom.outputs["Backfacing"], mix.inputs[0])
    link(stripe.outputs[0], mix.inputs[6])
    mix.inputs[7].default_value = (1.0, 0.0, 0.6, 1.0)
    link(mix.outputs[2], glow.inputs["Color"])
    link(glow.outputs[0], out.inputs["Surface"])
    return mat


_RENDERABLE_OBJ_TYPES = frozenset(
    {"MESH", "LIGHT", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "GPENCIL", "GREASEPENCIL", "LIGHT_PROBE"}
)


def _save_render_state(scene: bpy.types.Scene) -> dict[str, Any]:
    r = scene.render
    im_set = r.image_settings
    vs = scene.view_settings
    return {
        "engine": r.engine,
        "rx": r.resolution_x,
        "ry": r.resolution_y,
        "pct": r.resolution_percentage,
        "transp": r.film_transparent,
        "use_border": r.use_border,
        "use_crop": r.use_crop_to_border,
        "use_comp": r.use_compositing,
        "use_seq": r.use_sequencer,
        "fp": r.filepath,
        "fmt": im_set.file_format,
        "cm": im_set.color_mode,
        "cd": im_set.color_depth,
        "vt": vs.view_transform,
        "look": vs.look,
        "exp": vs.exposure,
        "gamma": vs.gamma,
        "curve": vs.use_curve_mapping,
        "camera": scene.camera,
        "world": scene.world,
        "cycles": (
            (scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising)
            if hasattr(scene, "cycles")
            else None
        ),
    }


def _restore_render_state(scene: bpy.types.Scene, prev: dict[str, Any]) -> None:
    r = scene.render
    im_set = r.image_settings
    vs = scene.view_settings
    scene.camera = prev["camera"]
    scene.world = prev["world"]
    r.engine = prev["engine"]
    r.resolution_x = prev["rx"]
    r.resolution_y = prev["ry"]
    r.resolution_percentage = prev["pct"]
    r.film_transparent = prev["transp"]
    r.use_border = prev["use_border"]
    r.use_crop_to_border = prev["use_crop"]
    r.use_compositing = prev["use_comp"]
    r.use_sequencer = prev["use_seq"]
    r.filepath = prev["fp"]
    im_set.file_format = prev["fmt"]
    im_set.color_mode = prev["cm"]
    im_set.color_depth = prev["cd"]
    vs.view_transform = prev["vt"]
    vs.look = prev["look"]
    vs.exposure = prev["exp"]
    vs.gamma = prev["gamma"]
    vs.use_curve_mapping = prev["curve"]
    if prev["cycles"] is not None and hasattr(scene, "cycles"):
        scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = prev["cycles"]


def _snapshot_materials(mesh_objs: list[bpy.types.Object]) -> dict[str, Any]:
    data_orig: dict[Any, list[Any]] = {}
    obj_slots: dict[Any, list[tuple[str, Any]]] = {}
    appended_meshes: list[Any] = []
    for obj in mesh_objs:
        if obj.data not in data_orig:
            data_orig[obj.data] = list(obj.data.materials)
        obj_slots[obj] = [(s.link, s.material) for s in obj.material_slots]
    for mesh_data, orig_m in data_orig.items():
        if len(orig_m) == 0:
            mesh_data.materials.append(None)
            appended_meshes.append(mesh_data)
    return {"data_orig": data_orig, "obj_slots": obj_slots, "appended_meshes": appended_meshes}


def _apply_orig_materials(snapshot: dict[str, Any]) -> None:
    for mesh_data, orig_m in snapshot["data_orig"].items():
        for i, m in enumerate(orig_m):
            if i < len(mesh_data.materials):
                mesh_data.materials[i] = m
    for mesh_data in snapshot["appended_meshes"]:
        if len(mesh_data.materials) > 0:
            mesh_data.materials[0] = None
    for obj, slots in snapshot["obj_slots"].items():
        for i, (lnk, m) in enumerate(slots):
            if i < len(obj.material_slots):
                obj.material_slots[i].link = lnk
                if lnk == "OBJECT":
                    obj.material_slots[i].material = m


def _restore_materials(snapshot: dict[str, Any]) -> None:
    _apply_orig_materials(snapshot)
    for mesh_data in snapshot["appended_meshes"]:
        mesh_data.materials.clear()


def _configure_render_engine(scene: bpy.types.Scene, tile_w: int, tile_h: int, samples: int) -> None:
    addon_utils.enable("cycles", default_set=False)
    scene.render.engine = "CYCLES"
    try:
        cprefs = bpy.context.preferences.addons["cycles"].preferences
        cprefs.get_devices()
        optix_ok = False
        cprefs.compute_device_type = "OPTIX"
        cprefs.get_devices()
        for dev in cprefs.devices:
            dev.use = dev.type == "OPTIX"
            if dev.use:
                optix_ok = True
        if not optix_ok:
            cprefs.compute_device_type = "CUDA"
            cprefs.get_devices()
            for dev in cprefs.devices:
                dev.use = dev.type in ("CUDA", "OPTIX")
                if dev.use:
                    optix_ok = True
        scene.cycles.device = "GPU" if optix_ok else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.resolution_x = tile_w
    scene.render.resolution_y = tile_h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.view_settings.use_curve_mapping = False


def render_aov_contact_sheet(
    mesh_objs: list[bpy.types.Object],
    bmin: Vector,
    bmax: Vector,
    out_dir: Path,
    report: MeshQAReport,
    front_axis: str = "-Y",
    tile_w: int = 480,
    tile_h: int = 560,
    samples: int = 20,
) -> Path:
    scene = bpy.context.scene
    prev_state = _save_render_state(scene)
    prev_hidden = [(o, o.hide_render) for o in scene.objects]
    keep_objs = set(mesh_objs)

    world = None
    cam_obj = None
    rig_empty = None
    lights: list[bpy.types.Object] = []
    clay_mat = None
    created_mats: list[bpy.types.Material] = []
    mat_snapshot: dict[str, Any] | None = None
    tmp_dir = out_dir / "_tiles_tmp"

    rows_spec = [
        ("clay", "ROW 1: RAW CLAY (PURE GEOMETRY - NO ALBEDO OR NORMAL CAMOUFLAGE)"),
        ("normal", "ROW 2: SHADING NORMALS (WORLD + TANGENT NORMAL MAPS)"),
        ("pbr", "ROW 3: LIT PBR BEAUTY (3-POINT STUDIO SOFTBOX)"),
        ("stripes", "ROW 4: REFLECTION STRIPES (BROKEN BANDS = RIPPLE) + BACK FACES IN MAGENTA"),
    ]
    tile_grid: list[list[np.ndarray]] = []

    try:
        _configure_render_engine(scene, tile_w, tile_h, samples)

        for o in scene.objects:
            if o in keep_objs:
                o.hide_render = False
            elif o.type in _RENDERABLE_OBJ_TYPES:
                o.hide_render = True

        # World neutral soft ambient
        world = bpy.data.worlds.new("_QA_StudioWorld")
        scene.world = world
        w_nt = world.node_tree
        bg_node = w_nt.nodes.get("Background")
        if bg_node:
            bg_node.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
            bg_node.inputs["Strength"].default_value = 0.75

        center = 0.5 * (bmin + bmax)
        ext = bmax - bmin
        radius = max(0.5 * ext.length, 0.15)

        # Camera setup (36 deg horizontal/vertical framing with clean margin)
        cam_data = bpy.data.cameras.new("_QA_Cam")
        cam_data.lens = 55.0
        cam_data.clip_start = max(0.005, radius * 0.01)
        cam_data.clip_end = max(100.0, radius * 25.0)
        cam_obj = bpy.data.objects.new("_QA_Cam", cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj

        fov = cam_data.angle
        cam_dist = (radius * 1.18) / max(math.sin(fov * 0.5), 0.15)

        # 3-point studio area lights parented to a rig empty that orbits with the camera
        rig_empty = bpy.data.objects.new("_QA_LightRig", None)
        rig_empty.location = center
        scene.collection.objects.link(rig_empty)

        def _add_area_light(name: str, offset: Vector, energy_scale: float, size_scale: float, color: tuple[float, float, float]) -> bpy.types.Object:
            ld = bpy.data.lights.new(name, type="AREA")
            ld.energy = energy_scale * (cam_dist * cam_dist)
            ld.size = radius * size_scale
            ld.color = color
            lo = bpy.data.objects.new(name, ld)
            lo.parent = rig_empty
            lo.location = offset
            # Aim light toward origin of rig_empty (center of object)
            direction = (-offset).normalized()
            lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(lo)
            return lo

        lights = [
            _add_area_light("_QA_Key", Vector((cam_dist * 0.75, -cam_dist * 0.95, cam_dist * 0.65)), 5.2, 1.15, (1.0, 0.98, 0.95)),
            _add_area_light("_QA_Fill", Vector((-cam_dist * 0.95, -cam_dist * 0.80, cam_dist * 0.20)), 2.4, 1.5, (0.91, 0.95, 1.0)),
            _add_area_light("_QA_Rim", Vector((-cam_dist * 0.35, cam_dist * 0.95, cam_dist * 0.60)), 3.2, 1.0, (0.94, 0.97, 1.0)),
        ]

        base_yaw_map = {"-Y": 0.0, "+Y": 180.0, "+X": 90.0, "-X": -90.0}
        base_yaw_deg = base_yaw_map.get(front_axis.upper(), 0.0)
        angles_spec = [
            ("FRONT 0", 0.0, 6.0),
            ("OBLIQUE 35", 35.0, 10.0),
            ("LEFT 90", -90.0, 6.0),
            ("BACK 180", 180.0, 6.0),
        ]

        mat_snapshot = _snapshot_materials(mesh_objs)
        clay_mat = _create_clay_material()
        created_mats.append(clay_mat)
        row_mats: dict[str, dict[int, list[bpy.types.Material]]] = {"normal": {}, "stripes": {}}
        for obj in mesh_objs:
            for key, build in (("normal", _build_world_normal_override_material), ("stripes", _build_reflection_stripe_material)):
                row_mats[key][obj.as_pointer()] = [build(s.material) for s in obj.material_slots]
                created_mats.extend(row_mats[key][obj.as_pointer()])

        tmp_dir.mkdir(parents=True, exist_ok=True)

        # Render 16 tiles (top-down sRGB float32 arrays)
        for row_key, _ in rows_spec:
            # Assign material pass
            if row_key == "pbr":
                _apply_orig_materials(mat_snapshot)
            elif row_key == "clay":
                for obj in mesh_objs:
                    for slot in obj.material_slots:
                        slot.material = clay_mat
            else:
                for obj in mesh_objs:
                    for idx, slot in enumerate(obj.material_slots):
                        slot.material = row_mats[row_key][obj.as_pointer()][idx]

            # Disable scene lights & world bounce on pure emission passes
            is_emission_pass = row_key in row_mats
            for lo in lights:
                lo.hide_render = is_emission_pass
            if bg_node:
                bg_node.inputs["Strength"].default_value = 0.0 if is_emission_pass else 0.75

            row_tiles: list[np.ndarray] = []
            for col_idx, (angle_label, rel_yaw_deg, elev_deg) in enumerate(angles_spec):
                yaw_rad = math.radians(base_yaw_deg + rel_yaw_deg)
                elev_rad = math.radians(elev_deg)
                # Default yaw=0 places camera along -Y looking +Y toward center
                horiz = cam_dist * math.cos(elev_rad)
                cam_offset = Vector((
                    horiz * math.sin(yaw_rad),
                    -horiz * math.cos(yaw_rad),
                    cam_dist * math.sin(elev_rad),
                ))
                cam_obj.location = center + cam_offset
                look_dir = (center - cam_obj.location).normalized()
                cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()
                rig_empty.rotation_euler = (0.0, 0.0, yaw_rad)

                tile_path = tmp_dir / f"{row_key}_{col_idx}.png"
                scene.render.filepath = str(tile_path)
                bpy.ops.render.render(write_still=True)

                loaded = bpy.data.images.load(str(tile_path), check_existing=False)
                try:
                    raw = np.empty(tile_w * tile_h * 4, dtype=np.float32)
                    loaded.pixels.foreach_get(raw)
                    is_flt = bool(loaded.is_float)
                finally:
                    bpy.data.images.remove(loaded)

                # Blender byte PNGs (`is_float=False`) already return sRGB [0..1] in `pixels`; float buffers return linear
                rgba = raw.reshape((tile_h, tile_w, 4))[::-1, :, :].copy()
                rgb_srgb = _lin_to_srgb_arr(rgba[:, :, :3]) if is_flt else np.clip(rgba[:, :, :3], 0.0, 1.0)
                alpha = rgba[:, :, 3:4]
                # Subtle vertical studio backdrop gradient (sRGB 0.19 -> 0.12 so dark silhouettes stay legible)
                grad = np.linspace(0.20, 0.13, tile_h, dtype=np.float32)[:, None, None]
                bg_rgb = np.broadcast_to(grad, (tile_h, tile_w, 3))
                comp_rgb = rgb_srgb * alpha + bg_rgb * (1.0 - alpha)
                comp = np.concatenate([comp_rgb, np.ones((tile_h, tile_w, 1), dtype=np.float32)], axis=2)

                # Stamp angle label in top-left corner of tile
                _draw_text_top_down(comp, angle_label, 12, 10, (0.86, 0.90, 0.96, 1.0), scale=2)
                row_tiles.append(comp)
                try:
                    tile_path.unlink()
                except OSError:
                    pass

            tile_grid.append(row_tiles)
    finally:
        if mat_snapshot is not None:
            _restore_materials(mat_snapshot)
        for ob in [cam_obj, rig_empty, *lights]:
            if ob is None:
                continue
            data = ob.data
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except ReferenceError:
                pass
            if isinstance(data, bpy.types.Light):
                try:
                    bpy.data.lights.remove(data)
                except ReferenceError:
                    pass
            elif isinstance(data, bpy.types.Camera):
                try:
                    bpy.data.cameras.remove(data)
                except ReferenceError:
                    pass
        _restore_render_state(scene, prev_state)
        if world is not None:
            try:
                bpy.data.worlds.remove(world)
            except ReferenceError:
                pass
        for m in created_mats:
            try:
                bpy.data.materials.remove(m)
            except ReferenceError:
                pass
        for o, was_hidden in prev_hidden:
            try:
                o.hide_render = was_hidden
            except ReferenceError:
                pass
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Assemble full contact sheet canvas (top banner + 4 labeled rows of 4 tiles)
    banner_h = 64
    row_hdr_h = 28
    total_w = tile_w * 4
    total_h = banner_h + len(rows_spec) * (row_hdr_h + tile_h)
    sheet = np.zeros((total_h, total_w, 4), dtype=np.float32)
    sheet[:, :, :3] = 0.07
    sheet[:, :, 3] = 1.0

    status_color = (
        (0.22, 0.88, 0.42, 1.0)
        if report.status == "PASS"
        else (0.96, 0.76, 0.20, 1.0)
        if report.status == "WARN"
        else (0.96, 0.28, 0.28, 1.0)
    )
    headline = (
        f"GATE 1 MESH QA: {report.status} | MODE: {report.resolved_mode} | "
        f"TRIS: {report.triangle_count} | SIZE: {report.size_xyz_m[0]:.2f}X {report.size_xyz_m[1]:.2f}Y {report.size_xyz_m[2]:.2f}Z M"
    )
    subline = (
        f"ISLANDS: {report.welded_island_count} (TRASH {report.floating_trash_island_count}) | "
        f"SOLE Z: {report.sole_z_offset_mm:+.1f}MM | MUD CORR: {report.baked_ao_mud_correlation:+.2f} | "
        f"FLAGS: {len(report.flags)} WARN: {len(report.warnings)}"
    )
    _draw_text_top_down(sheet, headline, 16, 12, status_color, scale=2)
    _draw_text_top_down(sheet, subline, 16, 36, (0.82, 0.85, 0.90, 1.0), scale=2)

    y_cursor = banner_h
    for r_idx, (_, row_title) in enumerate(rows_spec):
        sheet[y_cursor : y_cursor + row_hdr_h, :, :3] = 0.11
        _draw_text_top_down(sheet, row_title, 16, y_cursor + 7, (0.92, 0.94, 0.98, 1.0), scale=2)
        y_cursor += row_hdr_h
        row_strip = np.concatenate(tile_grid[r_idx], axis=1)
        sheet[y_cursor : y_cursor + tile_h, :, :] = row_strip
        # Subtle 1px column dividers
        for c_idx in range(1, 4):
            sheet[y_cursor : y_cursor + tile_h, c_idx * tile_w : c_idx * tile_w + 1, :3] = 0.20
        y_cursor += tile_h

    # Save sRGB top-down canvas cleanly through a byte-backed (float_buffer=False) sRGB Blender Image
    out_png = out_dir / "qa_mesh_aov_strip.png"
    srgb_bot_up = np.clip(sheet[::-1, :, :], 0.0, 1.0).astype(np.float32)

    out_img = bpy.data.images.new("_QA_SheetOut", width=total_w, height=total_h, alpha=True, float_buffer=False)
    out_img.colorspace_settings.name = "sRGB"
    out_img.filepath_raw = str(out_png)
    out_img.file_format = "PNG"
    # Blender byte images store sRGB floats [0..1] directly in `pixels` without linear->sRGB double conversion
    out_img.pixels.foreach_set(srgb_bot_up.ravel())
    out_img.save()
    bpy.data.images.remove(out_img)
    return out_png


# ---------------------------------------------------------------------------
# Reference-Image Matching Data Optics (Silhouette IoU, Z-Calipers, Creases & CIE LAB)
# ---------------------------------------------------------------------------
def _lin_to_srgb_arr(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _srgb_to_cie_lab(srgb: np.ndarray) -> np.ndarray:
    """Convert (..., 3) sRGB [0..1] float32 array to perceptual CIE L*a*b* (D65)."""
    c = np.clip(srgb, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    # sRGB D65 -> XYZ
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xr = x / 0.95047
    yr = y / 1.00000
    zr = z / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    fx = np.where(xr > eps, np.cbrt(np.maximum(xr, 0.0)), (kap * xr + 16.0) / 116.0)
    fy = np.where(yr > eps, np.cbrt(np.maximum(yr, 0.0)), (kap * yr + 16.0) / 116.0)
    fz = np.where(zr > eps, np.cbrt(np.maximum(zr, 0.0)), (kap * zr + 16.0) / 116.0)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1).astype(np.float32)


def _resize_bilinear_2d(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy 2D bilinear resampler for (H, W) or (H, W, C) float32 arrays."""
    in_h, in_w = arr.shape[0], arr.shape[1]
    if in_h == out_h and in_w == out_w:
        return arr.copy()
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w) - 0.5
    ys = np.clip(ys, 0.0, max(0.0, float(in_h - 1)))
    xs = np.clip(xs, 0.0, max(0.0, float(in_w - 1)))
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0).astype(np.float32)
    wx = (xs - x0).astype(np.float32)
    if arr.ndim == 3:
        wy = wy[:, None, None]
        wx = wx[None, :, None]
    else:
        wy = wy[:, None]
        wx = wx[None, :]
    top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
    bot = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _morph_dilate4(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _morph_erode4(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[0, :] = False
    out[-1, :] = False
    out[:, 0] = False
    out[:, -1] = False
    out[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    return out


def _sobel_mag(lum: np.ndarray) -> np.ndarray:
    p = np.pad(lum.astype(np.float32), 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.125
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.125
    return np.hypot(gx, gy).astype(np.float32)


def _load_image_srgb_rgba_top_down(path: Path, max_dim: int = 768) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            raise ValueError(f"Failed to load valid image (got {w}x{h} pixels): {path}")
        expected = w * h * 4
        if len(img.pixels) != expected:
            raise ValueError(f"Unexpected image pixel buffer size ({len(img.pixels)} != {expected}): {path}")
        raw = np.empty(expected, dtype=np.float32)
        img.pixels.foreach_get(raw)
        is_flt = bool(img.is_float)
    finally:
        bpy.data.images.remove(img)
    rgba = raw.reshape((h, w, 4))[::-1, :, :].copy()
    if is_flt:
        rgba[:, :, :3] = _lin_to_srgb_arr(rgba[:, :, :3])
    else:
        rgba[:, :, :3] = np.clip(rgba[:, :, :3], 0.0, 1.0)
    if max(h, w) > max_dim:
        sc = max_dim / float(max(h, w))
        rgba = _resize_bilinear_2d(rgba, max(32, int(round(h * sc))), max(32, int(round(w * sc))))
    return rgba


def _has_transparent_background(srgb_rgba: np.ndarray) -> bool:
    alpha = srgb_rgba[:, :, 3]
    return float(np.min(alpha)) < 0.15 and float(np.max(alpha)) > 0.70 and float(np.mean(alpha < 0.25)) > 0.03


def _extract_reference_fg_mask(srgb_rgba: np.ndarray, strip_white_mannequin: bool = False) -> np.ndarray:
    """Extract foreground mask from either transparent RGBA PNGs or opaque cyclorama/studio portraits."""
    h, w, _ = srgb_rgba.shape
    alpha = srgb_rgba[:, :, 3]
    rgb = srgb_rgba[:, :, :3]
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    if _has_transparent_background(srgb_rgba):
        fg = alpha >= 0.35
        cleaned = _morph_dilate4(_morph_erode4(fg))
        out_fg = cleaned if np.any(cleaned) else fg
    else:
        grad = _sobel_mag(lum)

        bx = max(2, int(round(w * 0.035)))
        by = max(2, int(round(h * 0.025)))
        side_strip = np.concatenate([rgb[:, :bx, :], rgb[:, w - bx :, :]], axis=1)
        bg_row = np.median(side_strip, axis=1, keepdims=True)  # (H, 1, 3)
        # Smooth row backdrop vertically with a 9-row window
        pad_bg = np.pad(bg_row, ((4, 4), (0, 0), (0, 0)), mode="edge")
        bg_row_smooth = sum(pad_bg[i : i + h] for i in range(9)) / 9.0

        dist = np.linalg.norm(rgb - bg_row_smooth, axis=2)
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:by, :] = True
        border_mask[h - by :, :] = True
        border_mask[:, :bx] = True
        border_mask[:, w - bx :] = True
        b_p90 = float(np.percentile(dist[border_mask], 90)) if np.any(border_mask) else 0.03
        tol = max(0.055, min(0.20, b_p90 * 2.35))

        walkable = (dist <= tol) & (grad <= 0.090)
        ext = np.zeros((h, w), dtype=bool)
        ext[0, :] = walkable[0, :]
        ext[-1, :] = walkable[-1, :]
        ext[:, 0] = walkable[:, 0]
        ext[:, -1] = walkable[:, -1]

        max_iters = h + w
        for _ in range(max_iters):
            nxt = _morph_dilate4(ext) & walkable
            if np.array_equal(nxt, ext):
                break
            ext = nxt

        # Punch out enclosed completely flat cyclorama pockets (e.g., inside closed parrying rings or arm-hip loops)
        flat_interior_bg = (dist <= tol * 0.68) & _morph_erode4(grad <= 0.022)
        fg = ~(ext | flat_interior_bg)
        cleaned = _morph_dilate4(_morph_erode4(fg))
        out_fg = cleaned if int(np.sum(cleaned)) >= 32 else fg

    if strip_white_mannequin and int(np.sum(out_fg)) >= 64:
        cmax = np.max(rgb, axis=2)
        cmin = np.min(rgb, axis=2)
        sat = np.where(cmax > 1e-4, (cmax - cmin) / cmax, 0.0)
        mannequin_px = out_fg & (lum > 0.76) & (sat < 0.09)
        m_frac = float(np.sum(mannequin_px)) / float(np.sum(out_fg))
        if 0.03 <= m_frac <= 0.70:
            g_only = out_fg & (~mannequin_px)
            g_clean = _morph_dilate4(_morph_erode4(g_only))
            if int(np.sum(g_clean)) >= 64:
                out_fg = g_clean

    return out_fg


def _fg_bbox_and_aspect(mask: np.ndarray) -> tuple[int, int, int, int, float]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return 0, h - 1, 0, w - 1, 1.0
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    fh = max(1, y1 - y0 + 1)
    fw = max(1, x1 - x0 + 1)
    return y0, y1, x0, x1, float(fw) / float(fh)


def _place_isotropic_in_frame(
    rgb: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    fit_h: int,
    out_w: int,
    out_h: int,
    y_top: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop foreground bbox, scale isotropically so vertical height == fit_h, and center horizontally."""
    y0, y1, x0, x1 = bbox
    crop_rgb = rgb[y0 : y1 + 1, x0 : x1 + 1, :3]
    crop_m = mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    ch, cw = crop_m.shape
    scale = float(fit_h) / float(max(1, ch))
    max_w = out_w - 8
    target_w = max(2, int(round(cw * scale)))
    actual_h = fit_h
    if target_w > max_w:
        scale = float(max_w) / float(max(1, cw))
        target_w = max_w
        actual_h = max(2, int(round(ch * scale)))
    res_rgb = _resize_bilinear_2d(crop_rgb, actual_h, target_w)
    res_m = _resize_bilinear_2d(crop_m, actual_h, target_w) >= 0.5

    frame_rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)
    frame_m = np.zeros((out_h, out_w), dtype=bool)
    x_left = max(0, (out_w - target_w) // 2)
    y_off = max(0, y_top + (fit_h - actual_h) // 2)
    y_end = min(out_h, y_off + actual_h)
    x_end = min(out_w, x_left + target_w)
    frame_rgb[y_off:y_end, x_left:x_end, :] = res_rgb[: y_end - y_off, : x_end - x_left, :]
    frame_m[y_off:y_end, x_left:x_end] = res_m[: y_end - y_off, : x_end - x_left]
    return frame_rgb, frame_m


def _chamfer_alignment_score(edges_a: np.ndarray, edges_b: np.ndarray, max_dist: int = 16) -> float:
    """Vectorized symmetric Chamfer alignment in [0..1] using morphological dilation rings."""
    na = int(np.sum(edges_a))
    nb = int(np.sum(edges_b))
    if na < 12 or nb < 12:
        return 1.0 if (na < 12 and nb < 12) else 0.5

    def _mean_dist(src: np.ndarray, dst_targets: np.ndarray) -> float:
        dist_map = np.full(src.shape, float(max_dist + 1), dtype=np.float32)
        ring = dst_targets.copy()
        dist_map[ring] = 0.0
        for d in range(1, max_dist + 1):
            nxt = _morph_dilate4(ring)
            newly = nxt & (~ring)
            dist_map[newly] = float(d)
            ring = nxt
        return float(np.mean(dist_map[src]))

    d_ab = _mean_dist(edges_a, edges_b)
    d_ba = _mean_dist(edges_b, edges_a)
    mean_d = 0.5 * (d_ab + d_ba)
    return float(1.0 / (1.0 + mean_d / 6.0))


def _cutout_solidity(mask: np.ndarray) -> float:
    """Share of the outline that the cut-out fills once small gaps are closed and holes are filled. Low = ragged cut-out."""
    sc = max(1, max(mask.shape) // 256)
    m = np.pad(mask[::sc, ::sc], 8)
    solid = m.copy()
    for _ in range(4):
        solid = _morph_dilate4(solid)
    outside = np.zeros_like(solid)
    outside[0, :] = True
    while True:
        grown = (_morph_dilate4(outside) & ~solid) | outside
        if np.array_equal(grown, outside):
            break
        outside = grown
    filled = ~outside
    for _ in range(4):
        filled = _morph_erode4(filled)
    return float(m.sum()) / max(1, int((filled | m).sum()))


def evaluate_reference_matching(
    mesh_objs: list[bpy.types.Object],
    bmin: Vector,
    bmax: Vector,
    out_dir: Path,
    ref_specs: list[tuple[str, float, Path]],
    front_axis: str = "-Y",
    use_ortho: bool = False,
    samples: int = 20,
    strip_white_mannequin: bool = False,
    outline_points: np.ndarray | None = None,
    top_nose: str = "auto",
) -> tuple[list[ReferenceViewMetric], Path | None]:
    """
    Render eye-level (elev=0 deg) telephoto (85mm) or orthographic Lit PBR + Shading Normal passes
    (top and three-quarter views: from the camera whose outline fits the picture best, see reference_pose.py)
    for each supplied reference view, compute Silhouette IoU, 10-band Z-calipers, interior crease
    alignment, and CIE L*a*b* chroma delta, and emit `qa_reference_match_strip.png`.
    """
    if not ref_specs or not mesh_objs:
        return [], None

    out_w, out_h = 512, 560
    target_fg_h = 464
    y_top_base = (out_h - target_fg_h) // 2 + 8

    scene = bpy.context.scene
    prev_state = _save_render_state(scene)
    prev_hidden = [(o, o.hide_render) for o in scene.objects]
    keep_objs = set(mesh_objs)

    world = None
    cam_obj = None
    rig_empty = None
    lights: list[bpy.types.Object] = []
    created_mats: list[bpy.types.Material] = []
    mat_snapshot: dict[str, Any] | None = None
    tmp_dir = out_dir / "_ref_tmp"

    metrics: list[ReferenceViewMetric] = []
    visual_rows: list[tuple[str, np.ndarray]] = []
    caliper_z_pcts = [10, 20, 30, 40, 50, 58, 66, 74, 84, 93]

    try:
        _configure_render_engine(scene, out_w, out_h, max(8, samples))

        for o in scene.objects:
            if o in keep_objs:
                o.hide_render = False
            elif o.type in _RENDERABLE_OBJ_TYPES:
                o.hide_render = True

        world = bpy.data.worlds.new("_QA_RefWorld")
        scene.world = world
        bg_node = world.node_tree.nodes.get("Background")
        if bg_node:
            bg_node.inputs["Color"].default_value = (0.16, 0.17, 0.19, 1.0)
            bg_node.inputs["Strength"].default_value = 0.85

        center = 0.5 * (bmin + bmax)
        ext = bmax - bmin
        radius = max(0.5 * ext.length, 0.15)

        cam_data = bpy.data.cameras.new("_QA_RefCam")
        if use_ortho:
            cam_data.type = "ORTHO"
            cam_data.ortho_scale = max(ext.x, ext.y, ext.z) * 1.18
            cam_dist = radius * 4.0
        else:
            cam_data.type = "PERSP"
            cam_data.lens = 85.0  # Telephoto turnaround lens minimizes perspective foreshortening
            fov = cam_data.angle
            cam_dist = (radius * 1.18) / max(math.sin(fov * 0.5), 0.10)
        cam_data.clip_start = max(0.005, radius * 0.01)
        cam_data.clip_end = max(100.0, radius * 30.0)
        cam_obj = bpy.data.objects.new("_QA_RefCam", cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj

        rig_empty = bpy.data.objects.new("_QA_RefLightRig", None)
        rig_empty.location = center
        scene.collection.objects.link(rig_empty)

        def _add_light(name: str, offset: Vector, energy_scale: float, size_scale: float) -> bpy.types.Object:
            ld = bpy.data.lights.new(name, type="AREA")
            ld.energy = energy_scale * (cam_dist * cam_dist)
            ld.size = radius * size_scale
            lo = bpy.data.objects.new(name, ld)
            lo.parent = rig_empty
            lo.location = offset
            lo.rotation_euler = (-offset).normalized().to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(lo)
            return lo

        lights = [
            _add_light("_QA_RefKey", Vector((cam_dist * 0.70, -cam_dist * 0.95, cam_dist * 0.55)), 5.0, 1.2),
            _add_light("_QA_RefFill", Vector((-cam_dist * 0.90, -cam_dist * 0.85, cam_dist * 0.20)), 2.6, 1.5),
            _add_light("_QA_RefRim", Vector((-cam_dist * 0.30, cam_dist * 0.95, cam_dist * 0.55)), 3.0, 1.0),
        ]

        mat_snapshot = _snapshot_materials(mesh_objs)
        normal_mats: dict[int, list[bpy.types.Material]] = {}
        for obj in mesh_objs:
            nm_list = [_build_world_normal_override_material(s.material) for s in obj.material_slots]
            normal_mats[obj.as_pointer()] = nm_list
            created_mats.extend(nm_list)

        base_yaw_map = {"-Y": 0.0, "+Y": 180.0, "+X": 90.0, "-X": -90.0}
        base_yaw_deg = base_yaw_map.get(front_axis.upper(), 0.0)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        straight_lens = (cam_data.type, cam_data.angle, cam_dist)
        for view_name, rel_yaw_deg, ref_path in ref_specs:
            ref_rgba_raw = _load_image_srgb_rgba_top_down(ref_path, max_dim=768)
            ref_mask_raw = _extract_reference_fg_mask(ref_rgba_raw, strip_white_mannequin=strip_white_mannequin)
            # Holes in a ready-made cut-out are the subject's own, so only our own cut-outs are judged
            solidity = 1.0 if _has_transparent_background(ref_rgba_raw) else _cutout_solidity(ref_mask_raw)
            pose = reference_pose.Pose(yaw_deg=rel_yaw_deg)
            # Without a subject there is no outline to fit; the view then fails with an IoU of 0
            if ref_mask_raw.any() and (view_name == "TOP" or view_name.endswith("THREE_QUARTER")):
                pts = (outline_points - np.array(center)) / radius
                if view_name == "TOP":
                    pose = reference_pose.find_top(pts, ref_mask_raw, base_yaw_deg, top_nose)
                    ref_rgba_raw = np.rot90(ref_rgba_raw, pose.picture_turns)
                    ref_mask_raw = np.rot90(ref_mask_raw, pose.picture_turns)
                else:
                    pose = reference_pose.find_three_quarter(pts, ref_mask_raw, base_yaw_deg, view_name.startswith("REAR"))
            yaw_rad, pitch_rad = math.radians(base_yaw_deg + pose.yaw_deg), math.radians(pose.pitch_deg)
            cam_data.type, cam_data.angle, view_dist = straight_lens
            if pose.distance and cam_data.type == "PERSP":
                view_dist = pose.distance * radius
                cam_data.angle = 2.0 * math.asin(min(0.95, 1.18 / pose.distance))
            to_cam, right, up = (Vector(a) for a in reference_pose.camera_axes(yaw_rad, pitch_rad))
            cam_obj.location = center + to_cam * view_dist
            cam_obj.rotation_euler = Matrix((right, up, to_cam)).transposed().to_euler()
            rig_empty.rotation_euler = (-pitch_rad, 0.0, yaw_rad)

            # Pass A: Lit PBR render
            _apply_orig_materials(mat_snapshot)
            for lo in lights:
                lo.hide_render = False
            if bg_node:
                bg_node.inputs["Strength"].default_value = 0.85
            pbr_file = tmp_dir / f"ref3d_pbr_{view_name}.png"
            scene.render.filepath = str(pbr_file)
            bpy.ops.render.render(write_still=True)
            pbr_rgba = _load_image_srgb_rgba_top_down(pbr_file, max_dim=1024)

            # Pass B: Shading Normal render (for shadow-free interior crease matching)
            for obj in mesh_objs:
                nm_list = normal_mats[obj.as_pointer()]
                for idx, slot in enumerate(obj.material_slots):
                    slot.material = nm_list[idx]
            for lo in lights:
                lo.hide_render = True
            if bg_node:
                bg_node.inputs["Strength"].default_value = 0.0
            nrm_file = tmp_dir / f"ref3d_nrm_{view_name}.png"
            scene.render.filepath = str(nrm_file)
            bpy.ops.render.render(write_still=True)
            nrm_rgba = _load_image_srgb_rgba_top_down(nrm_file, max_dim=1024)

            for tf in (pbr_file, nrm_file):
                try:
                    tf.unlink()
                except OSError:
                    pass

            mesh_mask_raw = pbr_rgba[:, :, 3] >= 0.35

            rb0, rb1, rx0, rx1, ref_aspect = _fg_bbox_and_aspect(ref_mask_raw)
            mb0, mb1, mx0, mx1, mesh_aspect = _fg_bbox_and_aspect(mesh_mask_raw)

            # Shared vertical pixel height `fit_h` guarantees 0%..100% Z locks identically without clipping wide props
            fit_h = min(target_fg_h, max(16, int((out_w - 64) / max(ref_aspect, mesh_aspect, 0.20))))
            y_top = y_top_base + (target_fg_h - fit_h) // 2

            ref_rgb_n, ref_m_n = _place_isotropic_in_frame(
                ref_rgba_raw[:, :, :3], ref_mask_raw, (rb0, rb1, rx0, rx1), fit_h, out_w, out_h, y_top
            )
            mesh_rgb_n, mesh_m_n = _place_isotropic_in_frame(
                pbr_rgba[:, :, :3], mesh_mask_raw, (mb0, mb1, mx0, mx1), fit_h, out_w, out_h, y_top
            )
            mesh_nrm_n, _ = _place_isotropic_in_frame(
                nrm_rgba[:, :, :3], mesh_mask_raw, (mb0, mb1, mx0, mx1), fit_h, out_w, out_h, y_top
            )

            # Auto-check horizontal flip on SIDE profile (artists/generators supply either Left-90 or Right-90)
            auto_mirrored = False
            inter = int(np.sum(ref_m_n & mesh_m_n))
            union = max(1, int(np.sum(ref_m_n | mesh_m_n)))
            iou = inter / union
            if view_name == "SIDE":
                ref_m_flip = ref_m_n[:, ::-1]
                iou_flip = int(np.sum(ref_m_flip & mesh_m_n)) / max(1, int(np.sum(ref_m_flip | mesh_m_n)))
                if iou_flip > iou + 0.035:
                    ref_m_n = ref_m_flip
                    ref_rgb_n = ref_rgb_n[:, ::-1, :].copy()
                    iou = iou_flip
                    auto_mirrored = True

            ref_area = max(1, int(np.sum(ref_m_n)))
            overfill_mask = mesh_m_n & (~ref_m_n)
            underfill_mask = ref_m_n & (~mesh_m_n)
            overlap_mask = mesh_m_n & ref_m_n
            overfill_pct = 100.0 * float(np.sum(overfill_mask)) / ref_area
            underfill_pct = 100.0 * float(np.sum(underfill_mask)) / ref_area
            aspect_err_pct = 100.0 * (mesh_aspect - ref_aspect) / max(ref_aspect, 1e-4)

            # 10-band horizontal Z-calipers (occupied foreground cross-section width averaged over +-4px band,
            # avoiding 300% empty-air jumps when thin hanging fingertips or quillon tips graze a single row)
            calipers: list[ZCaliperSlice] = []
            worst_z = 50
            worst_err = 0.0
            caliper_y_rows: list[tuple[int, int, float]] = []
            for zp in caliper_z_pcts:
                yc = int(round((y_top + fit_h - 1) - (zp / 100.0) * (fit_h - 1)))
                r0 = max(y_top, yc - 4)
                r1 = min(y_top + fit_h, yc + 5)

                def _band_occupied_width_norm(m_band: np.ndarray) -> float:
                    if m_band.shape[0] == 0:
                        return 0.0
                    row_counts = np.sum(m_band, axis=1).astype(np.float32)
                    return float(np.mean(row_counts)) / float(fit_h)

                r_span = _band_occupied_width_norm(ref_m_n[r0:r1, :])
                m_span = _band_occupied_width_norm(mesh_m_n[r0:r1, :])
                err_pct = 100.0 * (m_span - r_span) / max(r_span, 0.025) if (r_span > 0.01 or m_span > 0.01) else 0.0
                calipers.append(
                    ZCaliperSlice(
                        z_pct=zp,
                        ref_span_norm=round(r_span, 4),
                        mesh_span_norm=round(m_span, 4),
                        width_error_pct=round(err_pct, 1),
                    )
                )
                caliper_y_rows.append((zp, yc, err_pct))
                if r_span >= 0.04 and abs(err_pct) > abs(worst_err):
                    worst_err = err_pct
                    worst_z = zp

            # Interior crease & landmark alignment (erode overlap by 3px so outer silhouette rim is excluded)
            interior_mask = overlap_mask.copy()
            for _ in range(3):
                interior_mask = _morph_erode4(interior_mask)

            ref_lum = 0.2126 * ref_rgb_n[:, :, 0] + 0.7152 * ref_rgb_n[:, :, 1] + 0.0722 * ref_rgb_n[:, :, 2]
            mesh_lum = 0.2126 * mesh_rgb_n[:, :, 0] + 0.7152 * mesh_rgb_n[:, :, 1] + 0.0722 * mesh_rgb_n[:, :, 2]
            nrm_grad = np.maximum.reduce([
                _sobel_mag(mesh_nrm_n[:, :, 0]),
                _sobel_mag(mesh_nrm_n[:, :, 1]),
                _sobel_mag(mesh_nrm_n[:, :, 2]),
            ])
            ref_grad = _sobel_mag(ref_lum)
            mesh_comb_grad = 0.60 * nrm_grad + 0.40 * _sobel_mag(mesh_lum)

            if int(np.sum(interior_mask)) >= 64:
                r_thr = max(0.055, float(np.percentile(ref_grad[interior_mask], 84)))
                m_thr = max(0.055, float(np.percentile(mesh_comb_grad[interior_mask], 84)))
                ref_edges = interior_mask & (ref_grad >= r_thr)
                mesh_edges = interior_mask & (mesh_comb_grad >= m_thr)
                crease_score = _chamfer_alignment_score(ref_edges, mesh_edges, max_dist=16)
            else:
                ref_edges = np.zeros_like(interior_mask)
                mesh_edges = np.zeros_like(interior_mask)
                crease_score = 1.0

            # Perceptual CIE L*a*b* chromaticity & lightness comparison inside overlap
            if int(np.sum(overlap_mask)) >= 32:
                ref_lab = _srgb_to_cie_lab(ref_rgb_n[overlap_mask])
                mesh_lab = _srgb_to_cie_lab(mesh_rgb_n[overlap_mask])
                da = float(np.median(mesh_lab[:, 1]) - np.median(ref_lab[:, 1]))
                db = float(np.median(mesh_lab[:, 2]) - np.median(ref_lab[:, 2]))
                chroma_dab = math.hypot(da, db)
                dl_bias = float(np.median(mesh_lab[:, 0]) - np.median(ref_lab[:, 0]))
            else:
                chroma_dab = 0.0
                dl_bias = 0.0

            v_metric = ReferenceViewMetric(
                view_name=view_name,
                reference_path=str(ref_path),
                auto_mirrored_horizontal=auto_mirrored,
                silhouette_iou=round(float(iou), 4),
                overfill_excess_pct=round(overfill_pct, 2),
                underfill_missing_pct=round(underfill_pct, 2),
                ref_aspect_w_over_h=round(ref_aspect, 4),
                mesh_aspect_w_over_h=round(mesh_aspect, 4),
                aspect_error_pct=round(aspect_err_pct, 2),
                interior_crease_alignment=round(crease_score, 4),
                chroma_delta_ab=round(chroma_dab, 2),
                lightness_bias_l=round(dl_bias, 2),
                worst_caliper_z_pct=worst_z,
                worst_caliper_error_pct=round(worst_err, 1),
                z_calipers=calipers,
                camera_yaw_deg=round(pose.yaw_deg, 1),
                camera_pitch_deg=round(pose.pitch_deg, 1),
                reference_quarter_turns=pose.picture_turns,
                reference_cutout_solidity=round(solidity, 3),
            )
            metrics.append(v_metric)

            # Build 4-panel visual row (512x560 x 4 = 2048x560)
            bg_grad = np.linspace(0.17, 0.11, out_h, dtype=np.float32)[:, None, None]
            base_bg = np.broadcast_to(bg_grad, (out_h, out_w, 3)).copy()
            for _, yc, _ in caliper_y_rows:
                if 0 <= yc < out_h:
                    base_bg[yc, ::8, :] = 0.24

            def _make_panel(fg_rgb: np.ndarray, fg_m: np.ndarray, title: str) -> np.ndarray:
                p = np.ones((out_h, out_w, 4), dtype=np.float32)
                m3 = fg_m[:, :, None].astype(np.float32)
                p[:, :, :3] = fg_rgb * m3 + base_bg * (1.0 - m3)
                _draw_text_top_down(p, title, 10, 10, (0.90, 0.93, 0.98, 1.0), scale=2)
                return p

            p1 = _make_panel(ref_rgb_n, ref_m_n, f"2D REF {view_name}" + (" (MIRRORED)" if auto_mirrored else ""))
            p2 = _make_panel(mesh_rgb_n, mesh_m_n, f"3D PBR {view_name} (ASPECT {aspect_err_pct:+.1f}%)")

            # Panel 3: Silhouette Over/Under Diff + Z-Caliper Margin Callouts
            p3 = np.ones((out_h, out_w, 4), dtype=np.float32)
            p3[:, :, :3] = base_bg
            p3[overlap_mask, :3] = (0.78, 0.81, 0.86)
            p3[overfill_mask, :3] = (0.95, 0.24, 0.24)   # RED = 3D sticks out (trim)
            p3[underfill_mask, :3] = (0.14, 0.78, 0.96)  # CYAN = 3D missing volume (expand)
            _draw_text_top_down(p3, f"IOU: {iou * 100:.1f}% | RED=TRIM CYAN=ADD", 10, 10, (0.96, 0.96, 0.98, 1.0), scale=2)
            _draw_text_top_down(
                p3,
                f"OVER: {overfill_pct:.1f}%  UNDER: {underfill_pct:.1f}%",
                10,
                out_h - 24,
                (0.86, 0.90, 0.95, 1.0),
                scale=2,
            )
            for zp, yc, err_p in caliper_y_rows:
                c_col = (
                    (0.32, 0.92, 0.48, 1.0)
                    if abs(err_p) <= 10.0
                    else ((0.98, 0.78, 0.22, 1.0) if abs(err_p) <= 20.0 else (0.98, 0.34, 0.34, 1.0))
                )
                _draw_text_top_down(p3, f"Z{zp:02d}:{err_p:+.0f}%", out_w - 86, max(30, min(out_h - 38, yc - 4)), c_col, scale=1)

            # Panel 4: Interior Crease Overlay (Gold = Ref, Cyan = 3D, Bright Green = Matched) + Chroma Stats
            p4 = np.ones((out_h, out_w, 4), dtype=np.float32)
            p4[:, :, :3] = base_bg * 0.85
            p4[overlap_mask, :3] = 0.22 + 0.25 * mesh_lum[overlap_mask][:, None]
            ref_e_dil = _morph_dilate4(ref_edges)
            mesh_e_dil = _morph_dilate4(mesh_edges)
            both_e = ref_e_dil & mesh_e_dil
            p4[ref_e_dil & (~both_e), :3] = (0.98, 0.76, 0.16)   # Gold = Ref landmark
            p4[mesh_e_dil & (~both_e), :3] = (0.16, 0.84, 0.98)  # Cyan = 3D normal/albedo crease
            p4[both_e, :3] = (0.72, 1.00, 0.78)                  # Mint-White = Locked crease
            _draw_text_top_down(p4, f"CREASES: {crease_score:.2f} (GOLD=REF CYAN=3D)", 10, 10, (0.92, 0.94, 0.98, 1.0), scale=2)
            _draw_text_top_down(
                p4,
                f"LAB CHROMA DAB: {chroma_dab:.1f} | DL: {dl_bias:+.1f}",
                10,
                out_h - 24,
                (0.86, 0.90, 0.95, 1.0),
                scale=2,
            )

            row_strip = np.concatenate([p1, p2, p3, p4], axis=1)
            for c_idx in range(1, 4):
                row_strip[:, c_idx * out_w : c_idx * out_w + 1, :3] = 0.24
            row_title = (
                f"VIEW {view_name}: IOU {iou * 100:.1f}% | WORST CALIPER Z={worst_z}% ({worst_err:+.1f}%) | "
                f"CREASE ALIGN {crease_score:.2f} | CHROMA DAB {chroma_dab:.1f}"
            )
            visual_rows.append((row_title, row_strip))
    finally:
        if mat_snapshot is not None:
            _restore_materials(mat_snapshot)
        for ob in [cam_obj, rig_empty, *lights]:
            if ob is None:
                continue
            data = ob.data
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except ReferenceError:
                pass
            if isinstance(data, bpy.types.Light):
                try:
                    bpy.data.lights.remove(data)
                except ReferenceError:
                    pass
            elif isinstance(data, bpy.types.Camera):
                try:
                    bpy.data.cameras.remove(data)
                except ReferenceError:
                    pass
        _restore_render_state(scene, prev_state)
        if world is not None:
            try:
                bpy.data.worlds.remove(world)
            except ReferenceError:
                pass
        for m in created_mats:
            try:
                bpy.data.materials.remove(m)
            except ReferenceError:
                pass
        for o, was_hidden in prev_hidden:
            try:
                o.hide_render = was_hidden
            except ReferenceError:
                pass
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Assemble `qa_reference_match_strip.png`
    banner_h = 60
    row_hdr_h = 28
    sheet_w = out_w * 4
    sheet_h = banner_h + len(visual_rows) * (row_hdr_h + out_h)
    sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.float32)
    sheet[:, :, :3] = 0.07
    sheet[:, :, 3] = 1.0

    mean_iou = float(np.mean([m.silhouette_iou for m in metrics]))
    hdr_col = (0.22, 0.88, 0.42, 1.0) if mean_iou >= 0.80 else ((0.96, 0.76, 0.20, 1.0) if mean_iou >= 0.65 else (0.96, 0.28, 0.28, 1.0))
    _draw_text_top_down(
        sheet,
        f"REFERENCE DATA OPTICS | VIEWS: {len(metrics)} | MEAN SILHOUETTE IOU: {mean_iou * 100:.1f}%",
        16,
        11,
        hdr_col,
        scale=2,
    )
    _draw_text_top_down(
        sheet,
        "COL 1: 2D REF | COL 2: 3D PBR | COL 3: RED=TRIM / CYAN=ADD + Z-CALIPERS | COL 4: INTERIOR CREASES & LAB COLOR",
        16,
        35,
        (0.82, 0.85, 0.90, 1.0),
        scale=2,
    )

    yc_cur = banner_h
    for r_title, r_strip in visual_rows:
        sheet[yc_cur : yc_cur + row_hdr_h, :, :3] = 0.11
        _draw_text_top_down(sheet, r_title, 16, yc_cur + 7, (0.92, 0.94, 0.98, 1.0), scale=2)
        yc_cur += row_hdr_h
        sheet[yc_cur : yc_cur + out_h, :, :] = r_strip
        yc_cur += out_h

    ref_png = out_dir / "qa_reference_match_strip.png"
    bot_up = np.clip(sheet[::-1, :, :], 0.0, 1.0).astype(np.float32)
    out_img = bpy.data.images.new("_QA_RefSheetOut", width=sheet_w, height=sheet_h, alpha=True, float_buffer=False)
    out_img.colorspace_settings.name = "sRGB"
    out_img.filepath_raw = str(ref_png)
    out_img.file_format = "PNG"
    out_img.pixels.foreach_set(bot_up.ravel())
    out_img.save()
    bpy.data.images.remove(out_img)
    return metrics, ref_png


# ---------------------------------------------------------------------------
# Rule Evaluation & Main Entry Point
# ---------------------------------------------------------------------------
def evaluate_qa_rules(report: MeshQAReport) -> None:
    sx, sy, sz = report.size_xyz_m
    flags = report.flags
    warns = report.warnings

    if report.triangle_count == 0:
        flags.append("EMPTY_MESH_ZERO_TRIANGLES")
        report.status = "FAIL"
        return

    # Sole-to-Z=0 ground snap check (garments sit at skeletal bind height above Z=0)
    if report.resolved_mode == "garment":
        if report.bounds_min_m[2] < -0.025 or report.bounds_max_m[2] > 2.30:
            flags.append(
                f"GARMENT_METRIC_Z_BOUNDS_INVALID (Z=[{report.bounds_min_m[2]:.3f}..{report.bounds_max_m[2]:.3f}] m; expected skeletal bind elevation in 0..2.2 m)"
            )
    else:
        if abs(report.sole_z_offset_mm) > 25.0:
            flags.append(f"SOLE_OFF_GROUND_Z ({report.sole_z_offset_mm:+.1f} mm; snap min Z to 0)")
        elif abs(report.sole_z_offset_mm) > 5.0:
            warns.append(f"SOLE_SLIGHT_Z_OFFSET ({report.sole_z_offset_mm:+.1f} mm)")

    # Floating disconnected trash islands
    if report.floating_trash_island_count > 0:
        flags.append(f"FLOATING_TRASH_ISLANDS ({report.floating_trash_island_count} stray micro-islands)")

    # Broken neighboring face winding contiguity (mixed flipped faces)
    if report.inconsistent_winding_edge_ratio > 0.002:
        flags.append(
            f"BROKEN_FACE_WINDING_CONTIGUITY ({report.inconsistent_winding_edge_ratio * 100:.2f}% interior edges oppose neighbor winding)"
        )

    # Inside-out inverted normals or heavy non-manifold geometry
    if report.radial_outward_normal_score < 0.62:
        flags.append(f"INVERTED_OR_INSIDE_OUT_NORMALS (outward score {report.radial_outward_normal_score:.2f})")
    if report.non_manifold_edge_ratio > 0.03:
        warns.append(f"HIGH_NON_MANIFOLD_EDGES ({report.non_manifold_edge_ratio * 100:.1f}%)")

    # Cracks along UV seams (decimated without welding first)
    if report.torn_rim_edge_count > max(20, report.triangle_count * 0.002):
        flags.append(
            f"TORN_UV_SEAMS ({report.torn_rim_edge_count} open edges face each other across a crack; "
            "re-run scripts/prep_prop.py on the full-quality source, which welds before decimating)"
        )
    elif report.torn_seam_edge_count > 0:
        warns.append(f"SMALL_SURFACE_CRACKS ({report.torn_seam_edge_count} open edges face each other across a crack, or separate pieces meet there)")

    # Surface optics: inward parts, unpainted texture, ripple, and the features the caller asked for
    so = report.surface_optics
    if so:
        bf, blank, ripple = so["back_faces"], so["unpainted_uvs"], so["ripple"]

        def _where(parts: list[dict]) -> str:
            p = max(parts, key=lambda q: q["area_cm2"] * q["exposure_pct"])
            return f"largest: {p['object']} / {p['material']} at {p['seen_at_m']}"

        one_sided = [p for p in bf["inward_parts"] if not p["two_sided"]]
        if one_sided:
            flags.append(f"PARTS_FACING_INWARDS ({len(one_sided)}; {_where(one_sided)}; "
                         "one-sided materials in Unreal leave them out, so flip their faces)")
        elif bf["inward_parts"]:
            warns.append(f"TWO_SIDED_PARTS_FACING_INWARDS ({len(bf['inward_parts'])}; {_where(bf['inward_parts'])}; "
                         "only the file's two-sided mark keeps them visible, so flip their faces)")
        glimpsed = bf["gap_backs"] + (bf["partly_inward_parts"] if report.resolved_mode in ("prop", "hard_surface") else [])
        least_cm2 = (math.dist(report.bounds_min_m, report.bounds_max_m) * 0.006 * 100.0) ** 2
        glimpsed = [p for p in glimpsed if not p["two_sided"] and p["area_cm2"] * p["exposure_pct"] / 100.0 > least_cm2]
        if glimpsed:
            warns.append(f"BACK_FACES_IN_VIEW ({len(glimpsed)} parts show a back face from outside; {_where(glimpsed)}; "
                         "holes in Unreal unless the material is two-sided)")
        if blank["visible_area_pct"] > 1.0:
            flags.append(f"UNPAINTED_TEXTURE_IN_VIEW ({blank['visible_area_pct']:.1f}% of the surface shows the sheet's blank fill)")
        elif blank["visible_area_cm2"] > 0.0:
            spot = f" near {blank['spots'][0]['xyz_m']}" if blank["spots"] else ""
            warns.append(f"UNPAINTED_TEXTURE_IN_VIEW ({blank['visible_area_cm2']:.1f} cm2 shows the sheet's blank fill{spot})")
        if ripple["evaluated"] and ripple["ripple_p50_deg"] > RIPPLE_WARN_DEG:
            warns.append(f"RIPPLED_REFLECTIONS (glossy surfaces waver by {ripple['ripple_p50_deg']:.2f} deg, above {RIPPLE_WARN_DEG}; "
                         "see row 4 of the contact sheet. Ignore it if all of the gloss is meant to be textured)")
        mixed = [m["material"] for m in so["mirrored_glow"]]
        if mixed:
            warns.append(f"MIRRORED_GLOW_TEXTURE ({', '.join(mixed)}: some faces show the picture mirrored and others do not, "
                         "so any lettering or logo on it reads backwards on one of them)")
        for m in so["normal_map_lookalikes"]:
            warns.append(f"ROUGH_METAL_SHEET_LOOKS_LIKE_NORMAL_MAP ({m['image']} on {m['material']}, average {m['average_rgb']}; Unreal may "
                         "import it as a normal map and lose the metal. Check its compression there, or fill the unused red channel with white)")
        flags.extend(so["missing_features"])

    # UV unwrap check
    if report.uv_layer_count == 0:
        warns.append("MISSING_UV_MAP (0 UV layers)")

    # Mode-specific topology checks
    if report.resolved_mode == "biped":
        if sz < 1.15 or sz > 2.75:
            flags.append(f"BIPED_METRIC_SCALE_OUT_OF_RANGE (height {sz:.2f} m; expected ~1.5-2.2 m)")
        if report.width_to_depth_ratio < 1.30:
            flags.append(
                f"BIPED_NOT_FACING_Y_OR_NOT_APOSE (width/depth = {report.width_to_depth_ratio:.2f} < 1.30; check 90-deg sideways rotation or --front-axis)"
            )
        if report.bilateral_x_symmetry_ratio < 0.72:
            warns.append(f"BIPED_X_ASYMMETRY (symmetry ratio {report.bilateral_x_symmetry_ratio:.2f})")

        # Webbed-thigh & fused-arm cross-section loop audit
        loop_by_label = {s.label: s.loop_count for s in report.slice_loops}
        ankles = loop_by_label.get("ankles_10pct", 0)
        knees = loop_by_label.get("knees_28pct", 0)
        thighs = loop_by_label.get("upper_thighs_44pct", 0)
        chest = loop_by_label.get("chest_arms_73pct", 0)

        # If ankles & knees have >= 2 separate legs (not a floor-length robe), upper thighs at 44% must also stay >= 2 loops
        if ankles >= 2 and knees >= 2 and thighs == 1:
            flags.append("WEBBED_UPPER_THIGHS_AT_44PCT_Z (2 leg loops merge into 1 bridged loop below pelvis)")
        elif ankles == 1 and knees == 1 and thighs == 1:
            warns.append("SINGLE_LOWER_BODY_ENVELOPE (robe/skirt detected or fully fused legs — verify on Clay Row 1)")

        # At 73% height in A-pose, torso + left arm + right arm should yield >= 3 loops unless wearing a cape/poncho
        if chest == 1 and report.width_to_depth_ratio >= 1.45:
            flags.append("WEBBED_ARMPITS_OR_FUSED_SLEEVES_AT_73PCT_Z (single merged torso+arm cross-section loop)")

    elif report.resolved_mode == "garment":
        if report.open_boundary_edge_count < 12:
            flags.append(
                f"CLOSED_SOLID_GARMENT_SHELL ({report.open_boundary_edge_count} open boundary edges; expected open collar/cuff/hem loops)"
            )
        if report.non_manifold_edge_ratio > 0.002:
            flags.append(
                f"GARMENT_NON_MANIFOLD_EDGES ({report.non_manifold_edge_ratio * 100:.2f}% > 0.20%; check double-wall collapse)"
            )
        if report.bilateral_x_symmetry_ratio < 0.72:
            warns.append(f"GARMENT_X_ASYMMETRY (symmetry ratio {report.bilateral_x_symmetry_ratio:.2f})")

    elif report.resolved_mode == "hard_surface":
        if report.unbeveled_sharp_edge_ratio > 0.30:
            warns.append(
                f"UNBEVELED_RAZOR_90DEG_EDGES ({report.unbeveled_sharp_edge_ratio * 100:.1f}% sharp edges lack bevel chamfer catchlights)"
            )

    # Two-sided garment fit optics (--ref-body): support-zone hover, rim gaps, poke-through, drape sanity
    if report.garment_fit:
        flags.extend(report.garment_fit.get("flags", []))
        warns.extend(report.garment_fit.get("warnings", []))

    # Character ROI optics: true 3D mirrored-surface symmetry + curvature-invariant skin lumpiness
    if report.character_roi.get("evaluated"):
        th = _load_tier1_thresholds()
        for key, token in (
            ("face_3d_symmetry_p95_mm", "FACE_3D_MIRROR_ASYMMETRY"),
            ("face_depth_mirror_p95_mm", "FACE_DEPTH_MIRROR_ASYMMETRY"),
            ("face_laplacian_roughness_p90", "FACE_SKIN_LUMPINESS"),
            ("face_laplacian_umbrella_p90_mm", "FACE_SKIN_LUMPINESS"),
        ):
            val = getattr(report, key)
            if val is None or key not in th:
                continue
            t = th[key]
            unit = " mm"
            if val > t["fail"]:
                flags.append(f"{token} ({key} {val:.2f}{unit} > {t['fail']:.2f}{unit})")
            elif val > t["warn"]:
                warns.append(f"{token} ({key} {val:.2f}{unit} > {t['warn']:.2f}{unit})")
    elif report.resolved_mode == "biped" and report.character_roi and not report.character_roi.get("has_head", True):
        warns.append("FACE_ROI_HEAD_NOT_FOUND (no head region located; face optics skipped)")

    # PBR De-Muddying & Convention Checks
    if report.baked_ao_mud_correlation >= 0.42:
        flags.append(
            f"BAKED_SHADOW_MUD_IN_BASECOLOR (AO-to-dark-albedo correlation {report.baked_ao_mud_correlation:.2f}; delight albedo)"
        )
    elif report.baked_ao_mud_correlation >= 0.28:
        warns.append(f"MODERATE_BAKED_AO_SHADING_IN_BASECOLOR (corr {report.baked_ao_mud_correlation:.2f})")

    for slot in report.pbr_slots:
        slot_tag = re.sub(r"[^A-Za-z0-9_]+", "_", slot.material_name).strip("_") or "UNNAMED"
        if slot.has_base_color_tex and slot.base_color_pixels_read:
            if slot.dark_albedo_ratio > 0.18:
                warns.append(f"SLOT_{slot_tag}_HEAVY_BLACK_TEXELS ({slot.dark_albedo_ratio * 100:.1f}% < 0.025 linear)")
            if slot.base_color_mean_lum > 0.82:
                warns.append(f"SLOT_{slot_tag}_ALBEDO_TOO_BRIGHT_FOR_LUMEN (mean {slot.base_color_mean_lum:.2f} > 0.82)")
        if slot.has_roughness_tex and slot.roughness_pixels_read and slot.roughness_std < 0.025:
            warns.append(f"SLOT_{slot_tag}_FLAT_DUMMY_ROUGHNESS (std {slot.roughness_std:.4f}; polish in TextureCraft)")
        elif not slot.has_roughness_tex and slot.has_base_color_tex:
            warns.append(f"SLOT_{slot_tag}_MISSING_ROUGHNESS_TEXTURE")
        if slot.has_normal_tex:
            cs = slot.normal_colorspace.strip().lower()
            if cs not in ("non-color", "raw", "scene_linear") and not cs.startswith("linear"):
                flags.append(f"SLOT_{slot_tag}_NORMAL_MAP_NOT_NON_COLOR ({slot.normal_colorspace})")
            if slot.normal_pixels_read and slot.normal_xy_std < 0.012:
                warns.append(f"SLOT_{slot_tag}_BLANK_FLAT_NORMAL_MAP")

    # Reference-image proportion, silhouette & chromaticity checks (when --ref-* pictures are supplied)
    for rv in report.reference_views:
        if rv.reference_cutout_solidity < 0.96:
            warns.append(f"REF_{rv.view_name}_RAGGED_CUTOUT (the picture's subject may not be cleanly separated from its background. "
                         "Check column 1 of the sheet; a PNG with a transparent background fixes it)")
        if rv.silhouette_iou < 0.65:
            flags.append(
                f"REF_{rv.view_name}_SILHOUETTE_MISMATCH (IoU {rv.silhouette_iou * 100:.1f}% < 65%; "
                f"worst Z={rv.worst_caliper_z_pct}% {rv.worst_caliper_error_pct:+.1f}%)"
            )
        elif rv.silhouette_iou < 0.80:
            warns.append(
                f"REF_{rv.view_name}_MODERATE_SILHOUETTE_DRIFT (IoU {rv.silhouette_iou * 100:.1f}%; "
                f"worst Z={rv.worst_caliper_z_pct}% {rv.worst_caliper_error_pct:+.1f}%)"
            )
        if abs(rv.worst_caliper_error_pct) > 22.0 and rv.silhouette_iou >= 0.65:
            warns.append(
                f"REF_{rv.view_name}_CALIPER_PROPORTION_DRIFT (Z={rv.worst_caliper_z_pct}% width error {rv.worst_caliper_error_pct:+.1f}%)"
            )
        if rv.chroma_delta_ab > 18.0:
            warns.append(f"REF_{rv.view_name}_COLOR_CHROMA_DRIFT (CIE LAB dAB {rv.chroma_delta_ab:.1f} > 18.0)")

    report.status = "FAIL" if flags else ("WARN" if warns else "PASS")


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    script_args = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    # Pre-normalize `--front-axis -Y/-X/+Y/+X` so argparse does not mistake leading `-` for a flag
    normalized_args: list[str] = []
    i = 0
    while i < len(script_args):
        tok = script_args[i]
        if tok == "--front-axis" and i + 1 < len(script_args) and script_args[i + 1].upper() in ("-Y", "+Y", "-X", "+X"):
            normalized_args.append(f"--front-axis={script_args[i + 1].upper()}")
            i += 2
            continue
        if tok.startswith("--front-axis="):
            val = tok.split("=", 1)[1]
            if val.upper() in ("-Y", "+Y", "-X", "+X"):
                normalized_args.append(f"--front-axis={val.upper()}")
                i += 1
                continue
        normalized_args.append(tok)
        i += 1
    script_args = normalized_args
    parser = argparse.ArgumentParser(description="Gate 1 Headless Blender 5.3 3D Mesh & PBR QA Inspector")
    parser.add_argument("--input", required=True, help="Path to .glb, .gltf, .fbx, .obj, or .blend asset")
    parser.add_argument(
        "--mode",
        choices=["auto", "biped", "garment", "prop", "hard_surface"],
        default="auto",
        help="Asset inspection profile (default: auto)",
    )
    parser.add_argument("--out-dir", default="", help="Output directory for JSON report and AOV contact sheet")
    parser.add_argument("--front-axis", default="-Y", choices=["-Y", "+Y", "+X", "-X"], help="Expected front forward axis in Blender")
    parser.add_argument("--ref-front", default="", help="Optional 2D reference image for FRONT (0 deg) silhouette/proportion matching")
    parser.add_argument("--ref-side", default="", help="Optional 2D reference image for SIDE (90 deg) depth/profile matching")
    parser.add_argument("--ref-back", default="", help="Optional 2D reference image for BACK (180 deg) matching")
    parser.add_argument("--ref-top", default="", help="Optional 2D reference image seen straight from above")
    parser.add_argument("--ref-top-nose", default="auto", choices=["auto", "up", "down", "left", "right"],
                        help="Side of the --ref-top picture that the front points to (auto picks the best outline; give it when both ends look alike)")
    parser.add_argument("--ref-front-three-quarter", default="", help="Optional 2D reference image from a front corner; its camera is found from the outline")
    parser.add_argument("--ref-rear-three-quarter", default="", help="Optional 2D reference image from a rear corner; its camera is found from the outline")
    parser.add_argument("--expect", default="", metavar="LIST",
                        help="Features the model must really have, not just painted on: any of glow,glass,parts or parts:4 (separate moving parts). FAIL if missing")
    parser.add_argument("--ref-ortho", action="store_true", help="Use strict orthographic projection instead of 85mm turnaround lens for reference matching")
    parser.add_argument("--samples", type=int, default=20, help="Cycles OptiX samples per AOV tile (default: 20)")
    parser.add_argument("--no-render", action="store_true", help="Skip 4-row AOV contact sheet render (JSON metrics only)")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 when status == FAIL")
    parser.add_argument(
        "--ref-body",
        default="",
        help="Reference character body (.fbx/.glb/.gltf/.obj/.blend) in the SAME bind space as the garment. "
        "Enables two-sided zone-stratified garment clearance, 3D rim gaps & qa_garment_fit_optics_strip.png (implies --mode garment on auto).",
    )
    parser.add_argument("--body-landmarks", default="", help="Optional landmarks JSON (ue_export_metahuman_ref.py bones_cm) when --ref-body has no armature")
    parser.add_argument(
        "--roi",
        default="auto",
        choices=["auto", "on", "off"],
        help="Face/hand ROI auto-zoom renders + 3D mirror symmetry + skin lumpiness (auto = on for biped)",
    )
    parser.add_argument(
        "--garment-style",
        default="fitted",
        choices=sorted(garment_fit_optics.GARMENT_STYLE_PRESETS.keys()),
        help="Clearance bound preset: support zones stay strict; ease/drape bounds relax for tunic/robe/cape (default: fitted)",
    )
    args = parser.parse_args(script_args)
    try:
        args.expect = surface_optics.parse_expected(args.expect)
    except ValueError as exc:
        parser.error(f"--expect: {exc}")
    return args


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def main() -> int:
    args = parse_cli_args()
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        sys.stderr.write(f"ERROR: Input asset does not exist: {input_path}\n")
        return 2

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "output" / f"qa_{input_path.stem}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    import_asset(input_path)

    arm_objs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    bone_shape_objs = {
        pb.custom_shape for a in arm_objs for pb in a.pose.bones if pb.custom_shape is not None
    }
    mesh_objs = [
        o for o in bpy.context.scene.objects
        if o.type == "MESH"
        and not o.hide_get()
        and o.visible_get()
        and o not in bone_shape_objs
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
    ]
    bone_count = sum(len(a.data.bones) for a in arm_objs)

    # Optional reference body for two-sided garment fit optics (imported AFTER garment objects are captured)
    body_objs: list[bpy.types.Object] = []
    body_arm = None
    ref_body_path: Path | None = None
    body_landmarks_path: Path | None = None
    if args.body_landmarks:
        body_landmarks_path = Path(args.body_landmarks).resolve()
        if not body_landmarks_path.is_file():
            sys.stderr.write(f"ERROR: --body-landmarks not found: {body_landmarks_path}\n")
            return 2
    if args.ref_body:
        ref_body_path = Path(args.ref_body).resolve()
        if not ref_body_path.is_file():
            sys.stderr.write(f"ERROR: --ref-body not found: {ref_body_path}\n")
            return 2
        if ref_body_path.suffix.lower() == ".blend":
            new_objs = append_blend_asset(ref_body_path)
        else:
            before = set(bpy.context.scene.objects)
            import_asset(ref_body_path)
            new_objs = [o for o in bpy.context.scene.objects if o not in before]
        body_arms = [o for o in new_objs if o.type == "ARMATURE"]
        body_bone_shapes = {
            pb.custom_shape for a in body_arms for pb in a.pose.bones if pb.custom_shape is not None
        }
        body_objs = [
            o for o in new_objs
            if o.type == "MESH"
            and not o.hide_get()
            and o.visible_get()
            and o not in body_bone_shapes
            and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        ]
        if not body_objs:
            sys.stderr.write(f"ERROR: --ref-body imported 0 visible mesh objects: {ref_body_path}\n")
            return 2
        body_arm = body_arms[0] if body_arms else None
        for o in new_objs:
            o.hide_render = True  # keep AOV / reference renders garment-only

    bm_raw, max_uvs = build_combined_world_bmesh(mesh_objs)
    v_count = len(bm_raw.verts)
    t_count = len(bm_raw.faces)

    facing_x = args.front_axis.upper() in ("+X", "-X")
    lat_idx = 1 if facing_x else 0
    depth_idx = 0 if facing_x else 1

    non_finite_vert_count = 0
    if v_count > 0:
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm_raw.verts], dtype=np.float64)
        finite_mask = np.all(np.isfinite(coords), axis=1)
        non_finite_vert_count = int(np.sum(~finite_mask))
        finite_coords = coords[finite_mask]
        if len(finite_coords) > 0:
            bmin_arr = finite_coords.min(axis=0)
            bmax_arr = finite_coords.max(axis=0)
            neg_lat_span = abs(min(0.0, float(bmin_arr[lat_idx])))
            pos_lat_span = abs(max(0.0, float(bmax_arr[lat_idx])))
            sym_x = min(neg_lat_span, pos_lat_span) / max(neg_lat_span, pos_lat_span, 1e-6)
        else:
            bmin_arr = np.zeros(3)
            bmax_arr = np.zeros(3)
            sym_x = 1.0
    else:
        bmin_arr = np.zeros(3)
        bmax_arr = np.zeros(3)
        sym_x = 1.0

    bmin = Vector(bmin_arr.tolist())
    bmax = Vector(bmax_arr.tolist())
    size_vec = bmax - bmin
    raw_diag = float(size_vec.length)
    diag_m = max(raw_diag, 1e-4) if math.isfinite(raw_diag) else 1.0
    width_m = float(size_vec[lat_idx]) if math.isfinite(float(size_vec[lat_idx])) else 0.0
    depth_m = float(size_vec[depth_idx]) if math.isfinite(float(size_vec[depth_idx])) else 0.0

    resolved_mode = args.mode
    if resolved_mode == "auto" and body_objs:
        resolved_mode = "garment"
    if resolved_mode == "auto":
        is_humanoid_proportions = (
            size_vec.z >= 1.25
            and size_vec.z <= 2.60
            and size_vec.z > max(size_vec.x, size_vec.y) * 1.15
            and width_m > depth_m * 1.15
        )
        resolved_mode = "biped" if (bone_count >= 15 or is_humanoid_proportions) else "prop"

    topo = compute_welded_islands_and_topology(bm_raw, diag_m)
    bm_welded = topo.pop("bm_welded")

    min_perim = max(0.035, min(size_vec.x, size_vec.y) * 0.08)
    slices = compute_z_slice_loops(bm_welded, float(bmin.z), float(bmax.z), min_perim) if t_count > 0 else []
    pbr_slots, mud_corr = inspect_pbr_materials_and_baked_ao(mesh_objs, bm_welded, diag_m)

    center_xy_mm = math.hypot(0.5 * (bmin.x + bmax.x), 0.5 * (bmin.y + bmax.y)) * 1000.0
    w_to_d = width_m / max(depth_m, 1e-5)

    report = MeshQAReport(
        status="PASS",
        input_path=str(input_path),
        resolved_mode=resolved_mode,
        mesh_object_count=len(mesh_objs),
        has_armature=len(arm_objs) > 0,
        bone_count=bone_count,
        vertex_count=v_count,
        triangle_count=t_count,
        uv_layer_count=max_uvs,
        material_slot_count=len(pbr_slots),
        bounds_min_m=[round(float(x), 4) for x in bmin],
        bounds_max_m=[round(float(x), 4) for x in bmax],
        size_xyz_m=[round(float(x), 4) for x in size_vec],
        sole_z_offset_mm=round(float(bmin.z) * 1000.0, 2),
        center_xy_offset_mm=round(center_xy_mm, 2),
        width_to_depth_ratio=round(w_to_d, 4),
        bilateral_x_symmetry_ratio=round(sym_x, 4),
        bbox_x_symmetry_ratio=round(sym_x, 4),
        slice_loops=slices,
        pbr_slots=pbr_slots,
        baked_ao_mud_correlation=mud_corr,
        **topo,
    )
    if non_finite_vert_count > 0:
        report.flags.append(
            f"NON_FINITE_MESH_VERTICES ({non_finite_vert_count} of {v_count} vertices contain NaN/Inf coordinates)"
        )

    bm_raw.free()
    bm_welded.free()

    surface = surface_optics.collect_surface(mesh_objs, _trace_upstream_image_and_channel, input_path.suffix.lower() in (".glb", ".gltf"))
    if t_count > 0:
        report.surface_optics = surface_optics.run_surface_optics(surface, diag_m, args.expect)

    # Optional Reference-Image Data Optics (--ref-*)
    ref_specs: list[tuple[str, float, Path]] = []
    for v_label, rel_yaw, raw_arg in (
        ("FRONT", 0.0, args.ref_front),
        ("SIDE", -90.0, args.ref_side),
        ("BACK", 180.0, args.ref_back),
        ("TOP", 0.0, args.ref_top),
        ("FRONT_THREE_QUARTER", 35.0, args.ref_front_three_quarter),
        ("REAR_THREE_QUARTER", 145.0, args.ref_rear_three_quarter),
    ):
        if raw_arg:
            rp = Path(raw_arg).resolve()
            if not rp.is_file():
                sys.stderr.write(f"ERROR: Reference image not found ({v_label}): {rp}\n")
                return 2
            ref_specs.append((v_label, rel_yaw, rp))

    if ref_specs and len(mesh_objs) > 0 and t_count > 0:
        ref_metrics, ref_sheet = evaluate_reference_matching(
            mesh_objs=mesh_objs,
            bmin=bmin,
            bmax=bmax,
            out_dir=out_dir,
            ref_specs=ref_specs,
            front_axis=args.front_axis,
            use_ortho=bool(args.ref_ortho),
            samples=max(8, args.samples),
            strip_white_mannequin=(resolved_mode == "garment"),
            outline_points=surface_optics.sample_surface(surface, 40000),
            top_nose=args.ref_top_nose,
        )
        report.reference_views = ref_metrics
        if ref_sheet:
            report.reference_contact_sheet_path = str(ref_sheet)

    # Two-sided garment fit optics against the reference body (Phase 2 / Milestone 2)
    if body_objs and len(mesh_objs) > 0 and t_count > 0:
        lm_json = None
        if body_landmarks_path is not None:
            lm_json = json.loads(body_landmarks_path.read_text(encoding="utf-8"))
        fit = garment_fit_optics.run_garment_fit_optics(
            garment_objs=mesh_objs,
            body_objs=body_objs,
            armature_obj=body_arm,
            landmarks_json=lm_json,
            style=args.garment_style,
            out_dir=out_dir,
            render_strip=not args.no_render,
            title=input_path.stem,
            front_axis=args.front_axis,
        )
        report.ref_body_path = str(ref_body_path)
        report.garment_fit_strip_path = fit.pop("strip_path", "")
        report.garment_fit = fit

    # Tier-1 character ROI optics (Phase 3 / Milestone 3)
    run_roi = args.roi == "on" or (args.roi == "auto" and resolved_mode == "biped")
    if run_roi and len(mesh_objs) > 0 and t_count > 0:
        cr = character_roi_optics.run_character_roi_optics(
            mesh_objs=mesh_objs,
            arm_objs=arm_objs,
            out_dir=out_dir,
            front_axis=args.front_axis,
            render=not args.no_render,
            samples=max(48, args.samples + 28),
        )
        report.face_3d_symmetry_p95_mm = cr.get("face_3d_symmetry_p95_mm")
        report.body_3d_symmetry_p95_mm = cr.get("body_3d_symmetry_p95_mm")
        report.face_laplacian_roughness_p90 = cr.get("face_laplacian_roughness_p90")
        report.face_laplacian_umbrella_p90_mm = cr.get("face_laplacian_umbrella_p90_mm")
        report.face_depth_mirror_p95_mm = cr.get("face_depth_mirror_p95_mm")
        report.face_roi_strip_path = cr.pop("face_roi_strip_path", "") or ""
        report.hand_roi_strip_path = cr.pop("hand_roi_strip_path", "") or ""
        report.roi_dir = cr.get("roi_dir", "") or ""
        report.character_roi = cr

    evaluate_qa_rules(report)

    if not args.no_render and len(mesh_objs) > 0 and t_count > 0:
        sheet_path = render_aov_contact_sheet(
            mesh_objs=mesh_objs,
            bmin=bmin,
            bmax=bmax,
            out_dir=out_dir,
            report=report,
            front_axis=args.front_axis,
            samples=max(4, args.samples),
        )
        report.aov_contact_sheet_path = str(sheet_path)

    json_path = out_dir / "mesh_qa_report.json"
    json_text = json.dumps(_sanitize_json_value(asdict(report)), indent=2, allow_nan=False)
    json_path.write_text(json_text, encoding="utf-8")

    print("\n=== GATE 1 MESH QA REPORT ===")
    print(json_text)
    print(f"=== SAVED: {json_path} ===")
    if report.aov_contact_sheet_path:
        print(f"=== AOV SHEET: {report.aov_contact_sheet_path} ===")
    if report.reference_contact_sheet_path:
        print(f"=== REF MATCH SHEET: {report.reference_contact_sheet_path} ===")
    if report.garment_fit_strip_path:
        print(f"=== GARMENT FIT STRIP: {report.garment_fit_strip_path} ===")
    if report.face_roi_strip_path:
        print(f"=== FACE ROI STRIP: {report.face_roi_strip_path} ===")
    if report.roi_dir:
        print(f"=== ROI TILES (learned_optics --roi-dir): {report.roi_dir} ===")

    if args.strict and report.status == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
