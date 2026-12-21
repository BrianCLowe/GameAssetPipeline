"""
GameAssetPipeline — Tier-1 Two-Sided Garment Fit Optics (Blender 5.3, NumPy + mathutils)

Shared by `scripts/mesh_qa_inspect.py` (`--mode garment --ref-body <body>`) and
`scripts/prep_metahuman_garment.py` (per-zone percentiles in `garment_prep_report.json`).

Why this exists (docs/agent-data-optics-plan.md, Phase 2): the previous garment checks were
ONE-SIDED — they only caught poke-through (min clearance) and silently ignored garments that
hover/float off the body (a collar standing 2-3 cm proud of the clavicles still "passed").

What it measures (exact BVH signed distance from every garment vertex to the reference body):
  * Zone-stratified two-sided clearance (min / p10 / p50 / p90 / p95 / max) for gravity SUPPORT
    zones (collar rim, shoulder tops, upper chest, upper back), tailored EASE zones (bust,
    underbust, sleeves, waist/hips) and FREE-DRAPE zones (skirt).
  * Open-boundary rim loops (collar / left_cuff / right_cuff / hem / other) measured directly in
    3D — no screen-space 2 px silhouette erosion blind spot.
  * Poke-through (signed < 0) counts, worst hover + worst poke world locations.
  * Skirt gravity sanity: radial flare monotonicity, horizontal "lampshade" ballooning, and
    curled-up hem detection; underbust "shrink-wrap vs drape" check for unbelted tunics/robes.
  * `qa_garment_fit_optics_strip.png` — "Tailor's Cutaway + Gap Heatmap Strip":
      Row 1: 4 orthographic cutaway slices (mid-sagittal, lateral shoulder, coronal, stacked
             horizontal collar/bust/waist rings) with the body filled dark grey and the garment
             drawn as a bright clearance-coloured contour + worst-gap mm ticks.
      Row 2: 3D signed-distance clearance heatmap (Front / Left / Back / Overhead).
    Colour key: RED < 0 mm poke | ORANGE 0-2 mm tight | GREEN 2-12 mm contact | YELLOW 12-30 mm
    ease | MAGENTA support zone above its hover bound (or > 30 mm) | CYAN > 30 mm on free drape.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import optics_draw as od

# Body sub-meshes that must never count as "skin" for clearance (MetaHuman / Fab / CC exports)
EXCLUDE_BODY_PAT = re.compile(
    r"(eye|teeth|tongue|lash|tear|saliva|cartilage|brow|hair|groom|occlusion|mouth|fuzz|peach)", re.IGNORECASE
)

SUPPORT_ZONES = ("collar_rim", "shoulders", "upper_chest", "upper_back")
EASE_ZONES = ("bust", "underbust", "underarm_side", "sleeves", "waist_hips")
DRAPE_ZONES = ("skirt_drape",)
REPORT_ONLY_ZONES = ("neckline_plunge", "head_neck_other")
ALL_ZONES = SUPPORT_ZONES + EASE_ZONES + DRAPE_ZONES + REPORT_ONLY_ZONES

# ---------------------------------------------------------------------------
# Garment-style presets: (metric, bound_mm, severity). severity FAIL -> flag, WARN -> warning.
# Support zones are strict on every style; ease zones relax for tunics/robes/capes (plan §9).
# ---------------------------------------------------------------------------
GARMENT_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "fitted": {
        "collar_rim": ("p95", 12.0, "FAIL"),
        "shoulders": ("p90", 14.0, "FAIL"),
        "upper_chest": ("p90", 18.0, "FAIL"),
        "upper_back": ("p90", 18.0, "FAIL"),
        "bust": ("p90", 30.0, "WARN"),
        "sleeves": ("p90", 25.0, "WARN"),
        "waist_hips": ("p90", 35.0, "WARN"),
        "underbust_min_drape_p50_mm": None,
    },
    "tunic": {
        "collar_rim": ("p95", 12.0, "FAIL"),
        "shoulders": ("p90", 14.0, "FAIL"),
        # Calibrated 2026-12-19 (scripts/calibration/run_calibration.py): good tunics <= 15.7 mm, floating builds >= 21 mm
        "upper_chest": ("p90", 20.0, "FAIL"),
        "upper_back": ("p90", 20.0, "FAIL"),
        "bust": ("p90", 40.0, "WARN"),
        "sleeves": ("p90", 45.0, "WARN"),
        "waist_hips": ("p90", 70.0, "WARN"),
        "underbust_min_drape_p50_mm": 12.0,
    },
    "robe": {
        "collar_rim": ("p95", 15.0, "FAIL"),
        "shoulders": ("p90", 16.0, "FAIL"),
        "upper_chest": ("p90", 28.0, "FAIL"),
        "upper_back": ("p90", 28.0, "FAIL"),
        "bust": ("p90", 60.0, "WARN"),
        "sleeves": ("p90", 80.0, "WARN"),
        "waist_hips": ("p90", 120.0, "WARN"),
        "underbust_min_drape_p50_mm": 15.0,
    },
    "cape": {
        "collar_rim": ("p95", 15.0, "FAIL"),
        "shoulders": ("p90", 18.0, "FAIL"),
        "upper_back": ("p90", 30.0, "FAIL"),
        "underbust_min_drape_p50_mm": None,
    },
}

POKE_FAIL_FRACTION = 0.005  # > 0.5 % of garment verts inside the body -> FAIL
POKE_FAIL_DEPTH_MM = -1.0  # any cluster (>= 3 verts) deeper than 1 mm inside -> FAIL
CONTACT_TIGHT_WARN_MM = 1.0  # min clearance below 1 mm -> UE skinning z-fight / clip risk (WARN)

FLAG_TOKEN_FOR_ZONE = {
    "collar_rim": "GARMENT_COLLAR_FLOATING_GAP",
    "shoulders": "GARMENT_SHOULDER_FLOATING_GAP",
    "upper_chest": "GARMENT_UPPER_CHEST_FLOATING_GAP",
    "upper_back": "GARMENT_UPPER_BACK_FLOATING_GAP",
    "bust": "GARMENT_BUST_LOOSE_EASE",
    "sleeves": "GARMENT_SLEEVE_LOOSE_EASE",
    "waist_hips": "GARMENT_WAIST_HIPS_LOOSE_EASE",
}

COL_POKE = (0.96, 0.16, 0.16)
COL_TIGHT = (1.00, 0.55, 0.12)
COL_CONTACT = (0.22, 0.86, 0.40)
COL_EASE = (0.96, 0.86, 0.22)
COL_HOVER = (1.00, 0.22, 0.92)
COL_DRAPE = (0.36, 0.66, 0.78)
COL_BODY_FILL = (0.27, 0.27, 0.29)
COL_BODY_EDGE = (0.62, 0.60, 0.58)

BASE_YAW = {"-Y": 0.0, "+Y": 180.0, "+X": 90.0, "-X": -90.0}


def _yaw_mat(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Geometry extraction
# ---------------------------------------------------------------------------
def _world_mesh_arrays_checked(objs: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluated world-space finite verts (N,3) float64, valid tris (M,3) int64, and stripped non-finite vert count."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    v_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    offset = 0
    bad_verts = 0
    for obj in objs:
        if obj.type != "MESH":
            continue
        eo = obj.evaluated_get(depsgraph)
        me = eo.to_mesh()
        if me is None or len(me.vertices) == 0:
            if me is not None:
                eo.to_mesh_clear()
            continue
        nv = len(me.vertices)
        co = np.empty(nv * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(nv, 3)
        mw = np.array(eo.matrix_world, dtype=np.float64)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tri = np.empty(nt * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(nt, 3)
        det = float(np.linalg.det(mw[:3, :3]))
        if math.isfinite(det) and det < 0.0:
            tri = tri[:, [0, 2, 1]]
        finite_v = np.all(np.isfinite(co) & (np.abs(co) < 1e12), axis=1)
        if not np.all(finite_v):
            bad_verts += int(np.sum(~finite_v))
            valid_idx = np.flatnonzero(finite_v)
            if len(valid_idx) == 0:
                eo.to_mesh_clear()
                continue
            remap = np.full(nv, -1, dtype=np.int64)
            remap[valid_idx] = np.arange(len(valid_idx), dtype=np.int64)
            co = co[valid_idx]
            tri = remap[tri]
            tri = tri[(tri[:, 0] >= 0) & (tri[:, 1] >= 0) & (tri[:, 2] >= 0)]
            nv = len(valid_idx)
        v_parts.append(co)
        t_parts.append(tri + offset)
        offset += nv
        eo.to_mesh_clear()
    if not v_parts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), bad_verts
    return np.concatenate(v_parts, axis=0), np.concatenate(t_parts, axis=0), bad_verts


def world_mesh_arrays(objs: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray]:
    """Evaluated (modifiers/armature applied) world-space verts (N,3) float64 + tris (M,3) int64."""
    v, t, _ = _world_mesh_arrays_checked(objs)
    return v, t


def weld(verts: np.ndarray, tris: np.ndarray, tol: float = 0.0002) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantized weld of coincident (UV-seam split) vertices. Strips non-finite verts. Returns (Vw, Tw, orig->welded map)."""
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    if len(verts) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    finite_v = np.all(np.isfinite(verts) & (np.abs(verts) < 1e12), axis=1)
    if not np.all(finite_v):
        valid_idx = np.flatnonzero(finite_v)
        if len(valid_idx) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int64),
                np.full(len(verts), -1, dtype=np.int64),
            )
        q = np.round(verts[valid_idx] / tol).astype(np.int64)
        _, first_sub, inv_sub = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv_sub = inv_sub.reshape(-1)
        vw = verts[valid_idx[first_sub]]
        inv = np.full(len(verts), -1, dtype=np.int64)
        inv[valid_idx] = inv_sub
    else:
        q = np.round(verts / tol).astype(np.int64)
        _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        vw = verts[first_idx]
    if len(tris) == 0:
        return vw, np.zeros((0, 3), dtype=np.int64), inv
    in_b = (
        (tris[:, 0] >= 0) & (tris[:, 0] < len(verts))
        & (tris[:, 1] >= 0) & (tris[:, 1] < len(verts))
        & (tris[:, 2] >= 0) & (tris[:, 2] < len(verts))
    )
    tw = inv[tris[in_b]]
    keep = (
        (tw[:, 0] >= 0) & (tw[:, 1] >= 0) & (tw[:, 2] >= 0)
        & (tw[:, 0] != tw[:, 1]) & (tw[:, 1] != tw[:, 2]) & (tw[:, 2] != tw[:, 0])
    )
    return vw, tw[keep], inv


def vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if len(verts) == 0 or len(tris) == 0:
        return np.zeros_like(verts, dtype=np.float64)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    vn = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)


def _angle_weighted_vertex_normals(verts: np.ndarray, tris: np.ndarray, unit_fn: np.ndarray) -> np.ndarray:
    """Baerentzen-Aanaes angle-weighted vertex pseudonormals using interior triangle corner angles."""
    vn = np.zeros_like(verts, dtype=np.float64)
    if len(verts) == 0 or len(tris) == 0:
        return vn
    p0 = verts[tris[:, 0]]
    p1 = verts[tris[:, 1]]
    p2 = verts[tris[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    l01 = np.maximum(np.linalg.norm(e01, axis=1), 1e-12)
    l12 = np.maximum(np.linalg.norm(e12, axis=1), 1e-12)
    l20 = np.maximum(np.linalg.norm(e20, axis=1), 1e-12)
    c0 = np.clip(np.einsum("ij,ij->i", e01, -e20) / (l01 * l20), -1.0, 1.0)
    c1 = np.clip(np.einsum("ij,ij->i", e12, -e01) / (l12 * l01), -1.0, 1.0)
    c2 = np.clip(np.einsum("ij,ij->i", e20, -e12) / (l20 * l12), -1.0, 1.0)
    angs = (np.arccos(c0), np.arccos(c1), np.arccos(c2))
    for k in range(3):
        np.add.at(vn, tris[:, k], unit_fn * angs[k][:, None])
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)


def boundary_loops(tris: np.ndarray, n_verts: int) -> list[np.ndarray]:
    """Connected components of open (1-face) boundary edges on a welded mesh."""
    if len(tris) == 0:
        return []
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    e.sort(axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    bnd = uniq[counts == 1]
    if len(bnd) == 0:
        return []
    parent = np.arange(n_verts)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in bnd:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    bverts = np.unique(bnd.reshape(-1))
    roots = np.array([find(int(v)) for v in bverts])
    loops = []
    for r in np.unique(roots):
        loops.append(bverts[roots == r])
    loops.sort(key=lambda a: -len(a))
    return loops


# ---------------------------------------------------------------------------
# Reference body signed-distance field (BVH + Baerentzen-Aanaes pseudonormals)
# ---------------------------------------------------------------------------
class BodyField:
    def __init__(self, verts: np.ndarray, tris: np.ndarray) -> None:
        self.v, t_raw, _ = weld(verts, tris, tol=0.0001)
        if len(self.v) > 0 and len(t_raw) > 0:
            e0 = self.v[t_raw[:, 1]] - self.v[t_raw[:, 0]]
            e1 = self.v[t_raw[:, 2]] - self.v[t_raw[:, 0]]
            cr = np.cross(e0, e1)
            area2 = np.linalg.norm(cr, axis=1)
            area = 0.5 * area2
            good_t = np.isfinite(area) & (area > 1e-12)
            self.t = t_raw[good_t]
            self.fn = cr[good_t] / area2[good_t, None]
        else:
            self.t = np.zeros((0, 3), dtype=np.int64)
            self.fn = np.zeros((0, 3), dtype=np.float64)

        self.vn = _angle_weighted_vertex_normals(self.v, self.t, self.fn)
        self.edge_normals: dict[tuple[int, int], np.ndarray] = {}
        self._edge_nrm_arr = np.zeros((0, 3), dtype=np.float64)
        self._edge_nrm_valid = np.zeros(0, dtype=bool)
        self._tri_edge_idx = np.zeros((0, 3), dtype=np.int64)
        if len(self.t) > 0:
            m = len(self.t)
            e_pairs = np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]], axis=0)
            e_sorted = np.sort(e_pairs, axis=1)
            e_fn = np.concatenate([self.fn, self.fn, self.fn], axis=0)
            uniq_e, inv_e = np.unique(e_sorted, axis=0, return_inverse=True)
            inv_e = inv_e.reshape(-1)
            en = np.zeros((len(uniq_e), 3), dtype=np.float64)
            np.add.at(en, inv_e, e_fn)
            en_len = np.linalg.norm(en, axis=1, keepdims=True)
            en_valid = en_len[:, 0] > 1e-12
            en_unit = en / np.maximum(en_len, 1e-12)
            self._edge_nrm_arr = en_unit
            self._edge_nrm_valid = en_valid
            self._tri_edge_idx = inv_e.reshape(3, m).T
            self.edge_normals = {
                (int(u), int(v)): en_unit[idx]
                for idx, (u, v) in enumerate(uniq_e.tolist())
            }
            self.bvh = BVHTree.FromPolygons(self.v.tolist(), self.t.tolist(), all_triangles=True)
        else:
            self.bvh = None
        self.bmin = self.v.min(axis=0) if len(self.v) else np.zeros(3, dtype=np.float64)
        self.bmax = self.v.max(axis=0) if len(self.v) else np.zeros(3, dtype=np.float64)

    def query(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (signed clearance mm (N,), nearest body point (N,3), Baerentzen-Aanaes pseudonormal (N,3))."""
        pts = np.asarray(pts, dtype=np.float64)
        n = len(pts)
        if n == 0 or len(self.t) == 0 or self.bvh is None:
            return (
                np.full(n, np.nan, dtype=np.float64),
                np.full((n, 3), np.nan, dtype=np.float64),
                np.full((n, 3), np.nan, dtype=np.float64),
            )
        loc = np.zeros((n, 3), dtype=np.float64)
        hit_nrm = np.zeros((n, 3), dtype=np.float64)
        fidx = np.zeros(n, dtype=np.int64)
        ok = np.zeros(n, dtype=bool)
        pts_finite = np.all(np.isfinite(pts), axis=1)
        find = self.bvh.find_nearest
        for i in range(n):
            if not pts_finite[i]:
                continue
            hit = find(Vector(pts[i]))
            if hit[0] is not None:
                loc[i] = hit[0]
                hit_nrm[i] = hit[1]
                fidx[i] = hit[2]
                ok[i] = True
        tri = self.t[fidx]
        a, b, c = self.v[tri[:, 0]], self.v[tri[:, 1]], self.v[tri[:, 2]]
        v0, v1, v2 = b - a, c - a, loc - a
        d00 = np.einsum("ij,ij->i", v0, v0)
        d01 = np.einsum("ij,ij->i", v0, v1)
        d11 = np.einsum("ij,ij->i", v1, v1)
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        wb = (d11 * d20 - d01 * d21) / den
        wc = (d00 * d21 - d01 * d20) / den
        wa = 1.0 - wb - wc
        # Clamp barycentrics to [0, 1] and renormalize
        wa = np.clip(wa, 0.0, 1.0)
        wb = np.clip(wb, 0.0, 1.0)
        wc = np.clip(wc, 0.0, 1.0)
        wsum = np.maximum(wa + wb + wc, 1e-12)
        wa /= wsum
        wb /= wsum
        wc /= wsum

        # Exact Baerentzen-Aanaes pseudonormal selection (face interior -> edge -> vertex)
        eps = 1e-4
        za = wa <= eps
        zb = wb <= eps
        zc = wc <= eps
        n_zero = za.astype(np.int32) + zb.astype(np.int32) + zc.astype(np.int32)

        hit_nrm_len = np.linalg.norm(hit_nrm, axis=1, keepdims=True)
        face_nrm = np.where(hit_nrm_len > 1e-12, hit_nrm / np.maximum(hit_nrm_len, 1e-12), self.fn[fidx])
        nrm = face_nrm.copy()

        # Exactly one barycentric weight <= eps -> closest point lies on the opposite edge
        on_edge = n_zero == 1
        if np.any(on_edge):
            # wc <= eps -> edge (v0, v1) [slot 0]; wa <= eps -> edge (v1, v2) [slot 1]; wb <= eps -> edge (v2, v0) [slot 2]
            edge_slot = np.where(zc, 0, np.where(za, 1, 2))
            e_idx = self._tri_edge_idx[fidx[on_edge], edge_slot[on_edge]]
            e_nrm = self._edge_nrm_arr[e_idx]
            e_ok = self._edge_nrm_valid[e_idx]
            nrm[on_edge] = np.where(e_ok[:, None], e_nrm, face_nrm[on_edge])

        # Two (or more) weights <= eps -> closest point lies on the vertex with largest weight
        on_vert = n_zero >= 2
        if np.any(on_vert):
            best_corner = np.argmax(np.stack([wa[on_vert], wb[on_vert], wc[on_vert]], axis=1), axis=1)
            v_idx = tri[on_vert, best_corner]
            v_nrm = self.vn[v_idx]
            v_ok = np.linalg.norm(v_nrm, axis=1) > 1e-12
            nrm[on_vert] = np.where(v_ok[:, None], v_nrm, face_nrm[on_vert])

        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        diff = pts - loc
        dist = np.linalg.norm(diff, axis=1)
        sign = np.where(np.einsum("ij,ij->i", diff, nrm) >= 0.0, 1.0, -1.0)
        clear = np.where(ok, sign * dist * 1000.0, np.nan)
        return clear, loc, nrm


# ---------------------------------------------------------------------------
# Anatomical landmarks (armature bones -> landmarks JSON -> height fractions)
# ---------------------------------------------------------------------------
_BONE_CANDIDATES = {
    "neck": ["neck_01", "neck", "Neck", "mixamorig:Neck", "DEF-spine.004", "spine.004"],
    "head": ["head", "Head", "mixamorig:Head", "DEF-spine.006", "spine.006"],
    "clavicle_l": ["clavicle_l", "LeftShoulder", "mixamorig:LeftShoulder", "DEF-shoulder.L", "shoulder.L"],
    "clavicle_r": ["clavicle_r", "RightShoulder", "mixamorig:RightShoulder", "DEF-shoulder.R", "shoulder.R"],
    "upperarm_l": ["upperarm_l", "LeftArm", "mixamorig:LeftArm", "DEF-upper_arm.L", "upper_arm.L"],
    "upperarm_r": ["upperarm_r", "RightArm", "mixamorig:RightArm", "DEF-upper_arm.R", "upper_arm.R"],
    "lowerarm_l": ["lowerarm_l", "LeftForeArm", "mixamorig:LeftForeArm", "DEF-forearm.L", "forearm.L"],
    "lowerarm_r": ["lowerarm_r", "RightForeArm", "mixamorig:RightForeArm", "DEF-forearm.R", "forearm.R"],
    "hand_l": ["hand_l", "LeftHand", "mixamorig:LeftHand", "DEF-hand.L", "hand.L"],
    "hand_r": ["hand_r", "RightHand", "mixamorig:RightHand", "DEF-hand.R", "hand.R"],
    "spine_05": ["spine_05", "Spine2", "mixamorig:Spine2", "DEF-spine.003", "spine.003"],
    "spine_04": ["spine_04", "spine_03_upper"],
    "spine_03": ["spine_03", "Spine1", "mixamorig:Spine1", "DEF-spine.002", "spine.002"],
    "spine_02": ["spine_02", "Spine", "mixamorig:Spine", "DEF-spine.001", "spine.001"],
    "pelvis": ["pelvis", "Hips", "mixamorig:Hips", "DEF-spine", "spine"],
    "calf_l": ["calf_l", "LeftLeg", "mixamorig:LeftLeg", "DEF-shin.L", "shin.L"],
}

# Height fractions measured on the UE5 MetaHuman female base (168.8 cm) A-pose.
_FRACTIONS = {
    "neck_z": 0.853, "head_z": 0.909, "clav_z": 0.826, "sh_x": 0.086, "sh_z": 0.815,
    "elbow_x": 0.175, "elbow_z": 0.697, "hand_x": 0.251, "hand_z": 0.607,
    "spine05_z": 0.776, "spine04_z": 0.719, "spine03_z": 0.676, "spine02_z": 0.632,
    "pelvis_z": 0.563, "knee_z": 0.300,
}


def compute_landmarks(
    body_v: np.ndarray,
    armature_obj: bpy.types.Object | None = None,
    landmarks_json: dict | None = None,
    to_can: np.ndarray | None = None,
) -> dict[str, Any]:
    body_v = np.asarray(body_v, dtype=np.float64)
    body_v = body_v[np.all(np.isfinite(body_v), axis=1)]
    if len(body_v) == 0:
        body_v = np.zeros((1, 3), dtype=np.float64)
    tc = np.eye(3, dtype=np.float64) if to_can is None else np.asarray(to_can, dtype=np.float64)
    bmin, bmax = body_v.min(axis=0), body_v.max(axis=0)
    height = float(bmax[2] - bmin[2])
    zf = lambda f: float(bmin[2] + f * height)  # noqa: E731
    lm: dict[str, Any] = {
        "source": "height_fractions",
        "body_height_m": round(height, 4),
        "min_z": float(bmin[2]),
        "neck_z": zf(_FRACTIONS["neck_z"]),
        "head_z": zf(_FRACTIONS["head_z"]),
        "clav_z": zf(_FRACTIONS["clav_z"]),
        "sh_x": _FRACTIONS["sh_x"] * height,
        "spine05_z": zf(_FRACTIONS["spine05_z"]),
        "spine04_z": zf(_FRACTIONS["spine04_z"]),
        "spine03_z": zf(_FRACTIONS["spine03_z"]),
        "spine02_z": zf(_FRACTIONS["spine02_z"]),
        "pelvis_z": zf(_FRACTIONS["pelvis_z"]),
        "knee_z": zf(_FRACTIONS["knee_z"]),
    }
    cx = float(np.median(body_v[:, 0]))
    cy = float(np.median(body_v[:, 1]))
    arm_l = [
        [cx + _FRACTIONS["sh_x"] * height, cy, zf(_FRACTIONS["sh_z"])],
        [cx + _FRACTIONS["elbow_x"] * height, cy, zf(_FRACTIONS["elbow_z"])],
        [cx + _FRACTIONS["hand_x"] * height, cy, zf(_FRACTIONS["hand_z"])],
    ]
    lm["arm_l"] = arm_l
    lm["arm_r"] = [[2 * cx - p[0], p[1], p[2]] for p in arm_l]
    lm["center_x"] = cx

    bones: dict[str, np.ndarray] = {}
    if armature_obj is not None and armature_obj.type == "ARMATURE":
        deps = None
        try:
            deps = bpy.context.evaluated_depsgraph_get()
        except Exception:
            deps = None
        eo = armature_obj.evaluated_get(deps) if deps is not None else armature_obj
        mw = eo.matrix_world if eo is not None else armature_obj.matrix_world
        pose = getattr(eo, "pose", None) if eo is not None else getattr(armature_obj, "pose", None)
        pbones = getattr(pose, "bones", None) if pose is not None else None
        data_bones = {b.name: b for b in armature_obj.data.bones} if getattr(armature_obj, "data", None) else {}
        for key, cands in _BONE_CANDIDATES.items():
            for c in cands:
                if pbones is not None and c in pbones:
                    pos = tc @ np.array(mw @ pbones[c].head, dtype=np.float64)
                    if np.all(np.isfinite(pos)):
                        bones[key] = pos
                    break
                if c in data_bones:
                    pos = tc @ np.array(mw @ data_bones[c].head_local, dtype=np.float64)
                    if np.all(np.isfinite(pos)):
                        bones[key] = pos
                    break
        if bones:
            lm["source"] = "armature"
    elif landmarks_json and "bones_cm" in landmarks_json:
        bc = landmarks_json["bones_cm"]
        for key, cands in _BONE_CANDIDATES.items():
            for c in cands:
                if c in bc:
                    b = bc[c]
                    # UE left-handed cm (x, y, z) maps to Blender right-handed meters (x, -y, z) * 0.01
                    pos = tc @ (np.array([b["x"], -b["y"], b["z"]], dtype=np.float64) * 0.01)
                    if np.all(np.isfinite(pos)):
                        bones[key] = pos
                    break
        if bones:
            lm["source"] = "landmarks_json"

    if "neck" in bones:
        lm["neck_z"] = float(bones["neck"][2])
    if "head" in bones:
        lm["head_z"] = float(bones["head"][2])
    if "clavicle_l" in bones:
        lm["clav_z"] = float(bones["clavicle_l"][2])
    if "upperarm_l" in bones:
        lm["sh_x"] = float(abs(bones["upperarm_l"][0] - cx))
    for key, lk in (("spine_05", "spine05_z"), ("spine_04", "spine04_z"), ("spine_03", "spine03_z"), ("spine_02", "spine02_z"), ("pelvis", "pelvis_z")):
        if key in bones:
            lm[lk] = float(bones[key][2])
    if "calf_l" in bones:
        lm["knee_z"] = float(bones["calf_l"][2])
    if "spine_04" not in bones and "spine_03" in bones and "spine_05" in bones:
        lm["spine04_z"] = 0.5 * (lm["spine03_z"] + lm["spine05_z"])
    for side in ("l", "r"):
        keys = (f"upperarm_{side}", f"lowerarm_{side}", f"hand_{side}")
        if all(k in bones for k in keys):
            lm[f"arm_{side}"] = [bones[k].tolist() for k in keys]

    # Torso mid-depth (front/back split) table per 2.5 cm height bin
    torso = body_v[np.abs(body_v[:, 0] - cx) < 0.6 * lm["sh_x"]]
    if math.isfinite(float(bmin[2])) and math.isfinite(float(bmax[2])) and float(bmax[2] - bmin[2]) < 1e4:
        bins = np.arange(float(bmin[2]), float(bmax[2]) + 0.025, 0.025)
    else:
        bins = np.array([0.0], dtype=np.float64)
    mids = []
    for z0 in bins:
        sl = torso[(torso[:, 2] >= z0) & (torso[:, 2] < z0 + 0.025)]
        mids.append(0.5 * (sl[:, 1].min() + sl[:, 1].max()) if len(sl) > 8 else np.nan)
    mids = np.array(mids, dtype=np.float64)
    good = np.isfinite(mids)
    if good.any():
        mids = np.interp(np.arange(len(mids)), np.flatnonzero(good), mids[good])
    else:
        mids = np.full(len(bins), cy, dtype=np.float64)
    lm["_mid_y_bins_z0"] = bins
    lm["_mid_y_vals"] = mids
    return lm


def _mid_y(lm: dict[str, Any], z: np.ndarray) -> np.ndarray:
    return np.interp(z, lm["_mid_y_bins_z0"] + 0.0125, lm["_mid_y_vals"])


def _dist_to_polyline(pts: np.ndarray, poly: list[list[float]]) -> np.ndarray:
    best = np.full(len(pts), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        a = np.asarray(a)
        b = np.asarray(b)
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return best


# ---------------------------------------------------------------------------
# Zone classification
# ---------------------------------------------------------------------------
def classify_rims(gv: np.ndarray, loops: list[np.ndarray], lm: dict[str, Any]) -> list[dict[str, Any]]:
    rims = []
    cx = lm["center_x"]
    hem_split_z = max(lm["pelvis_z"], lm["knee_z"] + 0.05)
    for lp in loops:
        p = gv[lp]
        c = p.mean(axis=0)
        zr = float(p[:, 2].max() - p[:, 2].min())
        if p[:, 2].max() >= lm["clav_z"] - 0.06 and abs(c[0] - cx) < 0.75 * lm["sh_x"]:
            min_z = float(p[:, 2].min())
            # Front-open coat / robe / cape: a single continuous boundary loop runs from collar down to bottom hem.
            # Split the bottom-most Z band into a dedicated "hem" rim so skirt gravity & neckline plunge stay accurate.
            if min_z < hem_split_z:
                hem_band = max(0.06, min(0.12, 0.05 * lm["body_height_m"]))
                hem_cut = min(hem_split_z, min_z + hem_band, lm["clav_z"] - 0.10)
                is_hem = p[:, 2] <= hem_cut
                hem_lp = lp[is_hem]
                rem_lp = lp[~is_hem]
                if len(hem_lp) > 0 and len(rem_lp) > 0:
                    pr = gv[rem_lp]
                    ph = gv[hem_lp]
                    rims.append({
                        "label": "collar",
                        "verts": rem_lp,
                        "centroid": pr.mean(axis=0),
                        "z_range_m": float(pr[:, 2].max() - pr[:, 2].min()),
                    })
                    rims.append({
                        "label": "hem",
                        "verts": hem_lp,
                        "centroid": ph.mean(axis=0),
                        "z_range_m": float(ph[:, 2].max() - ph[:, 2].min()),
                    })
                    continue
            label = "collar"
        elif abs(c[0] - cx) > lm["sh_x"] and c[2] > lm["pelvis_z"] - 0.10:
            label = "left_cuff" if c[0] > cx else "right_cuff"
        elif c[2] < lm["knee_z"] + 0.05:
            label = "hem"
        else:
            label = "other"
        rims.append({"label": label, "verts": lp, "centroid": c, "z_range_m": zr})
    return rims


def classify_zones(
    gv: np.ndarray, body_nrm: np.ndarray, lm: dict[str, Any], rims: list[dict[str, Any]]
) -> np.ndarray:
    n = len(gv)
    zones = np.array(["waist_hips"] * n, dtype=object)
    x, y, z = gv[:, 0], gv[:, 1], gv[:, 2]
    cx = lm["center_x"]
    ax = np.abs(x - cx)
    sh_x = lm["sh_x"]
    clav_z, neck_z = lm["clav_z"], lm["neck_z"]
    bust_top = lm["spine04_z"] + 0.05
    front = y < _mid_y(lm, z)

    d_arm = np.minimum(_dist_to_polyline(gv, lm["arm_l"]), _dist_to_polyline(gv, lm["arm_r"]))
    sleeve = (ax > sh_x + 0.015) & (d_arm < 0.12) & (z > lm["pelvis_z"] - 0.05)

    upper = z >= clav_z - 0.05
    shoulder = upper & (z <= neck_z + 0.06) & (ax <= sh_x + 0.03) & (body_nrm[:, 2] >= 0.30) & (ax >= 0.30 * sh_x)

    zones[(z < lm["pelvis_z"] - 0.10)] = "skirt_drape"
    wh = (z >= lm["pelvis_z"] - 0.10) & (z < lm["spine02_z"])
    zones[wh] = "waist_hips"
    zones[front & (z >= lm["spine02_z"]) & (z < lm["spine03_z"])] = "underbust"
    zones[~front & (z >= lm["spine02_z"]) & (z < lm["spine03_z"])] = "waist_hips"
    zones[front & (z >= lm["spine03_z"]) & (z < bust_top)] = "bust"
    zones[front & (z >= bust_top)] = "upper_chest"
    zones[~front & (z >= lm["spine03_z"])] = "upper_back"
    zones[shoulder] = "shoulders"
    # Lateral armpit/side-seam band bridges the arm<->torso gap by construction: ease, not gravity support
    underarm = np.isin(zones, ("upper_chest", "upper_back", "bust")) & (ax > 0.80 * sh_x) & (z < clav_z - 0.02)
    zones[underarm] = "underarm_side"
    zones[z > neck_z + 0.06] = "head_neck_other"
    zones[sleeve] = "sleeves"

    # Collar rim band = collar-loop boundary verts at/above the clavicles + a 15 mm band inward.
    for r in rims:
        if r["label"] != "collar":
            continue
        lp = r["verts"]
        ring = lp[gv[lp, 2] >= clav_z - 0.06]
        plunge = lp[(gv[lp, 2] < clav_z - 0.06) & (gv[lp, 2] >= lm["pelvis_z"])]
        if len(plunge):
            zones[plunge] = "neckline_plunge"
        if len(ring):
            rp = gv[ring][:: max(1, len(ring) // 400)]  # cap ring samples so HP meshes stay cheap
            near = np.zeros(n, dtype=bool)
            cand = np.flatnonzero((z >= clav_z - 0.08) & (ax < sh_x))
            if len(cand):
                for chunk in np.array_split(cand, max(1, len(cand) // 4000 + 1)):
                    d = np.min(np.linalg.norm(gv[chunk][:, None, :] - rp[None, :, :], axis=2), axis=1)
                    near[chunk[d <= 0.015]] = True
            zones[near & ~sleeve] = "collar_rim"
            zones[ring] = "collar_rim"
    return zones


def _q(arr: np.ndarray, p: float) -> float:
    return float(np.percentile(arr, p)) if len(arr) else float("nan")


def _r(x: float, nd: int = 2) -> float | None:
    return None if (x is None or not np.isfinite(x)) else round(float(x), nd)


def _stats(arr: np.ndarray) -> dict[str, Any]:
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "min_mm": _r(arr.min()),
        "p10_mm": _r(_q(arr, 10)),
        "p50_mm": _r(_q(arr, 50)),
        "p90_mm": _r(_q(arr, 90)),
        "p95_mm": _r(_q(arr, 95)),
        "max_mm": _r(arr.max()),
    }


# ---------------------------------------------------------------------------
# Skirt gravity sanity
# ---------------------------------------------------------------------------
def skirt_gravity_metrics(gv: np.ndarray, gn: np.ndarray, zones: np.ndarray, lm: dict[str, Any], rims) -> dict[str, Any]:
    sk = zones == "skirt_drape"
    out: dict[str, Any] = {"evaluated": bool(sk.sum() > 50)}
    if not out["evaluated"]:
        return out
    axis = np.array([lm["center_x"], float(np.median(gv[sk, 1]))])
    p = gv[sk]
    r = np.linalg.norm(p[:, :2] - axis, axis=1)
    z_top = lm["pelvis_z"] - 0.10
    edges = np.arange(z_top, p[:, 2].min() - 0.05, -0.05)
    prof = []
    for z0 in edges:
        m = (p[:, 2] <= z0) & (p[:, 2] > z0 - 0.05)
        if m.sum() >= 12:
            prof.append((float(z0 - 0.025), float(np.percentile(r[m], 90))))
    out["radial_profile_p90_m"] = [[round(a, 3), round(b, 4)] for a, b in prof]
    max_flare_deg = 0.0
    non_mono_mm = 0.0
    lampshade_deg = 0.0
    for i in range(1, len(prof)):
        dz = prof[i - 1][0] - prof[i][0]
        dr = prof[i][1] - prof[i - 1][1]
        ang = math.degrees(math.atan2(dr, dz))
        max_flare_deg = max(max_flare_deg, ang)
        if i <= 3:
            lampshade_deg = max(lampshade_deg, ang)
        non_mono_mm = max(non_mono_mm, -dr * 1000.0)
    out["max_flare_angle_deg"] = round(max_flare_deg, 1)
    out["upper_skirt_flare_angle_deg"] = round(lampshade_deg, 1)
    out["max_inward_pinch_mm"] = round(non_mono_mm, 1)
    hem = [rr for rr in rims if rr["label"] == "hem"]
    if hem:
        hv = np.concatenate([h["verts"] for h in hem])
        if len(hv):
            out["hem_upward_normal_fraction"] = round(float(np.mean(gn[hv, 2] > 0.55)), 4)
            out["hem_z_range_m"] = round(float(gv[hv, 2].max() - gv[hv, 2].min()), 4)
    return out


# ---------------------------------------------------------------------------
# Main entry: run optics on (garment objects, body objects)
# ---------------------------------------------------------------------------
def collect_body_meshes(objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    meshes = [o for o in objs if o.type == "MESH" and not EXCLUDE_BODY_PAT.search(o.name)]
    return meshes or [o for o in objs if o.type == "MESH"]


def run_garment_fit_optics(
    garment_objs: list[bpy.types.Object],
    body_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None = None,
    landmarks_json: dict | None = None,
    style: str = "fitted",
    out_dir: Path | None = None,
    render_strip: bool = True,
    max_samples: int = 160000,
    title: str = "",
    front_axis: str = "-Y",
) -> dict[str, Any]:
    style = style if style in GARMENT_STYLE_PRESETS else "fitted"
    preset = GARMENT_STYLE_PRESETS[style]
    active_support = tuple(z for z in SUPPORT_ZONES if z in preset)
    front_axis_norm = (front_axis or "-Y").upper()
    to_can = _yaw_mat(-BASE_YAW.get(front_axis_norm, 0.0))
    from_can = to_can.T

    gv0, gt0, bad_gv = _world_mesh_arrays_checked(garment_objs)
    bv0, bt0, bad_bv = _world_mesh_arrays_checked(collect_body_meshes(body_objs))
    report: dict[str, Any] = {"garment_style": style, "front_axis": front_axis_norm, "flags": [], "warnings": []}
    if bad_gv > 0 or bad_bv > 0:
        report["flags"].append(
            f"GARMENT_FIT_NON_FINITE_VERTICES (stripped {bad_gv} garment / {bad_bv} body NaN/Inf vertices)"
        )
    if len(gv0) == 0 or len(bv0) == 0 or len(bt0) == 0:
        report["flags"].append("GARMENT_FIT_EMPTY_INPUT (garment or reference body has 0 vertices or body has 0 triangles)")
        report["status"] = "FAIL"
        return report

    gv0_can = gv0 @ to_can.T
    bv0_can = bv0 @ to_can.T
    gv, gt, _ = weld(gv0_can, gt0)
    if len(gv) == 0:
        report["flags"].append("GARMENT_FIT_EMPTY_INPUT (garment has 0 finite vertices after welding)")
        report["status"] = "FAIL"
        return report
    gn = vertex_normals(gv, gt)
    body = BodyField(bv0_can, bt0)
    if len(body.v) == 0 or len(body.t) == 0:
        report["flags"].append("GARMENT_FIT_EMPTY_INPUT (reference body has 0 non-degenerate triangles after welding)")
        report["status"] = "FAIL"
        return report
    lm = compute_landmarks(body.v, armature_obj, landmarks_json, to_can=to_can)
    report["landmark_source"] = lm["source"]
    report["landmarks_m"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in lm.items() if not k.startswith("_") and k not in ("arm_l", "arm_r")}
    report["garment_vertex_count"] = int(len(gv))
    report["body_vertex_count"] = int(len(body.v))

    # Alignment sanity: garment must share the body's metric space before any clearance means anything
    g_min, g_max = gv.min(axis=0), gv.max(axis=0)
    dx = float(0.5 * (g_min[0] + g_max[0]) - lm["center_x"])
    overlap_z = float(min(g_max[2], body.bmax[2]) - max(g_min[2], body.bmin[2]))
    report["alignment"] = {"garment_center_dx_m": round(dx, 4), "z_overlap_m": round(overlap_z, 4)}

    sample_idx = np.arange(len(gv))
    if len(gv) > max_samples:
        sample_idx = np.unique(np.concatenate([np.linspace(0, len(gv) - 1, max_samples).astype(np.int64)]))
    loops = boundary_loops(gt, len(gv))
    rims = classify_rims(gv, loops, lm)
    rim_vert_idx = np.unique(np.concatenate([r["verts"] for r in rims])) if rims else np.zeros(0, dtype=np.int64)
    query_idx = np.unique(np.concatenate([sample_idx, rim_vert_idx]))

    clear = np.full(len(gv), np.nan)
    near = np.zeros_like(gv)
    bnrm = np.zeros_like(gv)
    c_q, n_q, bn_q = body.query(gv[query_idx])
    clear[query_idx] = c_q
    near[query_idx] = n_q
    bnrm[query_idx] = bn_q
    have = np.isfinite(clear)

    zones = classify_zones(gv, bnrm, lm, rims)
    zones[~have] = "unsampled"

    far_frac = float(np.mean(np.abs(clear[have]) > 150.0)) if have.any() else 1.0
    non_drape = have & ~np.isin(zones, DRAPE_ZONES)
    far_frac_eval = float(np.mean(np.abs(clear[non_drape]) > 150.0)) if non_drape.any() else far_frac
    report["alignment"]["fraction_verts_beyond_150mm"] = round(far_frac, 4)

    far_fail = far_frac_eval > 0.35
    if far_fail and style in ("cape", "robe") and abs(dx) <= 0.05:
        sup_mask = have & np.isin(zones, active_support)
        if (
            int(sup_mask.sum()) >= 3
            and float(np.median(np.abs(clear[sup_mask]))) <= 50.0
            and float(np.mean(np.abs(clear[sup_mask]) > 150.0)) <= 0.35
        ):
            far_fail = False

    misaligned = abs(dx) > 0.05 or overlap_z < 0.30 * (g_max[2] - g_min[2]) or far_fail
    report["aligned"] = not misaligned
    if misaligned:
        report["flags"].append(
            f"GARMENT_BODY_MISALIGNED (center dX {dx * 1000:+.0f} mm, Z overlap {overlap_z:.2f} m, "
            f"{far_frac * 100:.0f}% verts > 150 mm from body; garment and --ref-body must share bind space)"
        )

    allc = clear[have]
    report["global"] = _stats(allc)
    poke_mask = have & (clear < 0.0)
    deep_mask = have & (clear < POKE_FAIL_DEPTH_MM)
    poke_frac = float(poke_mask.sum()) / max(1, int(have.sum()))
    report["global"]["poke_vert_count"] = int(poke_mask.sum())
    report["global"]["poke_vert_fraction"] = round(poke_frac, 5)
    report["global"]["deep_poke_vert_count"] = int(deep_mask.sum())

    # Zone metrics
    zone_rows: dict[str, Any] = {}
    over_bound = np.zeros(len(gv), dtype=bool)
    is_support = np.isin(zones, active_support)
    for zname in ALL_ZONES:
        m = have & (zones == zname)
        st = _stats(clear[m])
        st["kind"] = (
            "support" if zname in active_support
            else ("report_only" if zname in SUPPORT_ZONES else ("ease" if zname in EASE_ZONES else ("drape" if zname in DRAPE_ZONES else "report_only")))
        )
        rule = preset.get(zname)
        st["poke_vert_count"] = int((m & (clear < 0)).sum())
        if rule and st["n"] > 0:
            metric, bound, sev = rule
            val = st.get(f"{metric}_mm")
            st["bound"] = {"metric": metric, "max_mm": bound, "severity": sev}
            hov = m & (clear > bound)
            if zname in active_support:
                over_bound |= hov
            st["over_bound_vert_count"] = int(hov.sum())
            if val is None or not math.isfinite(val):
                st["status"] = "UNKNOWN"
            elif val <= bound:
                st["status"] = "PASS"
            else:
                st["status"] = sev
                token = FLAG_TOKEN_FOR_ZONE.get(zname, f"GARMENT_{zname.upper()}_BOUND")
                msg = f"{token} ({zname} {metric} {val:.1f} mm > {bound:.1f} mm; {int(hov.sum())} verts over bound)"
                (report["flags"] if sev == "FAIL" else report["warnings"]).append(msg)
        zone_rows[zname] = st
    report["zones"] = zone_rows

    # Rim loops (direct 3D measurement on the open boundary — no 2 px erosion blind spot)
    rim_rows = []
    for r in rims:
        lp = r["verts"]
        raw_vals = clear[lp]
        fin_mask = np.isfinite(raw_vals)
        vals = raw_vals[fin_mask]
        c_world = from_can @ np.asarray(r["centroid"], dtype=np.float64)
        row = {"label": r["label"], "vert_count": int(len(lp)), "centroid_m": [round(float(c), 4) for c in c_world], **_stats(vals)}
        if len(vals):
            fin_lp = lp[fin_mask]
            w = fin_lp[int(np.argmax(vals))]
            w_world = from_can @ gv[w]
            row["worst_gap_location_m"] = [round(float(c), 4) for c in w_world]
        if r["label"] == "collar":
            ring = lp[gv[lp, 2] >= lm["clav_z"] - 0.06]
            rv = clear[ring]
            rv = rv[np.isfinite(rv)]
            row["support_ring_vert_count"] = int(len(rv))
            row["support_ring_p95_mm"] = _r(_q(rv, 95)) if len(rv) else None
            row["support_ring_p50_mm"] = _r(_q(rv, 50)) if len(rv) else None
        rim_rows.append(row)
    report["rims"] = rim_rows

    zr = report["zones"]
    report["collar_rim_p95_mm"] = zr.get("collar_rim", {}).get("p95_mm")
    report["shoulders_p90_mm"] = zr.get("shoulders", {}).get("p90_mm")
    report["upper_chest_p90_mm"] = zr.get("upper_chest", {}).get("p90_mm")
    report["upper_back_p90_mm"] = zr.get("upper_back", {}).get("p90_mm")
    report["hovering_support_vert_count"] = int((have & over_bound).sum())
    sup_vals = np.where(have & is_support, clear, -np.inf)
    if np.isfinite(sup_vals).any() and sup_vals.max() > -np.inf:
        wi = int(np.argmax(sup_vals))
        report["worst_floating_world_location_m"] = [round(float(c), 4) for c in (from_can @ gv[wi])]
        report["worst_floating_clearance_mm"] = _r(clear[wi])
        report["worst_floating_zone"] = str(zones[wi])
    if poke_mask.any():
        pi = int(np.argmin(np.where(have, clear, np.inf)))
        report["worst_poke_world_location_m"] = [round(float(c), 4) for c in (from_can @ gv[pi])]
        report["worst_poke_clearance_mm"] = _r(clear[pi])
        report["worst_poke_zone"] = str(zones[pi])

    if "collar_rim" in preset and not zr.get("collar_rim", {}).get("n"):
        report["warnings"].append("GARMENT_COLLAR_RIM_NOT_FOUND (no open neckline loop at clavicle height; collar hover unverifiable)")

    # Poke-through rules (two-sided: penetration FAIL + contact-too-tight WARN)
    gmin = report["global"].get("min_mm")
    if poke_frac > POKE_FAIL_FRACTION or int(deep_mask.sum()) >= 3:
        gmin_txt = f"{gmin:.1f} mm" if (gmin is not None and math.isfinite(gmin)) else "N/A"
        report["flags"].append(
            f"GARMENT_BODY_POKE_THROUGH ({poke_mask.sum()} verts / {poke_frac * 100:.2f}% inside body; min {gmin_txt}; "
            f"{int(deep_mask.sum())} verts deeper than {abs(POKE_FAIL_DEPTH_MM):.0f} mm)"
        )
    elif gmin is not None and math.isfinite(gmin) and gmin < CONTACT_TIGHT_WARN_MM:
        report["warnings"].append(f"GARMENT_CONTACT_TOO_TIGHT (min clearance {gmin:.2f} mm < {CONTACT_TIGHT_WARN_MM:.1f} mm; UE skinning clip risk)")

    # Drape sanity: unbelted tunics/robes should bridge from the bust apex, not shrink-wrap the ribcage
    ub_rule = preset.get("underbust_min_drape_p50_mm")
    ub = zr.get("underbust", {})
    if ub_rule is not None and ub.get("n", 0) > 20 and ub.get("p50_mm") is not None and ub["p50_mm"] < ub_rule:
        report["warnings"].append(
            f"GARMENT_BUST_SHRINKWRAP_NO_DRAPE (underbust p50 {ub['p50_mm']:.1f} mm < {ub_rule:.1f} mm; fabric hugs the ribcage instead of draping from the bust apex)"
        )

    skirt = skirt_gravity_metrics(gv, gn, zones, lm, rims)
    report["skirt_gravity"] = skirt
    if skirt.get("evaluated"):
        if skirt.get("upper_skirt_flare_angle_deg", 0.0) > 60.0:
            report["warnings"].append(f"GARMENT_SKIRT_LAMPSHADE_FLARE (upper skirt flare {skirt['upper_skirt_flare_angle_deg']:.0f} deg > 60 deg; rigid horizontal ballooning)")
        if skirt.get("max_inward_pinch_mm", 0.0) > 25.0:
            report["warnings"].append(f"GARMENT_SKIRT_NON_MONOTONIC_FLARE (radius pinches inward {skirt['max_inward_pinch_mm']:.0f} mm going down)")
        if skirt.get("hem_upward_normal_fraction", 0.0) > 0.25:
            report["warnings"].append(f"GARMENT_HEM_CURLED_UPWARD ({skirt['hem_upward_normal_fraction'] * 100:.0f}% hem verts face up)")

    report["status"] = "FAIL" if report["flags"] else ("WARN" if report["warnings"] else "PASS")

    if render_strip and out_dir is not None:
        try:
            strip = render_garment_fit_strip(
                gv, gt, clear, near, zones, over_bound, body, lm, report, Path(out_dir),
                title=title, support_zones=active_support, to_can=to_can,
            )
            report["strip_path"] = str(strip)
        except Exception as exc:  # never let a diagnostic render kill the metrics
            report["warnings"].append(f"GARMENT_FIT_STRIP_RENDER_ERROR ({type(exc).__name__}: {exc})")
        report["status"] = "FAIL" if report["flags"] else ("WARN" if report["warnings"] else "PASS")
    return report


def summarize_for_prep(report: dict[str, Any]) -> dict[str, Any]:
    """Compact per-zone percentile block for garment_prep_report.json."""
    keep = ("min_mm", "p50_mm", "p90_mm", "p95_mm", "max_mm", "n", "poke_vert_count", "over_bound_vert_count", "status")
    return {
        "status": report.get("status"),
        "garment_style": report.get("garment_style"),
        "collar_rim_p95_mm": report.get("collar_rim_p95_mm"),
        "shoulders_p90_mm": report.get("shoulders_p90_mm"),
        "upper_chest_p90_mm": report.get("upper_chest_p90_mm"),
        "upper_back_p90_mm": report.get("upper_back_p90_mm"),
        "global": report.get("global"),
        "zones": {k: {kk: v.get(kk) for kk in keep if kk in v} for k, v in (report.get("zones") or {}).items() if v.get("n")},
        "rims": [{k: r.get(k) for k in ("label", "vert_count", "min_mm", "p50_mm", "p95_mm", "max_mm", "support_ring_p95_mm") if k in r} for r in report.get("rims", [])],
        "flags": report.get("flags"),
        "warnings": report.get("warnings"),
    }


# ---------------------------------------------------------------------------
# Diagnostic strip: Row 1 cutaway slices (pure NumPy) + Row 2 3D heatmap (Workbench)
# ---------------------------------------------------------------------------
def clearance_colors(
    clear: np.ndarray,
    zones: np.ndarray,
    over_bound: np.ndarray,
    support_zones: tuple[str, ...] = SUPPORT_ZONES,
) -> np.ndarray:
    col = np.empty((len(clear), 3), dtype=np.float32)
    fin = np.isfinite(clear)
    c = np.where(fin, clear, 1e6)
    support = np.isin(zones, support_zones)
    col[:] = COL_DRAPE
    col[c <= 30.0] = COL_EASE
    col[c <= 12.0] = COL_CONTACT
    col[(c > 30.0) & support] = COL_HOVER
    col[over_bound & support] = COL_HOVER
    col[c < 2.0] = COL_TIGHT
    col[c < 0.0] = COL_POKE
    col[~fin] = (0.5, 0.5, 0.5)
    return col


def plane_section(v: np.ndarray, t: np.ndarray, origin: np.ndarray, normal: np.ndarray, attrs: np.ndarray | None = None):
    """Vectorized triangle/plane intersection. Returns (P0 (S,3), P1 (S,3), A0 (S,k), A1 (S,k))."""
    d = (v - origin) @ normal
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    dt = d[t]
    s = np.sign(dt)
    cross = ~((s[:, 0] == s[:, 1]) & (s[:, 1] == s[:, 2]))
    tc = t[cross]
    dc = dt[cross]
    if len(tc) == 0:
        k = 0 if attrs is None else attrs.shape[1]
        z3 = np.zeros((0, 3))
        return z3, z3, np.zeros((0, k)), np.zeros((0, k))
    pts = []
    vals = []
    flags = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        di, dj = dc[:, i], dc[:, j]
        cr = di * dj < 0
        tt = np.where(cr, di / np.where(cr, di - dj, 1.0), 0.0)
        p = v[tc[:, i]] + tt[:, None] * (v[tc[:, j]] - v[tc[:, i]])
        pts.append(p)
        if attrs is not None:
            vals.append(attrs[tc[:, i]] + tt[:, None] * (attrs[tc[:, j]] - attrs[tc[:, i]]))
        flags.append(cr)
    flags = np.stack(flags, axis=1)
    pts = np.stack(pts, axis=1)
    first = np.argmax(flags, axis=1)
    second = 2 - np.argmax(flags[:, ::-1], axis=1)
    ok = flags.sum(axis=1) == 2
    rows = np.arange(len(tc))
    p0 = pts[rows, first][ok]
    p1 = pts[rows, second][ok]
    if attrs is not None:
        vals = np.stack(vals, axis=1)
        a0 = vals[rows, first][ok]
        a1 = vals[rows, second][ok]
    else:
        a0 = a1 = np.zeros((int(ok.sum()), 0))
    return p0, p1, a0, a1


def _save_png(canvas: np.ndarray, path: Path) -> None:
    h, w = canvas.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(canvas[:, :, :3], 0.0, 1.0)
    img = bpy.data.images.new("_QA_GarmentFitOut", width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "sRGB"
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.pixels.foreach_set(rgba[::-1].ravel())
    img.save()
    bpy.data.images.remove(img)


def _draw_section_panel(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    pw: int,
    ph: int,
    title: str,
    gv, gt, gattrs, body: BodyField,
    origin: np.ndarray, normal: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray,
    window: tuple[float, float, float, float] | None,
    zones: np.ndarray, over_bound: np.ndarray,
) -> None:
    panel = canvas[y0 : y0 + ph, x0 : x0 + pw]
    panel[:, :, :3] = 0.085
    bp0, bp1, _, _ = plane_section(body.v, body.t, origin, normal)
    gp0, gp1, ga0, ga1 = plane_section(gv, gt, origin, normal, gattrs)
    if len(bp0) + len(gp0) == 0:
        od.draw_text(panel, title, 8, 6, (0.90, 0.92, 0.96), scale=2)
        return
    if window is None:
        allp = np.concatenate([bp0, bp1, gp0, gp1])
        uu = (allp - origin) @ u_axis
        vv = (allp - origin) @ v_axis
        window = (float(uu.min()), float(uu.max()), float(vv.min()), float(vv.max()))
    umin, umax, vmin, vmax = window
    span_u = float(umax - umin)
    span_v = float(vmax - vmin)
    if not (math.isfinite(span_u) and math.isfinite(span_v)) or max(span_u, span_v) < 1e-4:
        od.draw_text(panel, title, 8, 6, (0.90, 0.92, 0.96), scale=2)
        return
    pad = 26
    sc = min((pw - 2 * pad) / max(span_u, 1e-6), (ph - 2 * pad - 18) / max(span_v, 1e-6))
    ucen, vcen = 0.5 * (umin + umax), 0.5 * (vmin + vmax)

    def to_px(p: np.ndarray) -> np.ndarray:
        uu = (p - origin) @ u_axis
        vv = (p - origin) @ v_axis
        return np.stack([pw * 0.5 + (uu - ucen) * sc, (ph + 18) * 0.5 - (vv - vcen) * sc], axis=-1)

    if len(bp0):
        bseg = np.stack([to_px(bp0), to_px(bp1)], axis=1)
        od.fill_even_odd(panel, bseg, COL_BODY_FILL)
        od.draw_segments(panel, bseg, np.tile(np.array(COL_BODY_EDGE, dtype=np.float32), (len(bseg), 1)), thickness=1)
    worst_hover = None
    worst_poke = None
    if len(gp0):
        gseg = np.stack([to_px(gp0), to_px(gp1)], axis=1)
        cmid = 0.5 * (ga0[:, 0] + ga1[:, 0])
        if ga0.shape[1] >= 7:
            valid_mid = np.minimum(ga0[:, 6], ga1[:, 6])
            cmid = np.where(valid_mid >= 0.999, cmid, np.nan)
        zone_mid = np.maximum(ga0[:, 1], ga1[:, 1])  # support flag (0/1) carried as attr
        over_mid = np.maximum(ga0[:, 2], ga1[:, 2]) > 0.5
        zfake = np.where(zone_mid > 0.5, "shoulders", "skirt_drape").astype(object)
        cols = clearance_colors(cmid, zfake, over_mid)
        od.draw_segments(panel, gseg, cols, thickness=2)
        finite_c = np.isfinite(cmid)
        sup = finite_c & (zone_mid > 0.5)
        if sup.any():
            k = int(np.argmax(np.where(sup, cmid, -np.inf)))
            if cmid[k] > 12.0:
                worst_hover = k
        poke = finite_c & (cmid < 0.0)
        if poke.any():
            worst_poke = int(np.argmin(np.where(poke, cmid, np.inf)))
        for k, col, tag in ((worst_hover, COL_HOVER, "+"), (worst_poke, COL_POKE, "")):
            if k is None:
                continue
            gpt = 0.5 * (gp0[k] + gp1[k])
            bpt = 0.5 * (ga0[k, 3:6] + ga1[k, 3:6])
            a = to_px(gpt[None])[0]
            b = to_px(bpt[None])[0]
            od.draw_line(panel, a, b, col, thickness=2)
            od.draw_ring(panel, a[0], a[1], 5, col, 2)
            od.draw_text_boxed(panel, f"{tag}{cmid[k]:.1f}MM", int(a[0] + 8), int(a[1] - 16), col, scale=2)
    od.draw_text(panel, title, 8, 6, (0.90, 0.92, 0.96), scale=2)
    ppm = sc / 1000.0
    bar_px = 50.0 * ppm  # 5 cm scale bar
    max_bar = float(max(1, pw - 60))
    if math.isfinite(bar_px) and bar_px >= 1.0:
        bar_draw = min(bar_px, max_bar)
        bar_lab = "5CM" if bar_px <= max_bar else f"{bar_draw / max(ppm, 1e-9) / 10.0:.1f}CM"
        od.draw_line(panel, (10, ph - 14), (10 + bar_draw, ph - 14), (0.85, 0.85, 0.85), 2)
        od.draw_text(panel, bar_lab, int(16 + bar_draw), ph - 21, (0.85, 0.85, 0.85), scale=1)


def _render_heatmap_tiles(gv, gt, gcol, body: BodyField, tile_w: int, tile_h: int, out_dir: Path, marks: list) -> list[np.ndarray]:
    scene = bpy.context.scene
    sh = scene.display.shading
    r = scene.render
    im_set = r.image_settings
    vs = scene.view_settings
    prev_engine = r.engine
    prev_hidden = {o.name: o.hide_render for o in scene.objects}
    prev_cam = scene.camera
    prev = {
        "rx": r.resolution_x,
        "ry": r.resolution_y,
        "pct": r.resolution_percentage,
        "transp": r.film_transparent,
        "use_border": r.use_border,
        "use_crop": r.use_crop_to_border,
        "use_comp": r.use_compositing,
        "use_seq": r.use_sequencer,
        "fmt": im_set.file_format,
        "cm": im_set.color_mode,
        "cd": im_set.color_depth,
        "vt": vs.view_transform,
        "look": vs.look,
        "exp": vs.exposure,
        "gamma": vs.gamma,
        "curve": vs.use_curve_mapping,
        "fp": r.filepath,
        "sh_light": sh.light,
        "sh_col": sh.color_type,
        "sh_shad": sh.show_shadows,
        "sh_cav": sh.show_cavity,
    }
    g_obj = None
    b_obj = None
    cam = None
    tmp: Path | None = None

    def make_obj(name, v, t, rgb):
        me = bpy.data.meshes.new(name)
        me.from_pydata(v.tolist(), [], t.tolist())
        me.update()
        attr = me.color_attributes.new("QA_Col", "FLOAT_COLOR", "POINT")
        lin = od.srgb_to_linear(rgb.astype(np.float64))
        rgba = np.concatenate([lin, np.ones((len(v), 1))], axis=1).astype(np.float32)
        attr.data.foreach_set("color", rgba.ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = 0
        for p in me.polygons:
            p.use_smooth = True
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)
        return ob

    try:
        for o in scene.objects:
            o.hide_render = True

        g_obj = make_obj("_QA_FitGarment", gv, gt, gcol)
        b_obj = make_obj("_QA_FitBody", body.v, body.t, np.tile(np.array([[0.46, 0.45, 0.44]]), (len(body.v), 1)))
        cam_data = bpy.data.cameras.new("_QA_FitCam")
        cam_data.type = "ORTHO"
        cam = bpy.data.objects.new("_QA_FitCam", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam

        r.engine = "BLENDER_WORKBENCH"
        sh.light = "STUDIO"
        sh.color_type = "VERTEX"
        sh.show_shadows = False
        sh.show_cavity = False
        r.resolution_x = tile_w
        r.resolution_y = tile_h
        r.resolution_percentage = 100
        r.film_transparent = True
        r.use_border = False
        r.use_crop_to_border = False
        r.use_compositing = False
        r.use_sequencer = False
        im_set.file_format = "PNG"
        im_set.color_mode = "RGBA"
        im_set.color_depth = "8"
        vs.view_transform = "Standard"
        vs.look = "None"
        vs.exposure = 0.0
        vs.gamma = 1.0
        vs.use_curve_mapping = False

        allv = np.concatenate([gv, body.v[body.v[:, 2] >= gv[:, 2].min() - 0.05]])
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        c = 0.5 * (lo + hi)
        ext = hi - lo
        cam_dist = max(5.0, float(np.linalg.norm(ext)) * 2.0)
        views = [
            ("FRONT", np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            ("LEFT SIDE", np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            ("BACK", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            ("OVERHEAD", np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        ]
        tiles = []
        tmp = out_dir / "_fit_tiles_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        for idx, (label, back_dir, up) in enumerate(views):
            if label == "OVERHEAD":
                span = max(ext[0] * tile_h / tile_w, ext[1]) * 1.10
            else:
                horiz = ext[0] if label != "LEFT SIDE" else ext[1]
                span = max(ext[2], horiz * tile_h / tile_w) * 1.06
            span = max(float(span), 1e-3)
            cam_data.ortho_scale = span
            cam_data.clip_start = 0.01
            cam_data.clip_end = cam_dist * 4.0
            cam_pos = c + back_dir * cam_dist
            cam.location = Vector(cam_pos)
            if label == "OVERHEAD":
                # Identity rotation = camera looks straight down -Z with +Y (garment back) at the top of the frame
                cam.rotation_euler = (0.0, 0.0, 0.0)
            else:
                cam.rotation_euler = Vector(-back_dir).to_track_quat("-Z", "Y").to_euler()
            fp = tmp / f"heat_{idx}.png"
            r.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(str(fp), check_existing=False)
            try:
                raw = np.empty(tile_w * tile_h * 4, dtype=np.float32)
                img.pixels.foreach_get(raw)
                is_f = bool(img.is_float)
            finally:
                bpy.data.images.remove(img)
            try:
                fp.unlink()
            except OSError:
                pass
            rgba = raw.reshape(tile_h, tile_w, 4)[::-1].copy()
            rgb = od.linear_to_srgb(rgba[:, :, :3]) if is_f else np.clip(rgba[:, :, :3], 0, 1)
            a = rgba[:, :, 3:4]
            bg = np.linspace(0.17, 0.10, tile_h, dtype=np.float32)[:, None, None]
            tile = rgb * a + bg * (1.0 - a)
            # Project worst markers (orthographic): right = up x back
            right = np.cross(up, back_dir) if label != "OVERHEAD" else np.array([1.0, 0.0, 0.0])
            cam_up = up if label != "OVERHEAD" else np.array([0.0, 1.0, 0.0])
            for pt, col in marks:
                rel = np.asarray(pt, dtype=np.float64) - c
                px = tile_w * 0.5 + (rel @ right) / span * max(tile_w, tile_h)
                py = tile_h * 0.5 - (rel @ cam_up) / span * max(tile_w, tile_h)
                if math.isfinite(px) and math.isfinite(py):
                    od.draw_ring(tile, px, py, 9, col, 3)
            od.draw_text(tile, label, 10, 8, (0.88, 0.91, 0.96), scale=2)
            tiles.append(tile.astype(np.float32))
        return tiles
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        for ob in (g_obj, b_obj, cam):
            if ob is None:
                continue
            data = ob.data
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except ReferenceError:
                pass
            if isinstance(data, bpy.types.Mesh):
                try:
                    bpy.data.meshes.remove(data)
                except ReferenceError:
                    pass
            elif isinstance(data, bpy.types.Camera):
                try:
                    bpy.data.cameras.remove(data)
                except ReferenceError:
                    pass
        for o in scene.objects:
            if o.name in prev_hidden:
                o.hide_render = prev_hidden[o.name]
        scene.camera = prev_cam
        r.engine = prev_engine
        sh.light = prev["sh_light"]
        sh.color_type = prev["sh_col"]
        sh.show_shadows = prev["sh_shad"]
        sh.show_cavity = prev["sh_cav"]
        r.resolution_x = prev["rx"]
        r.resolution_y = prev["ry"]
        r.resolution_percentage = prev["pct"]
        r.film_transparent = prev["transp"]
        r.use_border = prev["use_border"]
        r.use_crop_to_border = prev["use_crop"]
        r.use_compositing = prev["use_comp"]
        r.use_sequencer = prev["use_seq"]
        im_set.file_format = prev["fmt"]
        im_set.color_mode = prev["cm"]
        im_set.color_depth = prev["cd"]
        vs.view_transform = prev["vt"]
        vs.look = prev["look"]
        vs.exposure = prev["exp"]
        vs.gamma = prev["gamma"]
        vs.use_curve_mapping = prev["curve"]
        r.filepath = prev["fp"]


def render_garment_fit_strip(
    gv,
    gt,
    clear,
    near,
    zones,
    over_bound,
    body: BodyField,
    lm: dict[str, Any],
    report: dict[str, Any],
    out_dir: Path,
    title: str = "",
    support_zones: tuple[str, ...] = SUPPORT_ZONES,
    to_can: np.ndarray | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pw, ph = 512, 640
    banner_h, hdr_h, legend_h = 66, 28, 30
    total_w = pw * 4
    total_h = banner_h + 2 * (hdr_h + ph) + legend_h
    canvas = np.zeros((total_h, total_w, 3), dtype=np.float32)
    canvas[:] = 0.06

    support = np.isin(zones, support_zones).astype(np.float64)
    valid = np.isfinite(clear).astype(np.float64)
    clear_clean = np.where(np.isfinite(clear), clear, 0.0)
    attrs = np.concatenate([clear_clean[:, None], support[:, None], over_bound.astype(np.float64)[:, None], near, valid[:, None]], axis=1)

    st = report.get("status", "?")
    sc = (0.22, 0.88, 0.42) if st == "PASS" else ((0.96, 0.76, 0.20) if st == "WARN" else (0.96, 0.28, 0.28))

    def fmt(v):
        return "N/A" if v is None else f"{v:.1f}"

    head = f"GARMENT FIT OPTICS: {st} | STYLE {report.get('garment_style', '?').upper()} | {title}".strip(" |")
    g = report.get("global", {})
    sub = (
        f"COLLAR RIM P95 {fmt(report.get('collar_rim_p95_mm'))}MM | SHOULDERS P90 {fmt(report.get('shoulders_p90_mm'))}MM | "
        f"UPPER CHEST P90 {fmt(report.get('upper_chest_p90_mm'))} | UPPER BACK P90 {fmt(report.get('upper_back_p90_mm'))} | "
        f"POKE {g.get('poke_vert_count', 0)} VERTS ({(g.get('poke_vert_fraction') or 0) * 100:.2f}%) MIN {fmt(g.get('min_mm'))}MM | "
        f"HOVER VERTS {report.get('hovering_support_vert_count', 0)}"
    )
    od.draw_text(canvas, head[:165], 14, 12, sc, scale=2)
    od.draw_text(canvas, sub[:165], 14, 38, (0.84, 0.86, 0.90), scale=2)

    y = banner_h
    canvas[y : y + hdr_h] = 0.11
    od.draw_text(canvas, "ROW 1: TAILOR'S CUTAWAY SLICES (BODY = FILLED GREY, GARMENT = CLEARANCE CONTOUR, TICKS = WORST GAP / POKE)", 14, y + 7, (0.93, 0.94, 0.98), 2)
    y += hdr_h
    cx = lm["center_x"]
    mid_y = float(_mid_y(lm, np.array([lm["spine04_z"]]))[0])
    X = np.array([1.0, 0.0, 0.0])
    Y = np.array([0.0, 1.0, 0.0])
    Z = np.array([0.0, 0.0, 1.0])
    z_lo_upper = lm["pelvis_z"] - 0.25
    z_hi = lm["neck_z"] + 0.20
    o1 = np.array([cx, 0.0, 0.0])
    _draw_section_panel(canvas, 0, y, pw, ph, "1: MID-SAGITTAL Y-Z  (FRONT ->)", gv, gt, attrs, body,
                        o1, X, -Y, Z, _auto_window(gv, gt, body, o1, X, -Y, Z, z_lo_upper, z_hi), zones, over_bound)
    sh_off = 0.80 * lm["sh_x"]
    o2 = np.array([cx + sh_off, 0.0, 0.0])
    _draw_section_panel(canvas, pw, y, pw, ph, f"2: LATERAL SHOULDER Y-Z  X=+{sh_off * 100:.0f}CM", gv, gt, attrs, body,
                        o2, X, -Y, Z, _auto_window(gv, gt, body, o2, X, -Y, Z, lm["clav_z"] - 0.32, lm["neck_z"] + 0.12), zones, over_bound)
    _draw_section_panel(canvas, 2 * pw, y, pw, ph, "3: CORONAL X-Z (SHOULDER SLOPE/SKIRT)", gv, gt, attrs, body,
                        np.array([0.0, mid_y, 0.0]), Y, X, Z, None, zones, over_bound)
    sub_h = ph // 3
    for k, (lab, zz) in enumerate((("COLLAR", lm["clav_z"] - 0.015), ("BUST", lm["spine04_z"] + 0.01), ("WAIST", lm["spine02_z"]))):
        _draw_section_panel(canvas, 3 * pw, y + k * sub_h, pw, sub_h, f"4{chr(65 + k)}: X-Y RING {lab} Z={zz:.2f}M", gv, gt, attrs, body,
                            np.array([0.0, 0.0, zz]), Z, X, Y, None, zones, over_bound)
    for c_idx in range(1, 4):
        canvas[y : y + ph, c_idx * pw : c_idx * pw + 1] = 0.22
    y += ph

    canvas[y : y + hdr_h] = 0.11
    od.draw_text(canvas, "ROW 2: 3D SIGNED-DISTANCE CLEARANCE HEATMAP (RINGS: MAGENTA = WORST SUPPORT HOVER, RED = WORST POKE)", 14, y + 7, (0.93, 0.94, 0.98), 2)
    y += hdr_h
    gcol = clearance_colors(clear, zones, over_bound, support_zones=support_zones)
    tc = np.eye(3, dtype=np.float64) if to_can is None else np.asarray(to_can, dtype=np.float64)
    marks = []
    if report.get("worst_floating_world_location_m") and (report.get("worst_floating_clearance_mm") or 0) > 12.0:
        marks.append((tc @ np.asarray(report["worst_floating_world_location_m"], dtype=np.float64), COL_HOVER))
    if report.get("worst_poke_world_location_m"):
        marks.append((tc @ np.asarray(report["worst_poke_world_location_m"], dtype=np.float64), COL_POKE))
    try:
        tiles = _render_heatmap_tiles(gv, gt, gcol, body, pw, ph, out_dir, marks)
        canvas[y : y + ph] = np.concatenate(tiles, axis=1)
    except Exception as exc:
        od.draw_text(canvas, f"HEATMAP RENDER FAILED: {type(exc).__name__}", 20, y + 40, COL_POKE, 2)
        report.setdefault("warnings", []).append(f"GARMENT_FIT_HEATMAP_RENDER_ERROR ({type(exc).__name__}: {exc})")
    for c_idx in range(1, 4):
        canvas[y : y + ph, c_idx * pw : c_idx * pw + 1] = 0.22
    y += ph

    lx = 14
    for col, lab in ((COL_POKE, "<0MM POKE"), (COL_TIGHT, "0-2MM TIGHT"), (COL_CONTACT, "2-12MM CONTACT"), (COL_EASE, "12-30MM EASE"),
                     (COL_HOVER, "SUPPORT ZONE HOVER (> BOUND OR >30MM)"), (COL_DRAPE, ">30MM FREE DRAPE"), (COL_BODY_FILL, "BODY")):
        canvas[y + 8 : y + 22, lx : lx + 22] = np.array(col, dtype=np.float32)
        lx = od.draw_text(canvas, lab, lx + 28, y + 9, (0.86, 0.88, 0.92), 2) + 26
    out_png = out_dir / "qa_garment_fit_optics_strip.png"
    _save_png(canvas, out_png)
    return out_png


def _auto_window(gv, gt, body: BodyField, origin, normal, u_axis, v_axis, z_lo, z_hi):
    """Fit the panel window to section geometry inside a height band [z_lo, z_hi]."""
    bp0, bp1, _, _ = plane_section(body.v, body.t, origin, normal)
    gp0, gp1, _, _ = plane_section(gv, gt, origin, normal)
    allp = np.concatenate([bp0, bp1, gp0, gp1]) if (len(bp0) + len(gp0)) else np.zeros((0, 3))
    allp = allp[(allp[:, 2] >= z_lo) & (allp[:, 2] <= z_hi)]
    if len(allp) == 0:
        return None
    uu = (allp - origin) @ u_axis
    vv = (allp - origin) @ v_axis
    return (float(uu.min()), float(uu.max()), float(max(vv.min(), z_lo - origin @ v_axis)), float(vv.max()))
