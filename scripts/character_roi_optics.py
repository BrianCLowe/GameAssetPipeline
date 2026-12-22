"""
GameAssetPipeline — Tier-1 Character ROI Optics (Blender 5.3): Face/Hand Auto-Zoom, Glossy Matcap,
True 3D Mirrored-Surface Symmetry & Face Skin Lumpiness.

Why (docs/agent-data-optics-plan.md Phase 3): full-body contact sheets give faces ~35-55 px, the old
`bilateral_x_symmetry_ratio` only compared bounding-box X extents, and silhouette IoU is blind to
melted features INSIDE the face oval. This module:

  1. Locates the head (head bone, else top ~14 % of height) and hands (hand bones, else A-pose arm tips).
  2. Renders tight 512x512 ROI tiles into `<out>/roi/` (contract consumed by scripts/learned_optics.py):
        face_{front,l35,r35,p90}_{clay,matcap,pbr,normal}.png
        hand_{l,r}_{clay,pbr}.png, collar_bust_{clay,pbr}.png, roi_manifest.json
     `normal` = CAMERA-space geometric normal (RGB = 0.5 n + 0.5, OpenGL/Blender camera: +X right,
     +Y up, +Z toward camera), alpha = coverage. Lit tiles are composited on a neutral studio grey with
     alpha preserved.
  3. Assembles `qa_face_roi_strip.png` (rows: Raw Clay | Glossy Dark-Studio Matcap | Lit PBR,
     columns: Front 0 | 3/4 Left +35 | 3/4 Right -35 | Profile 90) and `qa_hand_roi_strip.png`.
  4. Measures:
        face_3d_symmetry_p95_mm / body_3d_symmetry_p95_mm — reflect sampled vertices across the best-fit
            sagittal plane (small offset/yaw search) and take the BVH nearest-surface distance.
        face_laplacian_umbrella_p90_mm — 1-ring umbrella |L.n| (C++ ADO_ContourSymmetry parity; mesh
            resolution dependent, kept for cross-checking).
        face_laplacian_roughness_p90 (mm) — resolution- & curvature-INDEPENDENT skin lumpiness: the
            face is re-sampled as a 1 mm frontal height field, eyelash/step discontinuities are masked
            out, and a 4th-order biharmonic high-pass residual `(I - G_2.5mm)(I - G_7.5mm) d` (which
            vanishes identically on smooth quadratic/ellipsoidal cheeks & forehead) is measured on
            forehead/cheek/chin skin bands only (eyes/lips/nostrils excluded).
        face_depth_mirror_p95_mm — height-field left/right mirror difference (independent of topology).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import garment_fit_optics as gfo
import optics_draw as od

ROI_RES = 512
FACE_VIEWS = (("front", 0.0, "FRONT 0"), ("l35", 35.0, "3/4 LEFT +35"), ("r35", -35.0, "3/4 RIGHT -35"), ("p90", 90.0, "PROFILE 90"))
FACE_PASSES = ("clay", "matcap", "pbr", "normal")
BASE_YAW = {"-Y": 0.0, "+Y": 180.0, "+X": 90.0, "-X": -90.0}

_HEAD_BONES = ["head", "Head", "mixamorig:Head", "DEF-spine.006", "spine.006", "CC_Base_Head"]
_HAND_BONES = {
    "l": ["hand_l", "LeftHand", "mixamorig:LeftHand", "DEF-hand.L", "hand.L", "CC_Base_L_Hand"],
    "r": ["hand_r", "RightHand", "mixamorig:RightHand", "DEF-hand.R", "hand.R", "CC_Base_R_Hand"],
}
_FOREARM_BONES = {
    "l": ["lowerarm_l", "LeftForeArm", "mixamorig:LeftForeArm", "DEF-forearm.L", "forearm.L", "CC_Base_L_Forearm"],
    "r": ["lowerarm_r", "RightForeArm", "mixamorig:RightForeArm", "DEF-forearm.R", "forearm.R", "CC_Base_R_Forearm"],
}


# ---------------------------------------------------------------------------
# Canonical frame helpers (front = -Y, character's left = +X, up = +Z)
# ---------------------------------------------------------------------------
def _yaw_mat(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _find_bone(arm_objs, names) -> tuple[np.ndarray | None, np.ndarray | None]:
    deps = None
    try:
        deps = bpy.context.evaluated_depsgraph_get()
    except Exception:
        deps = None
    for a in arm_objs:
        eo = a.evaluated_get(deps) if deps is not None else a
        mw = eo.matrix_world if eo is not None else a.matrix_world
        pose = getattr(eo, "pose", None) if eo is not None else getattr(a, "pose", None)
        if pose is not None and getattr(pose, "bones", None):
            pbones = pose.bones
            for n in names:
                if n in pbones:
                    pb = pbones[n]
                    return np.array(mw @ pb.head), np.array(mw @ pb.tail)
        bones = {b.name: b for b in a.data.bones}
        for n in names:
            if n in bones:
                b = bones[n]
                return np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
    return None, None


def locate_regions(v_world: np.ndarray, arm_objs, front_axis: str) -> dict[str, Any]:
    """Head/face + hand regions in the canonical frame."""
    to_can = _yaw_mat(-BASE_YAW.get(front_axis.upper(), 0.0))
    v = v_world @ to_can.T
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    h = float(bmax[2] - bmin[2])
    info: dict[str, Any] = {"to_canonical": to_can.tolist(), "height_m": round(h, 4)}
    hb, _ = _find_bone(arm_objs, _HEAD_BONES)
    if hb is not None:
        hb = to_can @ hb
        top_xy = hb[:2]
        z_lo = float(hb[2]) - 0.09
        info["head_source"] = "head_bone"
    else:
        top = v[v[:, 2] >= bmax[2] - 0.06 * h]
        top_xy = np.median(top[:, :2], axis=0)
        z_lo = float(bmin[2] + 0.86 * h)
        info["head_source"] = "top_height_fraction"
    radius = max(0.10, 0.09 * h)
    m = (v[:, 2] >= z_lo) & (np.linalg.norm(v[:, :2] - top_xy, axis=1) <= radius)
    head = v[m]
    if len(head) < 50:
        info["has_head"] = False
        return info
    hmin, hmax = head.min(axis=0), head.max(axis=0)
    info.update(
        {
            "has_head": True,
            "head_min": hmin.tolist(),
            "head_max": hmax.tolist(),
            "head_center": (0.5 * (hmin + hmax)).tolist(),
            "head_center_x": float(np.median(head[:, 0])),
            "face_front_y": float(hmin[1]),
            "head_vert_mask_world": m,
        }
    )
    hands = {}
    body_cx = float(np.median(v[:, 0]))
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        hh, ht = _find_bone(arm_objs, _HAND_BONES[side])
        fh, _ = _find_bone(arm_objs, _FOREARM_BONES[side])
        if hh is not None:
            hh = to_can @ hh
            d = (hh - to_can @ fh) if fh is not None else (to_can @ ht - hh)
            d = d / max(np.linalg.norm(d), 1e-6)
            c = hh + d * 0.075
            hands[side] = {"center": c.tolist(), "source": "hand_bone"}
        else:
            band = v[(v[:, 2] > bmin[2] + 0.42 * h) & (v[:, 2] < bmin[2] + 0.78 * h)]
            if len(band) == 0:
                continue
            tip = band[np.argmax(sgn * (band[:, 0] - body_cx))]
            if sgn * (tip[0] - body_cx) < 0.18 * h:
                continue  # arms down/at sides: no clear A-pose tip
            near = band[np.linalg.norm(band - tip, axis=1) < 0.09]
            hands[side] = {"center": near.mean(axis=0).tolist(), "source": "arm_tip"}
    info["hands"] = hands
    return info


# ---------------------------------------------------------------------------
# Metrics: 3D mirror symmetry, umbrella Laplacian, height-field lumpiness
# ---------------------------------------------------------------------------
def _mirror_dists(bvh: BVHTree, pts: np.ndarray, cx: float, yaw_deg: float, pivot: np.ndarray) -> np.ndarray:
    r = _yaw_mat(yaw_deg)
    p = (pts - pivot) @ r.T + pivot
    q = p.copy()
    q[:, 0] = 2.0 * cx - q[:, 0]
    q = (q - pivot) @ r + pivot  # back to mesh frame
    out = np.empty(len(q))
    for i in range(len(q)):
        hit = bvh.find_nearest(Vector(q[i]))
        out[i] = hit[3] if hit[0] is not None else np.nan
    return out * 1000.0


def best_mirror_symmetry(bvh: BVHTree, pts: np.ndarray, cx0: float, pivot: np.ndarray) -> dict[str, Any]:
    if len(pts) == 0:
        return {}
    rng = np.random.default_rng(7)
    coarse = pts[rng.choice(len(pts), size=min(600, len(pts)), replace=False)]
    best = (np.inf, cx0, 0.0)
    for dx in np.arange(-0.010, 0.0101, 0.0025):
        for yaw in np.arange(-8.0, 8.01, 2.0):
            md = _mirror_dists(bvh, coarse, cx0 + dx, yaw, pivot)
            valid_md = md[~np.isnan(md)]
            if len(valid_md) == 0:
                continue
            med = float(np.median(valid_md))
            if med < best[0]:
                best = (med, cx0 + dx, yaw)
    if not math.isfinite(best[0]):
        return {}
    d = _mirror_dists(bvh, pts, best[1], best[2], pivot)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {}
    return {
        "p50_mm": round(float(np.percentile(d, 50)), 3),
        "p95_mm": round(float(np.percentile(d, 95)), 3),
        "rms_mm": round(float(np.sqrt(np.mean(d * d))), 3),
        "plane_x_m": round(best[1], 4),
        "plane_yaw_deg": round(best[2], 2),
        "samples": int(len(d)),
    }


def umbrella_laplacian_mm(vw: np.ndarray, tw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = len(vw)
    e = np.concatenate([tw[:, [0, 1]], tw[:, [1, 2]], tw[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    acc = np.zeros((n, 3))
    for k in range(3):
        acc[:, k] = np.bincount(e[:, 0], weights=vw[e[:, 1], k], minlength=n)
    lap = acc / np.maximum(deg, 1.0)[:, None] - vw
    vn = gfo.vertex_normals(vw, tw)
    val = np.abs(np.einsum("ij,ij->i", lap, vn)) * 1000.0
    return val[mask & (deg > 0)]


def _gauss1d(sigma_px: float) -> np.ndarray:
    r = max(1, int(math.ceil(3.0 * sigma_px)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    return k / k.sum()


def _masked_blur(img: np.ndarray, mask: np.ndarray, sigma_px: float) -> np.ndarray:
    k = _gauss1d(sigma_px)
    r = len(k) // 2

    def conv(a: np.ndarray, axis: int) -> np.ndarray:
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        ap = np.pad(a, pad, mode="constant")
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + a.shape[axis])
            out += w * ap[tuple(sl)]
        return out

    num = conv(conv(img * mask, 0), 1)
    den = conv(conv(mask.astype(np.float64), 0), 1)
    return num / np.maximum(den, 1e-6)


def face_heightfield_metrics(
    bvh: BVHTree,
    info: dict[str, Any],
    to_can: np.ndarray,
    step_m: float = 0.001,
    max_dim: int = 512,
) -> dict[str, Any]:
    hmin = np.array(info["head_min"], dtype=np.float64)
    hmax = np.array(info["head_max"], dtype=np.float64)
    head_h = float(hmax[2] - hmin[2])
    if not math.isfinite(head_h) or head_h < 0.05 or head_h > 1.0:
        return {
            "skipped": f"head height {head_h:.4f} m outside metric bounds [0.05, 1.0] m (unscaled mesh?)",
            "grid_px": [0, 0],
            "step_mm": round(step_m * 1000.0, 4),
        }
    cx = float(info.get("mirror_cx", info["head_center_x"]))
    half_w = float(max(abs(hmax[0] - cx), abs(cx - hmin[0])))
    span = max(2.0 * half_w, head_h)
    if span <= 1e-6:
        return {"skipped": "degenerate head bounding box", "grid_px": [0, 0], "step_mm": round(step_m * 1000.0, 4)}
    eff_step = max(float(step_m), span / float(max(max_dim - 1, 1)))
    half_n = max(1, int(math.ceil(half_w / eff_step)))
    if 2 * half_n + 1 > max_dim:
        half_n = max(1, (max_dim - 1) // 2)
        eff_step = half_w / float(half_n)
    xs = cx + np.arange(-half_n, half_n + 1, dtype=np.float64) * eff_step
    nz = max(2, min(max_dim, int(math.floor(head_h / eff_step)) + 1))
    zs = hmax[2] - np.arange(nz, dtype=np.float64) * eff_step
    y0 = info["face_front_y"] - 0.06
    depth = np.full((len(zs), len(xs)), np.nan)
    mirror_yaw = float(info.get("mirror_yaw_deg", 0.0))
    r_inv = _yaw_mat(-mirror_yaw)  # inverse of _yaw_mat(mirror_yaw) used in _mirror_dists
    pivot = np.array(info["head_center"], dtype=np.float64)
    from_can = to_can.T
    from_aligned = from_can @ r_inv
    pivot_world = from_can @ pivot
    d_world = Vector(from_aligned @ np.array([0.0, 1.0, 0.0]))
    max_d = (hmax[1] - y0) + 0.04
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            p_rel = np.array([x, y0, z], dtype=np.float64) - pivot
            o = Vector(from_aligned @ p_rel + pivot_world)
            hit = bvh.ray_cast(o, d_world, max_d)
            if hit[0] is not None:
                depth[i, j] = hit[3]
    valid = ~np.isnan(depth)
    out: dict[str, Any] = {"grid_px": [int(len(zs)), int(len(xs))], "step_mm": round(eff_step * 1000.0, 4)}
    if valid.sum() < 500:
        return out
    dmm = np.nan_to_num(depth) * 1000.0
    sp = 1.0 / (eff_step * 1000.0)  # px per mm
    # Reject depth jumps (eyelash cards, nostril/eyelid edges) before filtering
    gy0, gx0 = np.gradient(dmm, eff_step * 1000.0)
    raw_slope = np.hypot(gx0, gy0)
    smooth_valid = valid & (raw_slope < 2.2)
    # 4th-order biharmonic high-pass (I - G_2.5mm)(I - G_7.5mm) d: vanishes on smooth quadratic surfaces
    # (ellipsoidal cheeks/forehead/chin) so smooth skulls score near 0 while 6-30 mm lumps spike cleanly.
    g_lo = _masked_blur(dmm, smooth_valid, 2.5 * sp)
    lap = (dmm - g_lo) * smooth_valid
    biharm = lap - _masked_blur(lap, smooth_valid, 7.5 * sp)
    g_macro = _masked_blur(dmm, smooth_valid, 6.0 * sp)
    gy, gx = np.gradient(g_macro, eff_step * 1000.0)
    slope = np.hypot(gx, gy)
    core = smooth_valid.copy()
    for _ in range(5):
        p = np.pad(core, 1, mode="constant", constant_values=False)
        core = core & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    frontal = core & (slope < 1.0)  # < 45 deg from the view axis
    # Skin bands in head-box fractions (v from top, u from mirror plane), excluding eyes/lips/nostrils
    hh, ww = depth.shape
    vv = (np.arange(hh) / max(hh - 1, 1))[:, None] * np.ones((1, ww))
    uu = np.abs((xs - cx) / max(half_w, 1e-6))[None, :] * np.ones((hh, 1))
    forehead = (vv >= 0.22) & (vv <= 0.36) & (uu <= 0.42)
    cheeks = (vv >= 0.54) & (vv <= 0.70) & (uu >= 0.22) & (uu <= 0.55)
    chin = (vv >= 0.86) & (vv <= 0.95) & (uu <= 0.14)
    skin = frontal & (forehead | cheeks | chin)
    res_face = np.abs(biharm[frontal])
    res_skin = np.abs(biharm[skin])
    out["face_biharmonic_p90_mm"] = round(float(np.percentile(res_face, 90)), 4) if len(res_face) else None
    out["skin_px"] = int(skin.sum())
    out["face_laplacian_roughness_p90"] = round(float(np.percentile(res_skin, 90)), 4) if len(res_skin) > 50 else None
    out["face_laplacian_roughness_p50"] = round(float(np.percentile(res_skin, 50)), 4) if len(res_skin) > 50 else None
    mir = dmm[:, ::-1]
    both = frontal & frontal[:, ::-1]
    if both.sum() > 200:
        out["face_depth_mirror_p95_mm"] = round(float(np.percentile(np.abs(dmm - mir)[both], 95)), 3)
    return out


# ---------------------------------------------------------------------------
# ROI rendering
# ---------------------------------------------------------------------------
def _mat_clay() -> bpy.types.Material:
    m = bpy.data.materials.new("_ROI_Clay")
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.36, 0.37, 0.39, 1.0)
    b.inputs["Roughness"].default_value = 0.42
    return m


def _mat_matcap() -> bpy.types.Material:
    m = bpy.data.materials.new("_ROI_GlossyMatcap")
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.18, 0.19, 0.21, 1.0)
    b.inputs["Roughness"].default_value = 0.14
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = 0.8
    return m


def _mat_cam_normal() -> bpy.types.Material:
    m = bpy.data.materials.new("_ROI_CamNormal")
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vt = nt.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type = "NORMAL"
    vt.convert_from = "WORLD"
    vt.convert_to = "CAMERA"
    ma = nt.nodes.new("ShaderNodeVectorMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = (0.5, 0.5, -0.5)  # Blender camera looks down -Z: flip so facing-camera = +Z
    ma.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], vt.inputs["Vector"])
    nt.links.new(vt.outputs["Vector"], ma.inputs[0])
    nt.links.new(ma.outputs["Vector"], emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return m


class _RoiStudio:
    """Temporary camera + light rigs; restores the scene on close()."""

    def __init__(self, mesh_objs: list[bpy.types.Object], samples: int) -> None:
        self.scene = bpy.context.scene
        sc = self.scene
        self.mesh_objs = mesh_objs
        self.prev_hide = {o.name: o.hide_render for o in sc.objects}
        self.prev_cam = sc.camera
        self.prev_world = sc.world
        r = sc.render
        im_set = r.image_settings
        vs = sc.view_settings
        self.prev = (
            r.engine,
            r.resolution_x,
            r.resolution_y,
            r.resolution_percentage,
            r.film_transparent,
            r.filepath,
            r.use_border,
            r.use_crop_to_border,
            r.use_compositing,
            r.use_sequencer,
        )
        self.prev_img = (im_set.file_format, im_set.color_mode, im_set.color_depth)
        self.prev_view = (vs.view_transform, vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping)
        self.prev_cycles = None
        keep = set(o.name for o in mesh_objs)
        for o in sc.objects:
            if o.name in keep:
                o.hide_render = False
            elif o.type in ("MESH", "LIGHT", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "GPENCIL", "GREASEPENCIL", "LIGHT_PROBE"):
                o.hide_render = True
        try:
            import addon_utils

            addon_utils.enable("cycles", default_set=False)
        except Exception:
            pass
        r.engine = "CYCLES"
        if hasattr(sc, "cycles"):
            self.prev_cycles = (sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising)
        try:
            cprefs = bpy.context.preferences.addons["cycles"].preferences
            found_gpu = False
            for dtype in ("OPTIX", "CUDA"):
                try:
                    cprefs.compute_device_type = dtype
                    cprefs.get_devices()
                except Exception:
                    continue
                ok = False
                for d in cprefs.devices:
                    d.use = d.type == dtype
                    ok = ok or d.use
                if ok:
                    sc.cycles.device = "GPU"
                    found_gpu = True
                    break
            if not found_gpu:
                sc.cycles.device = "CPU"
        except Exception:
            sc.cycles.device = "CPU"
        sc.cycles.samples = samples
        sc.cycles.use_denoising = False
        r.resolution_x = ROI_RES
        r.resolution_y = ROI_RES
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
        self.world = bpy.data.worlds.new("_ROI_World")
        sc.world = self.world
        self.bg = self.world.node_tree.nodes.get("Background")
        cd = bpy.data.cameras.new("_ROI_Cam")
        cd.lens = 85.0
        self.cam = bpy.data.objects.new("_ROI_Cam", cd)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        self.rig = bpy.data.objects.new("_ROI_Rig", None)
        sc.collection.objects.link(self.rig)
        self.lights3: list[bpy.types.Object] = []
        self.strips: list[bpy.types.Object] = []
        self.created_mats: list[bpy.types.Material] = []

    def _light(self, name, offset, energy, size, size_y=None, color=(1.0, 1.0, 1.0)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        if size_y is not None:
            ld.shape = "RECTANGLE"
            ld.size = size
            ld.size_y = size_y
        else:
            ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.parent = self.rig
        lo.location = offset
        lo.rotation_euler = (-Vector(offset)).normalized().to_track_quat("-Z", "Y").to_euler()
        self.scene.collection.objects.link(lo)
        return lo

    def build_lights(self, dist: float) -> None:
        e = 7.0 * dist * dist
        self.lights3 = [
            self._light("_ROI_Key", (dist * 0.70, -dist * 0.90, dist * 0.55), e * 1.0, dist * 0.6, color=(1.0, 0.98, 0.95)),
            self._light("_ROI_Fill", (-dist * 0.95, -dist * 0.70, dist * 0.15), e * 0.45, dist * 0.8, color=(0.92, 0.95, 1.0)),
            self._light("_ROI_Rim", (-dist * 0.30, dist * 0.95, dist * 0.55), e * 0.55, dist * 0.5),
        ]
        # Long thin studio strips -> sharp zebra-like reflection contours on the glossy matcap
        self.strips = [
            self._light("_ROI_StripTop", (0.0, -dist * 0.85, dist * 0.65), e * 0.9, dist * 1.6, dist * 0.05),
            self._light("_ROI_StripL", (dist * 0.85, -dist * 0.55, 0.0), e * 0.7, dist * 0.05, dist * 1.6),
            self._light("_ROI_StripR", (-dist * 0.85, -dist * 0.55, 0.0), e * 0.7, dist * 0.05, dist * 1.6),
            self._light("_ROI_StripLow", (0.0, -dist * 0.90, -dist * 0.45), e * 0.35, dist * 1.4, dist * 0.04),
        ]

    def set_pass(self, pass_name: str) -> None:
        for lo in self.lights3:
            lo.hide_render = pass_name not in ("clay", "pbr")
        for lo in self.strips:
            lo.hide_render = pass_name != "matcap"
        if self.bg:
            self.bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
            self.bg.inputs["Strength"].default_value = {"clay": 0.55, "pbr": 0.55, "matcap": 0.02, "normal": 0.0}[pass_name]

    def aim(self, center: np.ndarray, yaw_deg: float, elev_deg: float, dist: float, to_world: np.ndarray) -> None:
        yr, er = math.radians(yaw_deg), math.radians(elev_deg)
        off_can = np.array([dist * math.cos(er) * math.sin(yr), -dist * math.cos(er) * math.cos(yr), dist * math.sin(er)])
        c_w = to_world @ center
        p_w = to_world @ (center + off_can)
        self.cam.data.clip_start = max(0.002, float(dist) * 0.01)
        self.cam.data.clip_end = max(100.0, float(dist) * 20.0)
        self.cam.location = Vector(p_w)
        self.cam.rotation_euler = Vector(c_w - p_w).normalized().to_track_quat("-Z", "Y").to_euler()
        self.rig.location = Vector(c_w)
        base = math.atan2(to_world[1, 0], to_world[0, 0])
        self.rig.rotation_euler = (0.0, 0.0, base + yr)

    def render(self, path: Path, backdrop: bool) -> np.ndarray:
        sc = self.scene
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(path), check_existing=False)
        raw = np.empty(ROI_RES * ROI_RES * 4, dtype=np.float32)
        img.pixels.foreach_get(raw)
        is_f = bool(img.is_float)
        bpy.data.images.remove(img)
        rgba = raw.reshape(ROI_RES, ROI_RES, 4)[::-1].copy()
        rgb = od.linear_to_srgb(rgba[:, :, :3]) if is_f else np.clip(rgba[:, :, :3], 0.0, 1.0)
        a = rgba[:, :, 3:4]
        if backdrop:
            grad = np.linspace(0.32, 0.22, ROI_RES, dtype=np.float32)[:, None, None]
            rgb = rgb * a + grad * (1.0 - a)
        else:
            # Data pass (camera-space normal): undo the display sRGB encode so RGB == 0.5 n + 0.5 exactly
            rgb = (rgba[:, :, :3] if is_f else od.srgb_to_linear(np.clip(rgba[:, :, :3], 0.0, 1.0))).astype(np.float32)
            rgb = rgb * (a > 0.5)
        out = np.concatenate([rgb, a], axis=2).astype(np.float32)
        _save_rgba(out, path)
        return out

    def close(self) -> None:
        sc = self.scene
        for ob in [self.cam, self.rig, *self.lights3, *self.strips]:
            data = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
        for o in sc.objects:
            if o.name in self.prev_hide:
                o.hide_render = self.prev_hide[o.name]
        sc.camera = self.prev_cam
        sc.world = self.prev_world
        bpy.data.worlds.remove(self.world)
        r = sc.render
        (
            r.engine,
            r.resolution_x,
            r.resolution_y,
            r.resolution_percentage,
            r.film_transparent,
            r.filepath,
            r.use_border,
            r.use_crop_to_border,
            r.use_compositing,
            r.use_sequencer,
        ) = self.prev
        im_set = r.image_settings
        im_set.file_format, im_set.color_mode, im_set.color_depth = self.prev_img
        vs = sc.view_settings
        vs.view_transform, vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping = self.prev_view
        if self.prev_cycles is not None and hasattr(sc, "cycles"):
            sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = self.prev_cycles


def _save_rgba(rgba: np.ndarray, path: Path) -> None:
    h, w = rgba.shape[:2]
    img = bpy.data.images.new("_ROI_Out", width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "sRGB"
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.pixels.foreach_set(np.clip(rgba[::-1], 0.0, 1.0).ravel())
    img.save()
    bpy.data.images.remove(img)


def _snapshot_materials(mesh_objs) -> dict[str, Any]:
    """Snapshot all original Material references across all mesh datablocks and object slots BEFORE any mutation."""
    data_orig: dict[Any, list[Any]] = {}
    obj_slots: dict[Any, list[tuple[str, Any]]] = {}
    appended_meshes: list[Any] = []
    for o in mesh_objs:
        if o.data not in data_orig:
            data_orig[o.data] = list(o.data.materials)
        obj_slots[o] = [(s.link, s.material) for s in o.material_slots]
    for mesh_data, orig_mats in data_orig.items():
        if len(orig_mats) == 0:
            mesh_data.materials.append(None)
            appended_meshes.append(mesh_data)
    return {"data_orig": data_orig, "obj_slots": obj_slots, "appended_meshes": appended_meshes}


def _swap_materials(mesh_objs, mat_or_none, snapshot: dict[str, Any]):
    """Apply an override material or restore original PBR materials from `snapshot` (safe for shared Mesh datablocks)."""
    if mat_or_none is None:
        for mesh_data, orig_mats in snapshot["data_orig"].items():
            for i, orig_m in enumerate(orig_mats):
                if i < len(mesh_data.materials):
                    mesh_data.materials[i] = orig_m
        for mesh_data in snapshot["appended_meshes"]:
            if len(mesh_data.materials) > 0:
                mesh_data.materials[0] = None
        for o, slots in snapshot["obj_slots"].items():
            for i, (lnk, orig_m) in enumerate(slots):
                if i < len(o.material_slots):
                    o.material_slots[i].link = lnk
                    if lnk == "OBJECT":
                        o.material_slots[i].material = orig_m
    else:
        for o in mesh_objs:
            for s in o.material_slots:
                s.material = mat_or_none


def _restore_materials(mesh_objs, snapshot: dict[str, Any]) -> None:
    """Restore all original materials and remove temporary slots appended to material-less meshes."""
    _swap_materials(mesh_objs, None, snapshot)
    for mesh_data in snapshot["appended_meshes"]:
        mesh_data.materials.clear()


def render_roi_tiles(mesh_objs, info: dict[str, Any], out_dir: Path, samples: int = 32) -> dict[str, Any]:
    roi_dir = out_dir / "roi"
    roi_dir.mkdir(parents=True, exist_ok=True)
    to_world = np.array(info["to_canonical"]).T
    hmin, hmax = np.array(info["head_min"]), np.array(info["head_max"])
    head_h = float(hmax[2] - hmin[2])
    center = np.array([info.get("mirror_cx", info["head_center_x"]), 0.5 * (hmin[1] + hmax[1]), hmin[2] + 0.52 * head_h])
    fov = 2.0 * math.atan(18.0 / 85.0)
    dist = (head_h * 1.30 * 0.5) / math.tan(fov * 0.5)
    studio = _RoiStudio(mesh_objs, samples)
    mats = {"clay": _mat_clay(), "matcap": _mat_matcap(), "normal": _mat_cam_normal()}
    mat_snapshot = _snapshot_materials(mesh_objs)
    manifest: dict[str, Any] = {"resolution": ROI_RES, "lens_mm": 85.0, "normal_convention": "camera_space_opengl_+X_right_+Y_up_+Z_to_camera", "face": {}, "hands": {}, "collar_bust": {}}
    tiles: dict[str, np.ndarray] = {}
    try:
        studio.build_lights(dist)
        for pass_name in FACE_PASSES:
            _swap_materials(mesh_objs, mats.get(pass_name), mat_snapshot)
            studio.set_pass(pass_name)
            for key, yaw, _ in FACE_VIEWS:
                studio.aim(center, yaw, 4.0, dist, to_world)
                p = roi_dir / f"face_{key}_{pass_name}.png"
                tiles[f"face_{key}_{pass_name}"] = studio.render(p, backdrop=(pass_name != "normal"))
                manifest["face"].setdefault(key, {"yaw_deg": yaw, "elev_deg": 4.0, "dist_m": round(dist, 4)})[pass_name] = p.name
        # Hands (outside-front view so A-pose palms/fingers are visible)
        h_scale = max(0.2, float(info["height_m"]) / 1.7)
        for side, hinfo in (info.get("hands") or {}).items():
            c = np.array(hinfo["center"])
            yaw = 62.0 if side == "l" else -62.0
            hd = (0.26 * h_scale * 0.5) / math.tan(fov * 0.5)
            for pass_name in ("clay", "pbr"):
                _swap_materials(mesh_objs, mats.get(pass_name), mat_snapshot)
                studio.set_pass(pass_name)
                studio.aim(c, yaw, 10.0, hd, to_world)
                p = roi_dir / f"hand_{side}_{pass_name}.png"
                tiles[f"hand_{side}_{pass_name}"] = studio.render(p, backdrop=True)
                manifest["hands"].setdefault(side, {"yaw_deg": yaw, "source": hinfo["source"]})[pass_name] = p.name
        # Collar / bust ROI (dressed characters)
        cb = np.array([center[0], 0.5 * (hmin[1] + hmax[1]), hmin[2] - 0.12 * h_scale])
        cd = (0.42 * h_scale * 0.5) / math.tan(fov * 0.5)
        for pass_name in ("clay", "pbr"):
            _swap_materials(mesh_objs, mats.get(pass_name), mat_snapshot)
            studio.set_pass(pass_name)
            studio.aim(cb, 0.0, 6.0, cd, to_world)
            p = roi_dir / f"collar_bust_{pass_name}.png"
            tiles[f"collar_bust_{pass_name}"] = studio.render(p, backdrop=True)
            manifest["collar_bust"][pass_name] = p.name
    finally:
        _restore_materials(mesh_objs, mat_snapshot)
        studio.close()
        for m in mats.values():
            bpy.data.materials.remove(m)
    (roi_dir / "roi_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return {"roi_dir": str(roi_dir), "tiles": tiles, "manifest": manifest}


def assemble_face_strip(tiles: dict[str, np.ndarray], metrics: dict[str, Any], out_dir: Path, status_color) -> Path | None:
    if "face_front_clay" not in tiles:
        return None
    banner, hdr = 64, 28
    w = ROI_RES * 4
    rows = (("clay", "ROW 1: RAW CLAY (NO ALBEDO / NORMAL-MAP CAMOUFLAGE)"), ("matcap", "ROW 2: GLOSSY DARK-STUDIO MATCAP (LUMPS, MELT & ASYMMETRY SHOW IN REFLECTION CONTOURS)"), ("pbr", "ROW 3: LIT PBR"))
    canvas = np.zeros((banner + 3 * (hdr + ROI_RES), w, 3), dtype=np.float32)
    canvas[:] = 0.06

    def f(k, unit="MM"):
        v = metrics.get(k)
        return "N/A" if v is None else f"{v:.2f}{unit}"

    od.draw_text(canvas, f"FACE ROI OPTICS | 512PX TIGHT CROPS | HEAD: {metrics.get('head_source', '?').upper()}", 14, 12, status_color, 2)
    od.draw_text(
        canvas,
        f"FACE 3D MIRROR P95 {f('face_3d_symmetry_p95_mm')} | DEPTH MIRROR P95 {f('face_depth_mirror_p95_mm')} | "
        f"SKIN LUMPINESS P90 {f('face_laplacian_roughness_p90')} | UMBRELLA LAP P90 {f('face_laplacian_umbrella_p90_mm')} | BODY 3D MIRROR P95 {f('body_3d_symmetry_p95_mm')}",
        14, 38, (0.84, 0.86, 0.90), 2,
    )
    y = banner
    for key, title in rows:
        canvas[y : y + hdr] = 0.11
        od.draw_text(canvas, title, 14, y + 7, (0.93, 0.94, 0.98), 2)
        y += hdr
        for c, (vk, _, lab) in enumerate(FACE_VIEWS):
            t = tiles.get(f"face_{vk}_{key}")
            if t is not None:
                canvas[y : y + ROI_RES, c * ROI_RES : (c + 1) * ROI_RES] = t[:, :, :3]
            od.draw_text(canvas, lab, c * ROI_RES + 10, y + 8, (0.88, 0.91, 0.96), 2)
            if c:
                canvas[y : y + ROI_RES, c * ROI_RES : c * ROI_RES + 1] = 0.22
        y += ROI_RES
    p = out_dir / "qa_face_roi_strip.png"
    _save_rgba(np.concatenate([canvas, np.ones(canvas.shape[:2] + (1,), dtype=np.float32)], axis=2), p)
    return p


def assemble_hand_strip(tiles: dict[str, np.ndarray], out_dir: Path) -> Path | None:
    keys = [("hand_l_clay", "LEFT HAND CLAY"), ("hand_l_pbr", "LEFT HAND PBR"), ("hand_r_clay", "RIGHT HAND CLAY"), ("hand_r_pbr", "RIGHT HAND PBR"), ("collar_bust_clay", "COLLAR/BUST CLAY"), ("collar_bust_pbr", "COLLAR/BUST PBR")]
    present = [(k, l) for k, l in keys if k in tiles]
    if not present:
        return None
    banner = 36
    canvas = np.zeros((banner + ROI_RES, ROI_RES * len(present), 3), dtype=np.float32)
    canvas[:] = 0.06
    od.draw_text(canvas, "HAND + COLLAR/BUST ROI OPTICS (512PX TIGHT CROPS)", 14, 10, (0.90, 0.92, 0.96), 2)
    for c, (k, lab) in enumerate(present):
        canvas[banner:, c * ROI_RES : (c + 1) * ROI_RES] = tiles[k][:, :, :3]
        od.draw_text(canvas, lab, c * ROI_RES + 10, banner + 8, (0.88, 0.91, 0.96), 2)
        if c:
            canvas[banner:, c * ROI_RES : c * ROI_RES + 1] = 0.22
    p = out_dir / "qa_hand_roi_strip.png"
    _save_rgba(np.concatenate([canvas, np.ones(canvas.shape[:2] + (1,), dtype=np.float32)], axis=2), p)
    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_character_roi_optics(
    mesh_objs: list[bpy.types.Object],
    arm_objs: list[bpy.types.Object],
    out_dir: Path,
    front_axis: str = "-Y",
    render: bool = True,
    samples: int = 32,
    status_color=(0.90, 0.92, 0.96),
) -> dict[str, Any]:
    v0, t0 = gfo.world_mesh_arrays(mesh_objs)
    res: dict[str, Any] = {"evaluated": False}
    if len(v0) == 0 or len(t0) == 0:
        return res
    vw, tw, inv = gfo.weld(v0, t0)
    if len(vw) == 0 or len(tw) == 0:
        return res
    info = locate_regions(vw, arm_objs, front_axis)
    res["head_source"] = info.get("head_source")
    res["has_head"] = bool(info.get("has_head"))
    bvh = BVHTree.FromPolygons(vw.tolist(), tw.tolist(), all_triangles=True)
    to_can = np.array(info["to_canonical"])
    vc = vw @ to_can.T
    rng = np.random.default_rng(11)

    # Body-wide 3D mirror symmetry (about the median sagittal plane)
    body_cx = float(np.median(vc[:, 0]))
    bsel = rng.choice(len(vw), size=min(5000, len(vw)), replace=False)
    pivot_b = vc.mean(axis=0)
    body_sym = best_mirror_symmetry_canonical(bvh, vw, vc[bsel], body_cx, pivot_b, to_can)
    res["body_3d_symmetry"] = body_sym
    res["body_3d_symmetry_p95_mm"] = body_sym.get("p95_mm")

    if info.get("has_head"):
        hmask = info.pop("head_vert_mask_world")
        hc = vc[hmask]
        front_half = hc[:, 1] <= (0.5 * (info["head_min"][1] + info["head_max"][1]))
        face_pts = hc[front_half]
        if len(face_pts) > 0:
            fsel = rng.choice(len(face_pts), size=min(3000, len(face_pts)), replace=False)
            pivot_f = np.array(info["head_center"])
            face_sym = best_mirror_symmetry_canonical(bvh, vw, face_pts[fsel], info["head_center_x"], pivot_f, to_can)
        else:
            face_sym = {}
        res["face_3d_symmetry"] = face_sym
        res["face_3d_symmetry_p95_mm"] = face_sym.get("p95_mm")
        info["mirror_cx"] = face_sym.get("plane_x_m", info["head_center_x"])
        info["mirror_yaw_deg"] = float(face_sym.get("plane_yaw_deg", 0.0))
        face_mask_w = np.zeros(len(vw), dtype=bool)
        idx_head = np.flatnonzero(hmask)
        face_mask_w[idx_head[front_half]] = True
        lap = umbrella_laplacian_mm(vw, tw, face_mask_w)
        res["face_laplacian_umbrella_p90_mm"] = round(float(np.percentile(lap, 90)), 4) if len(lap) else None
        hf = face_heightfield_metrics(bvh, info, to_can)
        res["face_heightfield"] = hf
        res["face_laplacian_roughness_p90"] = hf.get("face_laplacian_roughness_p90")
        res["face_depth_mirror_p95_mm"] = hf.get("face_depth_mirror_p95_mm")
        res["evaluated"] = True
        res["hands_found"] = sorted((info.get("hands") or {}).keys())
        if render:
            rr = render_roi_tiles(mesh_objs, info, out_dir, samples=samples)
            res["roi_dir"] = rr["roi_dir"]
            fs = assemble_face_strip(rr["tiles"], res, out_dir, status_color)
            hs = assemble_hand_strip(rr["tiles"], out_dir)
            res["face_roi_strip_path"] = str(fs) if fs else ""
            res["hand_roi_strip_path"] = str(hs) if hs else ""
    info.pop("head_vert_mask_world", None)
    res["regions"] = {k: v for k, v in info.items() if k not in ("to_canonical",)}
    return res


def best_mirror_symmetry_canonical(bvh, vw, pts_can, cx0, pivot_can, to_can) -> dict[str, Any]:
    """Mirror search in canonical space; BVH lives in world space."""
    from_can = to_can.T

    class _Wrap:
        def find_nearest(self, q):
            qw = from_can @ np.array(q)
            return bvh.find_nearest(Vector(qw))

    return best_mirror_symmetry(_Wrap(), pts_can, cx0, pivot_can)
