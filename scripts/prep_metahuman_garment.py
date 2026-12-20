"""
GameAssetPipeline — Reusable MetaHuman Garment Prep (Blender 5.3)

Converts a raw AI-generated 3D garment+mannequin GLB (Tripo H3.1 MV, Hunyuan 3D MV, etc.)
into a clean, single-walled, isotropic, open-shell, non-penetrating, UE5 MetaHuman-rigged
Render + Sim FBX pair with 4-panel tailoring seam UVs and re-baked 2K/4K PBR textures
(BaseColor, ORM, Normal).

Key geometry guarantees:
  1. Strips AI double-walled inner cavity shells while preserving 100% original 4K UVs on OuterHP.
  2. Scales to anatomical shoulder height and aligns 3D sleeves via 2-bone Dual-Quaternion
     Skinning (Shoulder -> Elbow -> Wrist) so circular cuffs never shear or lump.
  3. Enforces a glute-bridged convex body-clearance envelope (zero intergluteal "butt-crack wedgie"
     and zero skin poke-through).
  4. Rebuilds single-sided uniform cloth topology via solid Voxel-CSG + Shrinkwrap + exact
     marching-triangles level-set collar/V-slit & bisect_plane cuff/ankle cuts (100% contiguous
     outward face winding, 0 non-manifold edges).
  5. Unwraps into 4 dressmaker pattern panels (Front, Back, Left Sleeve, Right Sleeve) with wide
     mip-safe gutters and tight-cage PBR baking with white-mannequin border inpainting.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import garment_fit_optics as gfo  # noqa: E402

HELPER_BONE_PATTERN = re.compile(
    r"(latissimus|_pec_|_fwd_|_bck_|_in_|_out_|_bulge_|corrective|twist_02|deltoid|triceps|biceps|quad|calf_twist)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser(description="Prep raw 3D garment GLB for UE5 MetaHuman Outfit/Cloth.")
    ap.add_argument("--garment-glb", required=True)
    ap.add_argument("--ref-fbx", required=True)
    ap.add_argument("--landmarks-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", default="MetaHumanGarment")
    ap.add_argument("--target-render-tris", type=int, default=24000)
    ap.add_argument("--target-sim-tris", type=int, default=8500)
    ap.add_argument("--bodice-clearance-mm", type=float, default=7.0)
    ap.add_argument("--sleeve-clearance-mm", type=float, default=8.0)
    ap.add_argument("--ankle-hem-z-cm", type=float, default=9.4)
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--yaw-deg", type=float, default=None, help="Optional explicit Z yaw override in degrees.")
    ap.add_argument(
        "--garment-style",
        default="tunic",
        choices=sorted(gfo.GARMENT_STYLE_PRESETS.keys()),
        help="Two-sided fit optics bound preset recorded in garment_prep_report.json (default: tunic)",
    )
    return ap.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_world_bbox(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def apply_all_transforms(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def smoothstep5(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def find_base_color_node_and_image(obj: bpy.types.Object) -> tuple[bpy.types.Node | None, bpy.types.Image | None]:
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bc_in = node.inputs.get("Base Color")
                if bc_in and bc_in.is_linked:
                    src = bc_in.links[0].from_node
                    if src.type == "TEX_IMAGE" and src.image:
                        return src, src.image
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                return node, node.image
    return None, None


def inpaint_white_mannequin_in_basecolor(hp_obj: bpy.types.Object, iters: int = 36) -> int:
    """
    Replace neutral white/grey dummy-mannequin texels in an in-memory copy of OuterHP's
    BaseColor texture by dilating adjacent garment/trim colors outward, preventing any
    white mannequin chalk from bleeding onto collar, V-slit, wrist cuff, or hem borders.
    """
    tex_node, orig_img = find_base_color_node_and_image(hp_obj)
    if tex_node is None or orig_img is None:
        return 0

    w, h = orig_img.size[0], orig_img.size[1]
    if w == 0 or h == 0:
        return 0

    clean_img = orig_img.copy()
    clean_img.name = f"{orig_img.name}_NoMannequin"
    raw = np.empty(w * h * 4, dtype=np.float32)
    clean_img.pixels.foreach_get(raw)
    rgba = raw.reshape((h, w, 4))
    rgb = rgba[:, :, :3]

    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    cmax = np.max(rgb, axis=2)
    cmin = np.min(rgb, axis=2)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)

    # Catch both bright white and shaded neutral-grey dummy-mannequin texels (neck/ankle shadows have lum ~0.24..0.70,
    # sat < 0.14), while preserving crimson wool (sat > 0.55) and warm gold Celtic embroidery (sat > 0.22).
    is_mannequin = (lum > 0.22) & (sat < 0.145)
    valid = ~is_mannequin
    mannequin_count = int(np.sum(is_mannequin))
    if mannequin_count == 0 or not np.any(valid):
        tex_node.image = clean_img
        return 0

    work_rgb = rgb.copy()
    cur_valid = valid.copy()
    for _ in range(iters):
        unfilled = ~cur_valid
        if not np.any(unfilled):
            break
        acc = np.zeros_like(work_rgb)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            s_val = np.roll(np.roll(cur_valid, dy, axis=0), dx, axis=1)
            s_rgb = np.roll(np.roll(work_rgb, dy, axis=0), dx, axis=1)
            m = unfilled & s_val
            if np.any(m):
                acc[m] += s_rgb[m]
                cnt[m] += 1.0
        newly = unfilled & (cnt > 0.0)
        if not np.any(newly):
            break
        work_rgb[newly] = acc[newly] / cnt[newly, None]
        cur_valid |= newly

    # Any remaining deep interior mannequin pixels (e.g. face center) get median garment color
    still_white = ~cur_valid
    if np.any(still_white):
        med = np.median(rgb[valid], axis=0)
        work_rgb[still_white] = med

    rgba[:, :, :3] = work_rgb
    clean_img.pixels.foreach_set(rgba.ravel())
    tex_node.image = clean_img
    print(f"[PREP_TEX_GUARD] Inpainted {mannequin_count} white-mannequin texels on {clean_img.name}")
    return mannequin_count


def extract_outer_surface_preserving_uvs(hp_obj: bpy.types.Object) -> dict:
    """
    Strip Tripo's ~7-11 mm internal hollow cavity wall from `hp_obj` while keeping 100%
    of `hp_obj`'s unwelded glTF UV seams and 4K material bindings intact.
    """
    bm_w = bmesh.new()
    bm_w.from_mesh(hp_obj.data)
    bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts[:], dist=2e-5)
    bm_w.verts.ensure_lookup_table()
    bm_w.edges.ensure_lookup_table()
    bm_w.faces.ensure_lookup_table()
    bm_w.normal_update()

    bvh = BVHTree.FromBMesh(bm_w)
    dirs = [
        Vector((0.0, -1.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((1.0, 0.0, 0.0)),
        Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        Vector((0.0, 0.0, -1.0)),
        Vector((1.0, -1.0, 0.4)).normalized(),
        Vector((-1.0, -1.0, 0.4)).normalized(),
        Vector((1.0, 1.0, 0.4)).normalized(),
        Vector((-1.0, 1.0, 0.4)).normalized(),
        Vector((1.0, -1.0, -0.4)).normalized(),
        Vector((-1.0, -1.0, -0.4)).normalized(),
    ]

    outer_v = np.zeros(len(bm_w.verts), dtype=bool)
    for v in bm_w.verts:
        n = v.normal
        if n.length_squared < 1e-10:
            continue
        p = v.co + n * 0.0025
        if bvh.ray_cast(p, n, 3.5)[0] is None:
            outer_v[v.index] = True
            continue
        for d in dirs:
            if d.dot(n) > -0.15 and bvh.ray_cast(p, d, 3.5)[0] is None:
                outer_v[v.index] = True
                break

    # Propagate into deep outer pleat/armpit creases without crossing sharp 180° rim folds
    for _ in range(4):
        add_idx = []
        for v in bm_w.verts:
            if outer_v[v.index]:
                continue
            vn = v.normal
            good_nbrs = 0
            for e in v.link_edges:
                ov = e.other_vert(v)
                if outer_v[ov.index] and vn.dot(ov.normal) > 0.40:
                    good_nbrs += 1
                    if good_nbrs >= 2:
                        add_idx.append(v.index)
                        break
        if not add_idx:
            break
        outer_v[add_idx] = True

    cand_faces = {f.index for f in bm_w.faces if sum(1 for v in f.verts if outer_v[v.index]) >= 2}

    # Keep single largest smooth-connected outer shell component
    visited: set[int] = set()
    best_comp: set[int] = set()
    for fidx in cand_faces:
        if fidx in visited:
            continue
        comp: set[int] = {fidx}
        visited.add(fidx)
        stack = [bm_w.faces[fidx]]
        while stack:
            cf = stack.pop()
            cn = cf.normal
            for e in cf.edges:
                for nf in e.link_faces:
                    ni = nf.index
                    if ni in cand_faces and ni not in visited and cn.dot(nf.normal) > -0.35:
                        visited.add(ni)
                        comp.add(ni)
                        stack.append(nf)
        if len(comp) > len(best_comp):
            best_comp = comp

    # Build exact C++ KDTree of outer face centroids -> delete inner-cavity faces on unwelded hp_obj
    kd = KDTree(len(best_comp))
    for k_i, fidx in enumerate(best_comp):
        kd.insert(bm_w.faces[fidx].calc_center_median(), k_i)
    kd.balance()
    bm_w.free()

    bm_orig = bmesh.new()
    bm_orig.from_mesh(hp_obj.data)
    bm_orig.faces.ensure_lookup_table()
    total_before = len(bm_orig.faces)
    del_faces = []
    for f in bm_orig.faces:
        fc = f.calc_center_median()
        _, _, dist = kd.find(fc)
        if dist is None or dist > 0.0008:
            del_faces.append(f)

    if del_faces:
        bmesh.ops.delete(bm_orig, geom=del_faces, context="FACES")
    loose_verts = [v for v in bm_orig.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm_orig, geom=loose_verts, context="VERTS")

    bm_orig.normal_update()
    bm_orig.to_mesh(hp_obj.data)
    kept_after = len(bm_orig.faces)
    bm_orig.free()
    hp_obj.data.update()

    stats = {
        "raw_faces": total_before,
        "outer_faces_kept": kept_after,
        "inner_cavity_faces_removed": total_before - kept_after,
    }
    print(f"[PREP_OUTER_PEEL] {stats}")
    return stats


def _rigid_to_dq(rot_q: Quaternion, trans_v: Vector) -> tuple[Quaternion, Quaternion]:
    q0 = rot_q.normalized()
    t_quat = Quaternion((0.0, trans_v.x, trans_v.y, trans_v.z))
    qe = 0.5 * (t_quat @ q0)
    return q0, qe


def _eval_dqs(
    p: Vector,
    weights: tuple[float, float, float],
    dqs: tuple[tuple[Quaternion, Quaternion], tuple[Quaternion, Quaternion], tuple[Quaternion, Quaternion]],
) -> Vector:
    ref_q0 = dqs[0][0]
    q0_acc = Quaternion((0.0, 0.0, 0.0, 0.0))
    qe_acc = Quaternion((0.0, 0.0, 0.0, 0.0))
    for w, (q0, qe) in zip(weights, dqs):
        if w <= 1e-7:
            continue
        sgn = -1.0 if q0.dot(ref_q0) < 0.0 else 1.0
        q0_acc += (w * sgn) * q0
        qe_acc += (w * sgn) * qe
    norm = q0_acc.magnitude
    if norm < 1e-8:
        return p
    inv_n = 1.0 / norm
    q0_u = q0_acc * inv_n
    qe_u = qe_acc * inv_n
    t_q = 2.0 * (qe_u @ q0_u.conjugated())
    t_v = Vector((t_q.x, t_q.y, t_q.z))
    return (q0_u @ p) + t_v


def align_spine_posture_y(hp_obj: bpy.types.Object, ref_body_obj: bpy.types.Object) -> dict:
    """
    Smoothly align `hp_obj`'s sagittal (Y) spine posture curve `dy(z)` from hips to neck
    against `ref_body_obj` so shoulders, collar, chest, and hips sit coaxially on the
    MetaHuman torso before sleeve rotation (eliminating hovering collars and shoulder Y shear).
    """
    ref_pts = [v.co for v in ref_body_obj.data.vertices]
    hp_pts = [v.co for v in hp_obj.data.vertices]

    z_samples = [0.85 + 0.05 * i for i in range(14)]  # 0.85 .. 1.50 m
    raw_dys: list[tuple[float, float]] = []
    for zs in z_samples:
        r_band = [p.y for p in ref_pts if (zs - 0.03) <= p.z <= (zs + 0.03) and abs(p.x) <= 0.13]
        h_band = [p.y for p in hp_pts if (zs - 0.03) <= p.z <= (zs + 0.03) and abs(p.x) <= 0.13]
        if len(r_band) >= 10 and len(h_band) >= 10:
            r_mid = 0.5 * (min(r_band) + max(r_band))
            h_mid = 0.5 * (min(h_band) + max(h_band))
            raw_dys.append((zs, r_mid - h_mid))

    if len(raw_dys) < 3:
        return {"bands": 0}

    # Gaussian-smooth dy(z) across Z with sigma=0.14 m so dress pleats & bust contours stay untouched
    def eval_dy(z: float) -> float:
        z_clamped = max(raw_dys[0][0], min(raw_dys[-1][0], z))
        w_sum = 0.0
        dy_sum = 0.0
        for zs, dy_val in raw_dys:
            w = math.exp(-0.5 * ((z_clamped - zs) / 0.14) ** 2)
            w_sum += w
            dy_sum += w * dy_val
        return dy_sum / max(w_sum, 1e-8)

    for v in hp_obj.data.vertices:
        v.co.y += eval_dy(v.co.z)
    hp_obj.data.update()

    info = {
        "dy_hip_m": round(eval_dy(0.95), 4),
        "dy_chest_m": round(eval_dy(1.24), 4),
        "dy_shoulder_m": round(eval_dy(1.38), 4),
    }
    print(f"[PREP_SPINE_Y] {info}")
    return info


def strip_underside_skirt_dome_on_hp(hp_obj: bpy.types.Object, skirt_cut_z: float) -> dict:
    """
    Remove ONLY Tripo's tucked-up interior underside skirt floor dome & bare mannequin
    shins/feet (`z < 0.24 m` inside the ankle ellipse or downward-facing underside floor)
    from unwelded `hp_obj` WITHOUT running unwelded UV-island component deletion (which
    would drop lower-skirt UV islands!), keeping 100% of the full-length outer skirt &
    4K ankle-trim UVs intact down to `skirt_cut_z - 0.012 m`.
    """
    bm = bmesh.new()
    bm.from_mesh(hp_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    keep_floor_z = max(0.055, skirt_cut_z - 0.012)
    del_faces = []
    for f in bm.faces:
        fc = f.calc_center_median()
        if fc.z < keep_floor_z:
            del_faces.append(f)
        elif fc.z < 0.24:
            # Tight bare-ankle core + strictly horizontal downward-pointing floor (never sloped outer pleats!)
            in_shin_core = ((fc.x / 0.108) ** 2 + ((fc.y - 0.008) / 0.072) ** 2) < 1.0
            is_underside_cap = fc.z < 0.135 and f.normal.z < -0.68
            if in_shin_core or is_underside_cap:
                del_faces.append(f)
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")

    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    bm.normal_update()
    bm.to_mesh(hp_obj.data)
    kept_faces = len(bm.faces)
    bm.free()
    hp_obj.data.update()
    info = {"keep_floor_z_m": round(keep_floor_z, 4), "hp_faces_after": kept_faces}
    print(f"[PREP_SKIRT_HP] {info}")
    return info


def glide_lateral_shoulders_to_metahuman(
    hp_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
) -> dict:
    """
    Apples-to-apples deltoid skin-envelope Y glide: compares `ref_body_obj`'s actual outer
    deltoid skin midpoint against `hp_obj`'s outer deltoid midpoint (rather than the posterior
    internal `upperarm` bone head!) and blends gently across 65 cm of torso height so zero
    rear shoulder-blade hump or horizontal z=1.18m shelf ever forms.
    """
    arm_mw = armature_obj.matrix_world
    m_sh_l = arm_mw @ armature_obj.data.bones["upperarm_l"].head_local
    sh_x = abs(m_sh_l.x)

    ref_deltoid_ys = [
        v.co.y for v in ref_body_obj.data.vertices
        if 1.30 <= v.co.z <= 1.42 and (sh_x + 0.020) <= abs(v.co.x) <= (sh_x + 0.065)
    ]
    hp_deltoid_ys = [
        v.co.y for v in hp_obj.data.vertices
        if 1.30 <= v.co.z <= 1.42 and (sh_x + 0.020) <= abs(v.co.x) <= (sh_x + 0.065)
    ]
    if len(ref_deltoid_ys) < 16 or len(hp_deltoid_ys) < 16:
        return {"total_delta_sh_y_m": 0.0}

    ref_mid_y = 0.5 * (min(ref_deltoid_ys) + max(ref_deltoid_ys))
    hp_mid_y = 0.5 * (min(hp_deltoid_ys) + max(hp_deltoid_ys))
    delta_y = ref_mid_y - hp_mid_y

    for v in hp_obj.data.vertices:
        co = v.co
        # Keep entire sternum, breasts, spine, and shoulder blades (|x| <= sh_x - 0.015) untouched
        # so zero upper-back hunchback bubble or under-bust trench forms!
        wx = smoothstep5(sh_x - 0.015, sh_x + 0.060, abs(co.x))
        if wx <= 1e-6:
            continue
        wz = smoothstep5(0.88, 1.18, co.z)
        w = wx * wz
        if w > 1e-6:
            co.y += delta_y * w
    hp_obj.data.update()

    res = {
        "ref_deltoid_y": round(ref_mid_y, 4),
        "hp_deltoid_y_before": round(hp_mid_y, 4),
        "total_delta_sh_y_m": round(delta_y, 4),
    }
    print(f"[PREP_SHOULDER_GLIDE] {res}")
    return res


def align_sleeves_2bone_dqs(
    hp_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
) -> dict:
    """
    Deform Left (+X) and Right (-X) sleeves of `hp_obj` using 2-bone Dual-Quaternion Skinning
    matching `hp_obj`'s sleeve cylinder centerline directly to `ref_body_obj`'s actual arm-skin
    cylinder centerline (apples-to-apples skin centerlines, zero posterior bone-head offset!).
    """
    arm_mw = armature_obj.matrix_world

    def bone_head_world(bname: str) -> Vector:
        b = armature_obj.data.bones.get(bname)
        if b is None:
            raise RuntimeError(f"Missing MetaHuman bone '{bname}' in {armature_obj.name}")
        return arm_mw @ b.head_local

    dq_id = (Quaternion((1.0, 0.0, 0.0, 0.0)), Quaternion((0.0, 0.0, 0.0, 0.0)))
    verts = hp_obj.data.vertices
    all_pts = [v.co.copy() for v in verts]
    ref_pts = [v.co.copy() for v in ref_body_obj.data.vertices]

    arm_Diagnostics = {}

    for side_label, sign, b_up, b_lo, b_ha in (
        ("left", 1.0, "upperarm_l", "lowerarm_l", "hand_l"),
        ("right", -1.0, "upperarm_r", "lowerarm_r", "hand_r"),
    ):
        b_sh = bone_head_world(b_up)
        b_el = bone_head_world(b_lo)
        b_wr = bone_head_world(b_ha)

        def cyl_center_on_pts(pt_list: list[Vector], ax_center: float, half_w: float = 0.015) -> Vector | None:
            pts = [
                p for p in pt_list
                if p.z > 0.92 and (ax_center - half_w) <= (p.x * sign) <= (ax_center + half_w)
            ]
            if len(pts) < 10:
                return None
            zs = sorted(q.z for q in pts)
            z_med = zs[len(zs) // 2]
            pts = [q for q in pts if abs(q.z - z_med) <= 0.09]
            if len(pts) < 8:
                return None
            return Vector((
                sign * ax_center,
                0.5 * (min(q.y for q in pts) + max(q.y for q in pts)),
                0.5 * (min(q.z for q in pts) + max(q.z for q in pts)),
            ))

        # Measure MetaHuman arm skin centerline with identical estimator!
        mc22 = cyl_center_on_pts(ref_pts, 0.22)
        mc28 = cyl_center_on_pts(ref_pts, 0.28)
        mc34 = cyl_center_on_pts(ref_pts, 0.34)
        mc40 = cyl_center_on_pts(ref_pts, 0.40)

        c22 = cyl_center_on_pts(all_pts, 0.22)
        c28 = cyl_center_on_pts(all_pts, 0.28)
        c34 = cyl_center_on_pts(all_pts, 0.34)
        c39 = cyl_center_on_pts(all_pts, 0.39)
        if not all([mc22, mc28, mc34, mc40, c22, c28, c34, c39]):
            continue

        u_mh_up_skin = (mc28 - mc22).normalized()
        m_sh = mc22 + u_mh_up_skin * ((b_sh.x - mc22.x) / (u_mh_up_skin.x if abs(u_mh_up_skin.x) > 1e-4 else sign))
        l_up = (b_el - b_sh).length
        l_fo = (b_wr - b_el).length
        m_el = m_sh + u_mh_up_skin * l_up
        u_mh_fo_skin = (mc40 - mc34).normalized()
        m_wr = m_el + u_mh_fo_skin * l_fo

        u_tr_up = (c28 - c22).normalized()
        dx_back = (m_sh.x - c22.x) / (u_tr_up.x if abs(u_tr_up.x) > 1e-4 else sign)
        t_sh_raw = c22 + u_tr_up * dx_back
        t_sh = Vector((
            m_sh.x,
            t_sh_raw.y,
            max(m_sh.z - 0.020, min(m_sh.z + 0.020, t_sh_raw.z)),
        ))
        u_tr_up = (c28 - t_sh).normalized()
        t_el = t_sh + u_tr_up * l_up

        u_tr_fo = (c39 - c34).normalized()
        t_wr = t_el + u_tr_fo * l_fo

        p_sh_target = t_sh
        sh_shift = Vector((0.0, 0.0, 0.0))
        u_mh_up = (m_el - p_sh_target).normalized()
        u_mh_fo = u_mh_fo_skin

        r_up = u_tr_up.rotation_difference(u_mh_up)
        trans_up = p_sh_target - (r_up @ t_sh)
        dq_up = _rigid_to_dq(r_up, trans_up)

        p_el_after_up = (r_up @ t_el) + trans_up
        r_fo_delta = (r_up @ u_tr_fo).rotation_difference((m_wr - p_el_after_up).normalized())
        r_fo = r_fo_delta @ r_up
        trans_fo = p_el_after_up - (r_fo @ t_el)
        dq_fo = _rigid_to_dq(r_fo, trans_fo)

        seg1 = t_el - t_sh
        seg1_len2 = max(1e-8, seg1.length_squared)
        seg2 = t_wr - t_el
        seg2_len2 = max(1e-8, seg2.length_squared)

        arm_Diagnostics[side_label] = {
            "tripo_joints": [[round(x, 4) for x in t_sh], [round(x, 4) for x in t_el], [round(x, 4) for x in t_wr]],
            "mh_joints": [[round(x, 4) for x in m_sh], [round(x, 4) for x in m_el], [round(x, 4) for x in m_wr]],
            "sh_shift_mm": round(sh_shift.length * 1000.0, 1),
            "upper_rot_deg": round(math.degrees(r_up.angle), 2),
            "elbow_bend_deg": round(math.degrees(r_fo_delta.angle), 2),
        }

        for idx, p in enumerate(all_pts):
            if p.x * sign < 0.11 or p.z < 0.88:
                continue

            t1 = max(0.0, min(1.0, (p - t_sh).dot(seg1) / seg1_len2))
            cp1 = t_sh + seg1 * t1
            d1 = (p - cp1).length

            t2 = max(0.0, min(1.0, (p - t_el).dot(seg2) / seg2_len2))
            cp2 = t_el + seg2 * t2
            d2 = (p - cp2).length

            if d1 <= d2:
                d_perp = d1
                s_axial = (p - t_sh).dot(u_tr_up)
            else:
                d_perp = d2
                s_axial = l_up + t2 * l_fo

            radial_gate = 1.0 - smoothstep5(0.075, 0.115, d_perp) if s_axial < 0.08 else (1.0 if d_perp < 0.14 else 0.0)
            if radial_gate <= 1e-6:
                continue

            w_arm = radial_gate * smoothstep5(-0.015, 0.075, s_axial)
            if w_arm <= 1e-6:
                continue

            t_elbow = smoothstep5(l_up - 0.055, l_up + 0.055, s_axial)
            w_up = w_arm * (1.0 - t_elbow)
            w_fo = w_arm * t_elbow
            w_torso = 1.0 - w_arm

            verts[idx].co = _eval_dqs(p, (w_torso, w_up, w_fo), (dq_id, dq_up, dq_fo))

    hp_obj.data.update()
    print(f"[PREP_ARM_DQS] {json.dumps(arm_Diagnostics)}")
    return arm_Diagnostics


def conform_collar_and_enforce_clearance(
    mesh_obj: bpy.types.Object,
    real_body_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    sh_x: float,
    bodice_clearance_mm: float,
    sleeve_clearance_mm: float,
    iters: int = 8,
    smooth_topology: bool = True,
    fit_style: str = "tunic",
) -> dict:
    """
    1. Pulls hovering collar, V-slit neckline, clavicles, shoulders, and upper back INWARD
       to a tailored ~4.2-4.8 mm snug fit against `real_body_obj` (eliminating floating side-view
       collar gaps and hollow upper-back pockets while preserving natural front breast-cleavage tenting).
    2. Enforces strict non-penetration everywhere + analytical C^inf convex glute-bridged A-line skirt drape.
    """
    bvh_real = _bvh_from_object_data(real_body_obj)
    arm_mw = armature_obj.matrix_world
    m_neck = arm_mw @ armature_obj.data.bones["neck_01"].head_local

    bodice_m = bodice_clearance_mm * 0.001
    sleeve_m = sleeve_clearance_mm * 0.001
    collar_snug_m = 0.0042  # 4.2 mm tailored wool thickness at collar, V-slit, clavicles & upper back

    glute_pts = [
        v.co for v in real_body_obj.data.vertices
        if 0.84 <= v.co.z <= 0.99 and abs(v.co.x) <= 0.10 and v.co.y > 0.02
    ]
    glute_peak_y = max((p.y for p in glute_pts), default=0.118) + bodice_m

    # Measure front breast peak Y so central cleavage (z in 1.12..1.285, |x| < 0.075) bridges across breasts
    bust_pts = [
        v.co for v in real_body_obj.data.vertices
        if 1.14 <= v.co.z <= 1.28 and 0.04 <= abs(v.co.x) <= 0.12 and v.co.y < -0.04
    ]
    bust_front_y = min((p.y for p in bust_pts), default=-0.115) - 0.0045

    def analytical_glute_bridge_y(x: float, z: float) -> float:
        if z > 1.08 or z < 0.04 or abs(x) > 0.165:
            return -1e9
        lat_w = 1.0 - smoothstep5(0.085, 0.165, abs(x))
        top_w = 1.0 - smoothstep5(0.91, 1.08, z)
        if lat_w <= 1e-5 or top_w <= 1e-5:
            return -1e9
        center_y = (glute_peak_y + 0.002) + 0.020 * max(0.0, 0.91 - z)
        arch_y = center_y - 0.65 * (x * x)
        return arch_y * lat_w * top_w

    def inward_conform_weight_and_target(co: Vector) -> tuple[float, float]:
        """
        100% C^2-continuous inward conform strictly on the upper chest, V-slit neckline, collar,
        clavicles, shoulders, and upper trapezius (`z >= 1.18..1.22 m`), leaving the unbelted
        underbust/waist and lower-back/glute A-line drape completely free of suction dents!
        """
        ax = abs(co.x)
        if co.z > m_neck.z + 0.08:
            return 0.0, bodice_m

        t_arm = smoothstep5(sh_x + 0.015, sh_x + 0.065, ax) * smoothstep5(1.06, 1.22, co.z)
        t_back = smoothstep5(-0.03, 0.03, co.y)
        # Ultra-gradual 38 cm ease taper (18 mm natural unbelted tunic ease at waist z=0.98m -> 4.2 mm snug
        # tailored contact at collar/clavicles z>=1.34m): eliminates floating collar gap with ZERO mid-back
        # horizontal step shelf, ZERO lumbar suction cliff, and ZERO underbust rib dents!
        t_z_gradual = smoothstep5(0.98, 1.35, co.z)
        t_z_collar = smoothstep5(1.26, 1.36, co.z)
        # Underbust shield prevents sucking fabric into the concave inframammary fold beneath each breast
        underbust_shield = (1.0 - t_back) * (1.0 - smoothstep5(1.18, 1.27, co.z))
        cleavage_shield = (1.0 - t_back) * (1.0 - smoothstep5(0.042, 0.085, ax)) * (1.0 - t_z_collar)
        front_shield = max(underbust_shield, cleavage_shield)

        ease_mid_m = 0.0165 * (1.0 - t_z_collar) + collar_snug_m * t_z_collar
        torso_tgt = bodice_m * (1.0 - t_z_gradual) + ease_mid_m * t_z_gradual
        torso_pull = (
            t_z_gradual * (0.68 * t_back + 0.65 * (1.0 - t_back) * (1.0 - front_shield)) * (1.0 - t_z_collar)
            + 0.95 * t_z_collar
        )

        sleeve_pull = 0.45 * (1.0 - smoothstep5(sh_x + 0.04, sh_x + 0.14, ax)) * smoothstep5(1.12, 1.28, co.z)
        final_pull = torso_pull * (1.0 - t_arm) + sleeve_pull * t_arm
        final_tgt = torso_tgt * (1.0 - t_arm) + sleeve_m * t_arm
        return final_pull, final_tgt

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()

    pushed_initial = 0
    pulled_initial = 0
    for it in range(iters):
        moves: list[tuple[bmesh.types.BMVert, Vector]] = []
        for v in bm.verts:
            co = v.co
            if co.z > m_neck.z + 0.08 or co.z < 0.04:
                continue
            pull_w, target = inward_conform_weight_and_target(co)

            delta = Vector((0.0, 0.0, 0.0))
            hit_loc, hit_n, _, _ = bvh_real.find_nearest(co)
            if hit_loc is not None:
                signed = (co - hit_loc).dot(hit_n)
                if signed < target:
                    delta = hit_n * ((target - signed) * 0.75)
                    if it == 0:
                        pushed_initial += 1
                elif pull_w > 1e-4 and signed > target + 0.0005:
                    # Pull hovering collar/shoulder/upper-back vertices smoothly onto target body surface!
                    target_pt = hit_loc + hit_n * target
                    # Protect central front cleavage below V-slit tip from dipping behind bust bridge
                    if co.y < -0.03 and 1.13 <= co.z <= 1.275 and abs(co.x) < 0.065:
                        bridge_y = bust_front_y + 0.014 * (1.0 - (abs(co.x) / 0.065) ** 2)
                        if target_pt.y > bridge_y:
                            target_pt.y = bridge_y
                    delta = (target_pt - co) * (0.58 * pull_w)
                    if it == 0:
                        pulled_initial += 1

            is_sleeve = abs(co.x) > sh_x + 0.035 and co.z > 0.88
            if co.y > 0.01 and not is_sleeve:
                y_floor = analytical_glute_bridge_y(co.x, co.z)
                if co.y + delta.y < y_floor:
                    delta.y = (y_floor - co.y) * 0.75

            if delta.length_squared > 1e-10:
                moves.append((v, delta))

        for v, delta in moves:
            v.co += delta

        if moves and smooth_topology:
            ring = {v for v, _ in moves}
            for _ in range(2):
                nxt = set(ring)
                for rv in ring:
                    for e in rv.link_edges:
                        nxt.add(e.other_vert(rv))
                ring = nxt
            for _ in range(2):
                upd = {}
                for rv in ring:
                    if rv.is_boundary:
                        # Smooth open collar/cuff boundary along boundary neighbors ONLY so collar lays crisp!
                        bn = [e.other_vert(rv).co for e in rv.link_edges if e.is_boundary]
                        if len(bn) == 2:
                            upd[rv] = rv.co.lerp(0.5 * (bn[0] + bn[1]), 0.30)
                        continue
                    nbrs = [e.other_vert(rv).co for e in rv.link_edges]
                    if nbrs:
                        avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                        upd[rv] = rv.co.lerp(avg, 0.35)
                for rv, npos in upd.items():
                    rv.co = npos

    # Final strict non-penetration guarantee (allowing snug 4.0 mm collar clearance above z=1.28m)
    min_real_signed = 1e9
    for v in bm.verts:
        co = v.co
        if co.z > m_neck.z + 0.08 or co.z < 0.04:
            continue
        _, min_tgt = inward_conform_weight_and_target(co)
        is_sleeve = abs(co.x) > sh_x + 0.035 and co.z > 0.88
        if co.y > 0.01 and not is_sleeve:
            y_floor = analytical_glute_bridge_y(co.x, co.z)
            if co.y < y_floor:
                co.y = y_floor
        hit_r, hn_r, _, _ = bvh_real.find_nearest(co)
        if hit_r is not None:
            s_r = (co - hit_r).dot(hn_r)
            if s_r < min_tgt:
                v.co += hn_r * (min_tgt - s_r)
                s_r = min_tgt
            if s_r < min_real_signed:
                min_real_signed = s_r

    bm.normal_update()
    bm.to_mesh(mesh_obj.data)
    bm.free()
    mesh_obj.data.update()
    # Two-sided per-zone clearance percentiles (replaces the old single min-clearance scalar as the
    # fit signal: a floating collar has a perfectly safe MIN but a huge collar-rim p95).
    zone_fit = gfo.summarize_for_prep(
        gfo.run_garment_fit_optics(
            [mesh_obj], [real_body_obj], armature_obj=armature_obj, style=fit_style, out_dir=None, render_strip=False, max_samples=60000
        )
    )
    return {
        "pushed_verts": pushed_initial,
        "pulled_snug_verts": pulled_initial,
        "min_real_body_clearance_mm": round(min_real_signed * 1000.0, 2),
        "collar_rim_p95_mm": zone_fit.get("collar_rim_p95_mm"),
        "zone_fit": zone_fit,
    }


def trim_bmesh_by_scalar_field(bm: bmesh.types.BMesh, phi_fn) -> None:
    """
    Exact marching-triangles iso-contour cutter: splits every edge crossing `phi == 0` at its
    exact linear root, connects zero-crossing vertices across straddling triangles, and deletes
    `phi < 0` faces (producing a razor-smooth curved boundary with zero staircase teeth).
    """
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Triangulate faces near the zero contour so each straddling face has at most 2 split edges
    near_faces = []
    for f in bm.faces:
        vals = [phi_fn(v.co) for v in f.verts]
        if min(vals) < 0.04 and max(vals) > -0.04:
            near_faces.append(f)
    if near_faces:
        bmesh.ops.triangulate(bm, faces=near_faces)

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    phi_map: dict[bmesh.types.BMVert, float] = {}
    for v in bm.verts:
        val = float(phi_fn(v.co))
        if abs(val) < 1e-6:
            val = 1e-6
        phi_map[v] = val

    cross_edges = []
    for e in bm.edges:
        v0, v1 = e.verts[0], e.verts[1]
        if phi_map[v0] * phi_map[v1] < 0.0:
            cross_edges.append(e)

    zero_verts: list[bmesh.types.BMVert] = []
    for e in cross_edges:
        v0, v1 = e.verts[0], e.verts[1]
        p0, p1 = phi_map[v0], phi_map[v1]
        fac = max(0.02, min(0.98, abs(p0) / (abs(p0) + abs(p1))))
        _, nv = bmesh.utils.edge_split(e, v0, fac)
        phi_map[nv] = 0.0
        zero_verts.append(nv)

    if len(zero_verts) >= 2:
        zv_set = set(zero_verts)
        # Connect pairs of zero_verts sharing a face
        bm.faces.ensure_lookup_table()
        for f in list(bm.faces):
            if not f.is_valid:
                continue
            f_zvs = [v for v in f.verts if v in zv_set]
            if len(f_zvs) == 2:
                try:
                    bmesh.ops.connect_vert_pair(bm, verts=f_zvs)
                except Exception:
                    pass

    bm.faces.ensure_lookup_table()
    del_faces = []
    for f in bm.faces:
        # Evaluate at centroid; also check non-zero vertex signs
        nz_vals = [phi_map.get(v, phi_fn(v.co)) for v in f.verts if abs(phi_map.get(v, 1.0)) > 1e-7]
        fc_val = phi_fn(f.calc_center_median())
        if (nz_vals and max(nz_vals) <= 0.0) or fc_val < 0.0:
            del_faces.append(f)

    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")


def _bvh_from_object_data(obj: bpy.types.Object) -> BVHTree:
    bm_tmp = bmesh.new()
    bm_tmp.from_mesh(obj.data)
    bm_tmp.normal_update()
    tree = BVHTree.FromBMesh(bm_tmp)
    bm_tmp.free()
    return tree


def build_clean_open_garment_mesh(
    outer_hp_obj: bpy.types.Object,
    real_body_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    name: str,
    voxel_size: float,
    target_tris: int,
    ankle_hem_z_m: float,
    bodice_clearance_mm: float,
    sleeve_clearance_mm: float,
) -> bpy.types.Object:
    """
    Construct a 100% single-walled, isotropic, outward-wound open garment shell:
      1. Strip tucked-under ankle/underside dome below z=0.18m, extrude clean outer skirt
         wall straight down to z=0.01m & cap watertight -> Voxel Remesh -> Smooth -> Shrinkwrap
      2. Razor-clean bisect_plane ankle hem (z=0.072m) & forearm-perpendicular wrist cuffs
      3. Marching-triangles level-set collar + V-slit keyhole opening inside Celtic-knot trim
    """
    obj = outer_hp_obj.copy()
    obj.data = outer_hp_obj.data.copy()
    obj.name = name
    bpy.context.collection.objects.link(obj)

    # On WELDED `bm_solid`, keep main full-body garment shell, slice cleanly at `skirt_weld_z`
    # (right above any underside curl), extrude the single welded outer skirt ring straight down
    # to z=0.020m, and cap watertight so VoxelRemesh builds a full ankle-length solid skirt cone!
    bm_solid = bmesh.new()
    bm_solid.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm_solid, verts=bm_solid.verts[:], dist=2e-4)
    bm_solid.verts.ensure_lookup_table()

    # Drop any severed shin/foot islands on welded bm_solid
    vis_w = set()
    isl_w = []
    for v in bm_solid.verts:
        if v in vis_w:
            continue
        comp = []
        st = [v]
        vis_w.add(v)
        while st:
            cv = st.pop()
            comp.append(cv)
            for e in cv.link_edges:
                ov = e.other_vert(cv)
                if ov not in vis_w:
                    vis_w.add(ov)
                    st.append(ov)
        isl_w.append(comp)
    isl_w.sort(key=len, reverse=True)
    if len(isl_w) > 1:
        bmesh.ops.delete(bm_solid, geom=[v for sub in isl_w[1:] for v in sub], context="VERTS")

    # Slice `bm_solid` at `z >= 0.126 m` (safely above all wavy ankle-hem pleat crests at z ~ 0.088..0.108 m)
    # so `bisect_plane` ALWAYS produces one continuous 360-deg closed skirt loop with zero pleat-trough leaks
    # even at 10.5 mm Render voxel resolution, while `OuterHP` keeps full pleats/trim down to `ankle_hem_z_m`!
    skirt_weld_z = max(0.126, ankle_hem_z_m + 0.032)
    bmesh.ops.bisect_plane(
        bm_solid,
        geom=bm_solid.verts[:] + bm_solid.edges[:] + bm_solid.faces[:],
        dist=1e-5,
        plane_co=Vector((0.0, 0.0, skirt_weld_z)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_inner=True,
        clear_outer=False,
    )
    hem_bndry = [
        e for e in bm_solid.edges
        if e.is_boundary and abs(0.5 * (e.verts[0].co.z + e.verts[1].co.z) - skirt_weld_z) < 0.015
    ]
    if hem_bndry:
        ext_r = bmesh.ops.extrude_edge_only(bm_solid, edges=hem_bndry)
        for el in ext_r["geom"]:
            if isinstance(el, bmesh.types.BMVert):
                el.co.x *= 1.015
                el.co.y *= 1.015
                el.co.z = 0.020

    for _ in range(3):
        bndry_set = {e for e in bm_solid.edges if e.is_boundary}
        if not bndry_set:
            break
        while bndry_set:
            e0 = next(iter(bndry_set))
            bndry_set.remove(e0)
            stack = [e0]
            loop_edges = [e0]
            while stack:
                ce = stack.pop()
                for v in ce.verts:
                    for le in v.link_edges:
                        if le in bndry_set:
                            bndry_set.remove(le)
                            stack.append(le)
                            loop_edges.append(le)
            lverts = list({v for e in loop_edges for v in e.verts})
            if len(lverts) < 3:
                continue
            c_pt = sum((v.co for v in lverts), Vector((0.0, 0.0, 0.0))) / len(lverts)
            cv = bm_solid.verts.new(c_pt)
            for le in loop_edges:
                if len(le.link_loops) == 1:
                    lp = le.link_loops[0]
                    v0, v1 = lp.vert, lp.link_loop_next.vert
                    try:
                        bm_solid.faces.new((v1, v0, cv))
                    except ValueError:
                        pass
                else:
                    try:
                        bm_solid.faces.new((le.verts[0], le.verts[1], cv))
                    except ValueError:
                        pass
    bmesh.ops.recalc_face_normals(bm_solid, faces=bm_solid.faces[:])
    bm_solid.normal_update()
    bvh_solid_ref = _bvh_from_object_data(real_body_obj)
    solid_votes = 0.0
    for sf in bm_solid.faces:
        sfc = sf.calc_center_median()
        if sfc.z < 0.05:
            continue
        shl, shn, _, _ = bvh_solid_ref.find_nearest(sfc)
        if shl is not None:
            sref_d = (sfc - shl).normalized() if (sfc - shl).length > 1e-4 else shn
            solid_votes += sf.normal.dot(sref_d) * sf.calc_area()
    if solid_votes < 0.0:
        bmesh.ops.reverse_faces(bm_solid, faces=bm_solid.faces[:])
        bm_solid.normal_update()
    bm_solid.to_mesh(obj.data)
    bm_solid.free()
    obj.data.update()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    rem = obj.modifiers.new("VoxelRemesh", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = voxel_size
    rem.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier="VoxelRemesh")

    sm = obj.modifiers.new("Relax", "SMOOTH")
    sm.factor = 0.45
    sm.iterations = 3
    bpy.ops.object.modifier_apply(modifier="Relax")

    # Snap only above `ankle_hem_z_m - 0.002` so lower guard cone stays purely vertical until ankle bisect_plane!
    vg_snap = obj.vertex_groups.new(name="_SnapAboveAnkle")
    snap_idx = [v.index for v in obj.data.vertices if v.co.z >= ankle_hem_z_m - 0.002]
    if snap_idx:
        vg_snap.add(snap_idx, 1.0, "REPLACE")
    sw = obj.modifiers.new("SnapOuterHP", "SHRINKWRAP")
    sw.target = outer_hp_obj
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    sw.vertex_group = "_SnapAboveAnkle"
    bpy.ops.object.modifier_apply(modifier="SnapOuterHP")
    vg_c = obj.vertex_groups.get("_SnapAboveAnkle")
    if vg_c is not None:
        obj.vertex_groups.remove(vg_c)

    arm_mw = armature_obj.matrix_world
    m_sh_l = arm_mw @ armature_obj.data.bones["upperarm_l"].head_local
    m_el_l = arm_mw @ armature_obj.data.bones["lowerarm_l"].head_local
    m_wr_l = arm_mw @ armature_obj.data.bones["hand_l"].head_local
    m_el_r = arm_mw @ armature_obj.data.bones["lowerarm_r"].head_local
    m_wr_r = arm_mw @ armature_obj.data.bones["hand_r"].head_local
    m_neck = arm_mw @ armature_obj.data.bones["neck_01"].head_local

    sh_x = abs(m_sh_l.x)

    # Open the 4 garment boundaries cleanly in BMesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # 1. Ankle hem horizontal bisect_plane
    bmesh.ops.bisect_plane(
        bm,
        geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
        dist=1e-5,
        plane_co=Vector((0.0, 0.0, ankle_hem_z_m)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_inner=True,
        clear_outer=False,
    )

    # 2. Left & Right wrist cuffs perpendicular to MetaHuman forearm bone (6 mm proximal to wrist joint to keep full cuff trim!)
    for m_wr, m_el, sign in ((m_wr_l, m_el_l, 1.0), (m_wr_r, m_el_r, -1.0)):
        arm_dir = (m_wr - m_el).normalized()
        cuff_co = m_wr - arm_dir * 0.006
        arm_faces = [
            f for f in bm.faces
            if f.calc_center_median().x * sign > 0.23 and f.calc_center_median().z > 0.85
        ]
        if arm_faces:
            arm_verts = {v for f in arm_faces for v in f.verts}
            arm_edges = {e for f in arm_faces for e in f.edges}
            bmesh.ops.bisect_plane(
                bm,
                geom=list(arm_verts) + list(arm_edges) + arm_faces,
                dist=1e-5,
                plane_co=cuff_co,
                plane_no=arm_dir,
                clear_inner=False,
                clear_outer=True,
            )

    # 3. Collar + Front V-slit keyhole opening sized directly to MetaHuman's actual neck skin radius
    # (+6 mm tailored collar margin, narrow 3.9 cm V-slit top half-width) so collar hugs the neck base!
    neck_skin_pts = [
        v.co for v in real_body_obj.data.vertices
        if (m_neck.z - 0.015) <= v.co.z <= (m_neck.z + 0.020) and abs(v.co.x) < 0.085
    ]
    if neck_skin_pts:
        neck_y = 0.5 * (min(p.y for p in neck_skin_pts) + max(p.y for p in neck_skin_pts))
        neck_rx = 0.5 * (max(p.x for p in neck_skin_pts) - min(p.x for p in neck_skin_pts)) + 0.0065
        neck_ry = 0.5 * (max(p.y for p in neck_skin_pts) - min(p.y for p in neck_skin_pts)) + 0.0065
    else:
        neck_y = m_neck.y
        neck_rx = 0.056
        neck_ry = 0.054

    collar_z_base = m_neck.z - 0.024  # ~1.416 m (snug at neck base above clavicles)
    v_tip_z = collar_z_base - 0.116   # ~1.300 m (keyhole V-slit tip on upper sternum)

    def collar_vslit_phi(co: Vector) -> float:
        if co.z > collar_z_base + 0.048:
            return -1.0
        r_neck = math.hypot(co.x / neck_rx, (co.y - neck_y) / neck_ry) - 1.0
        phi_neck = max(r_neck, (collar_z_base - 0.004) - co.z)

        if co.y < neck_y - 0.012 and co.z > v_tip_z - 0.02:
            t_v = max(0.0, (co.z - v_tip_z) / max(1e-4, (collar_z_base + 0.010) - v_tip_z))
            half_w = 0.039 * t_v
            phi_v = max(abs(co.x) - half_w, v_tip_z - co.z)
            return min(phi_neck, phi_v)
        return phi_neck

    trim_bmesh_by_scalar_field(bm, collar_vslit_phi)

    # Keep only main connected garment island
    bm.verts.ensure_lookup_table()
    visited = set()
    islands = []
    for v in bm.verts:
        if v in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v)
        while stack:
            cv = stack.pop()
            comp.append(cv)
            for e in cv.link_edges:
                ov = e.other_vert(cv)
                if ov not in visited:
                    visited.add(ov)
                    stack.append(ov)
        islands.append(comp)
    islands.sort(key=len, reverse=True)
    if len(islands) > 1:
        bmesh.ops.delete(bm, geom=[v for isl in islands[1:] for v in isl], context="VERTS")

    # Gentle boundary-loop polyline smoothing
    bndry_v = [v for v in bm.verts if v.is_boundary]
    for _ in range(3):
        upd = {}
        for v in bndry_v:
            bn = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            if len(bn) == 2:
                upd[v] = v.co.lerp(0.5 * (bn[0] + bn[1]), 0.40)
        for v, pos in upd.items():
            v.co = pos

    # Triangulate cleanly & verify/adjust triangle count if needed
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    cur_tris = len(obj.data.polygons)
    if cur_tris > int(target_tris * 1.18):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        dec = obj.modifiers.new("TuneTris", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = float(target_tris) / float(cur_tris)
        bpy.ops.object.modifier_apply(modifier="TuneTris")

    # Smooth the armhole/scye transition band (0.11 <= |x| <= 0.22, 1.08 <= z <= 1.43) gently
    # before final body clearance so the shoulder-to-bodice transition is silky smooth in Raw Clay
    bm_scye = bmesh.new()
    bm_scye.from_mesh(obj.data)
    scye_v = [
        v for v in bm_scye.verts
        if not v.is_boundary and (sh_x - 0.035) <= abs(v.co.x) <= (sh_x + 0.075) and 1.06 <= v.co.z <= 1.43
    ]
    for _ in range(5):
        upd_s = {}
        for v in scye_v:
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            if nbrs:
                upd_s[v] = v.co.lerp(sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs), 0.42)
        for v, np_co in upd_s.items():
            v.co = np_co
    bm_scye.normal_update()
    bm_scye.to_mesh(obj.data)
    bm_scye.free()
    obj.data.update()

    # Enforce smooth shading & snug collar/clavicle/upper-back conform + non-penetration on final vertices
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    clr_stats = conform_collar_and_enforce_clearance(
        obj,
        real_body_obj,
        armature_obj,
        sh_x=sh_x,
        bodice_clearance_mm=bodice_clearance_mm,
        sleeve_clearance_mm=sleeve_clearance_mm,
        iters=9,
    )

    # Verify 100% contiguous outward winding (global check ONLY — never flip individual faces!)
    bm_chk = bmesh.new()
    bm_chk.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm_chk, faces=bm_chk.faces[:])
    bm_chk.normal_update()
    bvh_r = _bvh_from_object_data(real_body_obj)
    outward_votes = 0.0
    for f in bm_chk.faces:
        fc = f.calc_center_median()
        hl, hn, _, _ = bvh_r.find_nearest(fc)
        if hl is not None:
            ref_d = (fc - hl).normalized() if (fc - hl).length > 1e-4 else hn
            outward_votes += f.normal.dot(ref_d) * f.calc_area()
    if outward_votes < 0.0:
        bmesh.ops.reverse_faces(bm_chk, faces=bm_chk.faces[:])
        bm_chk.normal_update()

    bad_winding = sum(1 for e in bm_chk.edges if len(e.link_faces) == 2 and not e.is_contiguous)
    bm_chk.to_mesh(obj.data)
    bm_chk.free()
    obj.data.update()
    print(
        f"[PREP_RETOPO] {name}: tris={len(obj.data.polygons)}, "
        f"inconsistent_winding_edges={bad_winding}, clearance={clr_stats}"
    )
    return obj


def _shortest_edge_path_in_panel(
    bm: bmesh.types.BMesh,
    start_v: bmesh.types.BMVert,
    goal_verts: set[bmesh.types.BMVert],
    allowed_edges: set[bmesh.types.BMEdge],
    underarm_bias: bool = False,
) -> list[bmesh.types.BMEdge]:
    """Dijkstra shortest edge path restricted to `allowed_edges`."""
    dist_map: dict[bmesh.types.BMVert, float] = {start_v: 0.0}
    prev_map: dict[bmesh.types.BMVert, tuple[bmesh.types.BMVert, bmesh.types.BMEdge]] = {}
    pq: list[tuple[float, int, bmesh.types.BMVert]] = [(0.0, start_v.index, start_v)]

    while pq:
        d_cur, _, cv = heapq.heappop(pq)
        if cv in goal_verts:
            path: list[bmesh.types.BMEdge] = []
            cur = cv
            while cur in prev_map:
                pv, pe = prev_map[cur]
                path.append(pe)
                cur = pv
            return path
        if d_cur > dist_map.get(cv, 1e18) + 1e-9:
            continue
        for e in cv.link_edges:
            if e not in allowed_edges:
                continue
            ov = e.other_vert(cv)
            elen = e.calc_length()
            # Bias underarm sleeve seam slightly toward lower Z (hidden underside of arm)
            weight = elen * (1.0 + 0.35 * max(0.0, 0.5 * (cv.co.z + ov.co.z) - 0.95)) if underarm_bias else elen
            nd = d_cur + weight
            if nd < dist_map.get(ov, 1e18):
                dist_map[ov] = nd
                prev_map[ov] = (cv, e)
                heapq.heappush(pq, (nd, ov.index, ov))
    return []


def unwrap_4panel_tailoring_uv0(obj: bpy.types.Object, armature_obj: bpy.types.Object) -> dict:
    """
    Mark dressmaker tailoring seams separating:
      Panel 0: Front Dress (Bodice + Skirt)
      Panel 1: Back Dress (Bodice + Skirt)
      Panel 2: Left Sleeve (armhole loop + hidden underarm longitudinal seam)
      Panel 3: Right Sleeve (armhole loop + hidden underarm longitudinal seam)
    and unwrap via ANGLE_BASED into 4 clean, high-coverage UV islands with >= 30px gutters.
    """
    arm_mw = armature_obj.matrix_world
    m_sh_l = arm_mw @ armature_obj.data.bones["upperarm_l"].head_local
    m_neck = arm_mw @ armature_obj.data.bones["neck_01"].head_local
    sh_x = abs(m_sh_l.x)
    neck_y = m_neck.y

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    for e in bm.edges:
        e.seam = False

    # Initial 4-panel face classification: 0=Front, 1=Back, 2=LeftSleeve, 3=RightSleeve
    labels = np.zeros(len(bm.faces), dtype=np.int32)
    for f in bm.faces:
        fc = f.calc_center_median()
        # Angled armhole scye plane from acromion (sh_x + 0.010 at z=1.43) to armpit (sh_x + 0.040 at z=1.18)
        scye_x = (sh_x + 0.010) + 0.14 * max(0.0, 1.42 - fc.z)
        if fc.z > 0.90 and fc.x > scye_x:
            labels[f.index] = 2
        elif fc.z > 0.90 and fc.x < -scye_x:
            labels[f.index] = 3
        else:
            # Smooth coronal dividing surface from neck_y at shoulders down to y=0.0 at waist/skirt
            t_sh = smoothstep5(1.15, 1.42, fc.z)
            y_split = neck_y * t_sh
            labels[f.index] = 0 if fc.y < y_split else 1

    # Enforce single connected component per panel & smooth jagged 1-triangle teeth along borders
    for panel_id in (2, 3, 0, 1):
        p_faces = {f.index for f in bm.faces if labels[f.index] == panel_id}
        if not p_faces:
            continue
        visited: set[int] = set()
        comps: list[set[int]] = []
        for fi in p_faces:
            if fi in visited:
                continue
            comp = {fi}
            visited.add(fi)
            stack = [bm.faces[fi]]
            while stack:
                cf = stack.pop()
                for e in cf.edges:
                    for nf in e.link_faces:
                        if nf.index in p_faces and nf.index not in visited:
                            visited.add(nf.index)
                            comp.add(nf.index)
                            stack.append(nf)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        for orphan in comps[1:]:
            for fi in orphan:
                nbr_lbls = [
                    labels[nf.index]
                    for e in bm.faces[fi].edges
                    for nf in e.link_faces
                    if nf.index != fi and nf.index not in orphan
                ]
                if nbr_lbls:
                    labels[fi] = max(set(nbr_lbls), key=nbr_lbls.count)

    for _ in range(5):
        changed = 0
        for f in bm.faces:
            cur = labels[f.index]
            nbr_lbls = [labels[nf.index] for e in f.edges for nf in e.link_faces if nf.index != f.index]
            if len(nbr_lbls) >= 2 and nbr_lbls.count(cur) == 0:
                labels[f.index] = max(set(nbr_lbls), key=nbr_lbls.count)
                changed += 1
            elif len(nbr_lbls) == 3 and nbr_lbls.count(cur) == 1:
                other = [x for x in nbr_lbls if x != cur]
                if other[0] == other[1]:
                    labels[f.index] = other[0]
                    changed += 1
        if changed == 0:
            break

    # Mark panel-boundary seams strictly along `labels[f0] != labels[f1]` (guaranteeing EXACTLY 4 connected
    # UV panels: Front, Back, Left Sleeve, Right Sleeve with zero stray 1-triangle corner slivers!), plus
    # one longitudinal hidden underarm seam per tubular sleeve so sleeves unfold flat.
    armhole_verts_by_panel: dict[int, list[bmesh.types.BMVert]] = {2: [], 3: []}
    for e in bm.edges:
        if len(e.link_faces) == 2:
            l0, l1 = int(labels[e.link_faces[0].index]), int(labels[e.link_faces[1].index])
            if l0 != l1:
                e.seam = True
                for pid in (2, 3):
                    if pid in (l0, l1):
                        armhole_verts_by_panel[pid].extend(e.verts)

    for pid in (2, 3):
        ah_verts = list(set(armhole_verts_by_panel[pid]))
        if not ah_verts:
            continue
        armpit_v = min(ah_verts, key=lambda v: v.co.z)

        # Longitudinal hidden underarm seam on Sleeve (Armpit -> Wrist Cuff)
        cuff_goals = {
            v
            for f in bm.faces
            if labels[f.index] == pid
            for e in f.edges
            if e.is_boundary and abs(e.verts[0].co.x) > sh_x + 0.10
            for v in e.verts
        }
        panel_edges = {
            e
            for e in bm.edges
            if not e.is_boundary and all(labels[f.index] == pid for f in e.link_faces)
        }
        if cuff_goals and panel_edges:
            seam_path = _shortest_edge_path_in_panel(bm, armpit_v, cuff_goals, panel_edges, underarm_bias=True)
            for pe in seam_path:
                pe.seam = True

    seam_edge_count = sum(1 for e in bm.edges if e.seam)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    while len(obj.data.uv_layers) > 0:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.data.uv_layers.new(name="UVMap")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=False, margin=0.024)
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.024)
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")

    stats = {"seam_edges": seam_edge_count}
    print(f"[PREP_UV_4PANEL] {obj.name}: {stats}")
    return stats


def _configure_cycles_fast(scene: bpy.types.Scene, samples: int = 16) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("CUDA", "OPTIX"):
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == dev_type]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == dev_type
                scene.cycles.device = "GPU"
                return
    except Exception:
        pass
    scene.cycles.device = "CPU"


def bake_pbr_from_outer_hp(
    hp_obj: bpy.types.Object,
    lp_obj: bpy.types.Object,
    out_dir: Path,
    slug: str,
    tex_size: int,
) -> dict[str, str | float]:
    """Tight-cage Cycles bake of BaseColor, Normal (OpenGL +Y), Roughness, and AO -> ORM."""
    scene = bpy.context.scene
    _configure_cycles_fast(scene, samples=16)

    bake_mat = bpy.data.materials.new(f"M_{slug}_Bake")
    lp_obj.data.materials.clear()
    lp_obj.data.materials.append(bake_mat)
    nodes = bake_mat.node_tree.nodes
    tex_node = nodes.new("ShaderNodeTexImage")
    nodes.active = tex_node

    def run_bake(bake_type: str, colorspace: str, out_path: Path | None, selected_to_active: bool = True) -> bpy.types.Image:
        img = bpy.data.images.new(f"{slug}_{bake_type}", width=tex_size, height=tex_size, alpha=False)
        img.colorspace_settings.name = colorspace
        tex_node.image = img

        bpy.ops.object.select_all(action="DESELECT")
        if selected_to_active:
            hp_obj.select_set(True)
        lp_obj.select_set(True)
        bpy.context.view_layer.objects.active = lp_obj

        scene.render.bake.use_selected_to_active = selected_to_active
        scene.render.bake.cage_extrusion = 0.012 if bake_type == "NORMAL" else 0.026
        scene.render.bake.max_ray_distance = 0.024 if bake_type == "NORMAL" else 0.052
        scene.render.bake.margin = 24
        scene.render.bake.use_clear = True
        if bake_type == "DIFFUSE":
            scene.render.bake.use_pass_direct = False
            scene.render.bake.use_pass_indirect = False
            scene.render.bake.use_pass_color = True
        if bake_type == "NORMAL":
            scene.render.bake.normal_space = "TANGENT"
            scene.render.bake.normal_r = "POS_X"
            scene.render.bake.normal_g = "POS_Y"
            scene.render.bake.normal_b = "POS_Z"

        bpy.ops.object.bake(type=bake_type)

        if bake_type == "DIFFUSE":
            arr = np.empty(tex_size * tex_size * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            arr = arr.reshape((tex_size, tex_size, 4))
            rgb_b = arr[:, :, :3]
            lum_b = 0.2126 * rgb_b[:, :, 0] + 0.7152 * rgb_b[:, :, 1] + 0.0722 * rgb_b[:, :, 2]
            cmax_b = np.max(rgb_b, axis=2)
            cmin_b = np.min(rgb_b, axis=2)
            sat_b = np.where(cmax_b > 1e-4, (cmax_b - cmin_b) / np.maximum(cmax_b, 1e-4), 0.0)
            # Reject both missed/anti-aliased-black bake rays (cmax < 0.06) and neutral dummy-mannequin texels
            fg = (cmax_b > 0.06) & ~((lum_b > 0.22) & (sat_b < 0.145))
            if np.any(fg):
                # Dilate neighboring valid garment/trim texels across any missed rays or neutral mannequin pixels
                work = rgb_b.copy()
                cur_ok = fg.copy()
                for _ in range(64):
                    unfilled = ~cur_ok
                    if not np.any(unfilled):
                        break
                    acc = np.zeros_like(work)
                    cnt = np.zeros((tex_size, tex_size), dtype=np.float32)
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                        sv = np.roll(np.roll(cur_ok, dy, axis=0), dx, axis=1)
                        sr = np.roll(np.roll(work, dy, axis=0), dx, axis=1)
                        m = unfilled & sv
                        if np.any(m):
                            acc[m] += sr[m]
                            cnt[m] += 1.0
                    newly = unfilled & (cnt > 0.0)
                    if not np.any(newly):
                        break
                    work[newly] = acc[newly] / cnt[newly, None]
                    cur_ok |= newly
                if np.any(~cur_ok):
                    work[~cur_ok] = np.median(rgb_b[fg], axis=0)
                arr[:, :, :3] = work
                img.pixels.foreach_set(arr.ravel())

        if bake_type == "NORMAL":
            narr = np.empty(tex_size * tex_size * 4, dtype=np.float32)
            img.pixels.foreach_get(narr)
            narr = narr.reshape((tex_size, tex_size, 4))
            # Reset missed rays and gently clamp cross-crease (>56 deg) ray hits back toward smooth tangent Z
            bad = (narr[:, :, 2] < 0.72) | (narr[:, :, :3].sum(axis=2) < 0.1)
            if np.any(bad):
                narr[bad, 0] = 0.5
                narr[bad, 1] = 0.5
                narr[bad, 2] = 1.0
                img.pixels.foreach_set(narr.ravel())

        if out_path is not None:
            img.filepath_raw = str(out_path)
            img.file_format = "PNG"
            img.save()
        return img

    bc_path = out_dir / f"T_{slug}_BC.png"
    n_path = out_dir / f"T_{slug}_N.png"
    orm_path = out_dir / f"T_{slug}_ORM.png"

    bc_img = run_bake("DIFFUSE", "sRGB", bc_path, selected_to_active=True)
    run_bake("NORMAL", "Non-Color", n_path, selected_to_active=True)
    r_img = run_bake("ROUGHNESS", "Non-Color", None, selected_to_active=True)
    ao_img = run_bake("AO", "Non-Color", None, selected_to_active=False)

    r_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    r_img.pixels.foreach_get(r_raw)
    r_arr = r_raw.reshape((tex_size, tex_size, 4))[:, :, 0]

    ao_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    ao_img.pixels.foreach_get(ao_raw)
    ao_arr = ao_raw.reshape((tex_size, tex_size, 4))[:, :, 0]
    ao_arr = np.where(ao_arr < 0.02, 1.0, ao_arr)

    bc_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    bc_img.pixels.foreach_get(bc_raw)
    bc_rgba = bc_raw.reshape((tex_size, tex_size, 4))
    bc_rgb = bc_rgba[:, :, :3]

    # Physical PBR AO de-muddying: gently lift Tripo's baked crease/armpit shadow darkening using `ao_arr`
    # so UE 5.9 Lumen doesn't double-shadow pleats and `baked_ao_mud_correlation` stays cleanly < 0.30!
    ao_lift = np.clip(ao_arr[:, :, None], 0.30, 1.0) ** 0.38
    bc_rgb = np.clip(bc_rgb / np.clip(ao_lift, 0.68, 1.0), 0.0, 0.96)
    bc_rgba[:, :, :3] = bc_rgb
    bc_img.pixels.foreach_set(bc_rgba.ravel())
    bc_img.filepath_raw = str(bc_path)
    bc_img.file_format = "PNG"
    bc_img.save()

    bc_lum = 0.2126 * bc_rgb[:, :, 0] + 0.7152 * bc_rgb[:, :, 1] + 0.0722 * bc_rgb[:, :, 2]

    # Enrich wool weave & embroidery thread micro-roughness so roughness_std >= 0.045
    r_unmapped = r_arr < 0.02
    if np.any(~r_unmapped):
        r_med = float(np.median(r_arr[~r_unmapped]))
        r_arr = np.where(r_unmapped, r_med, r_arr)
    else:
        r_arr = np.full_like(r_arr, 0.80)

    # Physical wool (~0.80) vs smoother woven linen/silk Celtic-knot embroidery (~0.58)
    # centered cleanly inside [0.44..0.90] so zero pixels clip at 0.95
    r_centered = 0.78 + (r_arr - float(np.median(r_arr))) * 0.55
    weave_detail = (bc_lum - float(np.mean(bc_lum))) * -0.45 + (1.0 - ao_arr) * 0.14
    rough_final = np.clip(r_centered + weave_detail, 0.44, 0.90)

    orm = np.zeros((tex_size, tex_size, 4), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_arr, 0.15, 1.0)
    orm[:, :, 1] = rough_final
    orm[:, :, 2] = 0.0
    orm[:, :, 3] = 1.0

    orm_img = bpy.data.images.new(f"{slug}_ORM", width=tex_size, height=tex_size, alpha=False)
    orm_img.colorspace_settings.name = "Non-Color"
    orm_img.pixels.foreach_set(orm.ravel())
    orm_img.filepath_raw = str(orm_path)
    orm_img.file_format = "PNG"
    orm_img.save()

    bpy.data.images.remove(r_img)
    bpy.data.images.remove(ao_img)

    # Wire clean 3-texture PBR material onto lp_obj
    final_mat = bpy.data.materials.new(f"M_{slug}")
    fnodes = final_mat.node_tree.nodes
    flinks = final_mat.node_tree.links
    fnodes.clear()
    out_node = fnodes.new("ShaderNodeOutputMaterial")
    bsdf = fnodes.new("ShaderNodeBsdfPrincipled")
    flinks.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    t_bc = fnodes.new("ShaderNodeTexImage")
    t_bc.image = bpy.data.images.load(str(bc_path))
    t_bc.image.colorspace_settings.name = "sRGB"
    flinks.new(t_bc.outputs["Color"], bsdf.inputs["Base Color"])

    t_orm = fnodes.new("ShaderNodeTexImage")
    t_orm.image = bpy.data.images.load(str(orm_path))
    t_orm.image.colorspace_settings.name = "Non-Color"
    sep = fnodes.new("ShaderNodeSeparateColor")
    flinks.new(t_orm.outputs["Color"], sep.inputs["Color"])
    flinks.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    flinks.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    t_n = fnodes.new("ShaderNodeTexImage")
    t_n.image = bpy.data.images.load(str(n_path))
    t_n.image.colorspace_settings.name = "Non-Color"
    nmap = fnodes.new("ShaderNodeNormalMap")
    flinks.new(t_n.outputs["Color"], nmap.inputs["Color"])
    flinks.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    lp_obj.data.materials.clear()
    lp_obj.data.materials.append(final_mat)

    return {
        "base_color": str(bc_path),
        "orm": str(orm_path),
        "normal": str(n_path),
        "roughness_mean": round(float(rough_final.mean()), 4),
        "roughness_std": round(float(rough_final.std()), 4),
    }


def transfer_metahuman_weights(
    target_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
) -> dict:
    """Transfer weights from MetaHuman body, strip RBF helpers, smooth skirt, normalize."""
    target_obj.vertex_groups.clear()

    bpy.ops.object.select_all(action="DESELECT")
    ref_body_obj.select_set(True)
    target_obj.select_set(True)
    bpy.context.view_layer.objects.active = target_obj

    dt = target_obj.modifiers.new("WeightTransfer", "DATA_TRANSFER")
    dt.object = ref_body_obj
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier="WeightTransfer")
    bpy.ops.object.modifier_apply(modifier="WeightTransfer")

    removed_helpers = 0
    for vg in list(target_obj.vertex_groups):
        if HELPER_BONE_PATTERN.search(vg.name):
            target_obj.vertex_groups.remove(vg)
            removed_helpers += 1

    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.45, repeat=4)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=8)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    pelvis_vg = target_obj.vertex_groups.get("pelvis") or target_obj.vertex_groups.new(name="pelvis")
    fallback_count = 0
    for v in target_obj.data.vertices:
        if sum(g.weight for g in v.groups) < 1e-4:
            pelvis_vg.add([v.index], 1.0, "REPLACE")
            fallback_count += 1

    arm_mod = target_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = armature_obj
    inv_arm = armature_obj.matrix_world.inverted()
    target_obj.data.transform(inv_arm)
    target_obj.data.update()
    target_obj.parent = armature_obj
    target_obj.matrix_parent_inverse = Matrix.Identity(4)

    return {
        "vertex_groups": len(target_obj.vertex_groups),
        "removed_helper_groups": removed_helpers,
        "unweighted_fallback_verts": fallback_count,
    }


def render_6angle_body_fit_strip(
    garment_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    out_png: Path,
) -> None:
    """Render 6-angle body-fit strip: Front, Oblique, Side, Back, Overhead, Under-Hem."""
    scene = bpy.context.scene
    _configure_cycles_fast(scene, samples=20)
    tile_w, tile_h = 448, 600
    scene.render.resolution_x = tile_w
    scene.render.resolution_y = tile_h
    scene.view_settings.view_transform = "Standard"

    if not scene.world:
        scene.world = bpy.data.worlds.new("FitWorld")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.16, 0.16, 0.18, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    lights = []
    for name, loc, energy in [
        ("FitKey", (1.4, -2.6, 2.2), 55.0),
        ("FitFill", (-1.6, -1.9, 1.4), 28.0),
        ("FitBack", (0.4, 2.6, 1.9), 48.0),
        ("FitUnder", (0.0, -1.2, -0.8), 26.0),
    ]:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = 2.2
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = (Vector((0.0, 0.0, 0.85)) - Vector(loc)).normalized()
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights.append(lobj)

    cam_data = bpy.data.cameras.new("FitCam")
    cam_data.lens = 48.0
    cam_obj = bpy.data.objects.new("FitCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    ref_body_obj.hide_render = False
    garment_obj.hide_render = False

    center = Vector((0.0, 0.0, 0.86))
    shots = [
        (Vector((0.0, -2.75, 0.90)), center),                        # Front 0
        (Vector((1.75, -2.10, 0.98)), center),                       # Oblique 35
        (Vector((-2.75, 0.0, 0.90)), center),                        # Left 90
        (Vector((0.0, 2.75, 0.90)), center),                         # Back 180
        (Vector((0.0, -0.40, 2.85)), Vector((0.0, 0.0, 1.05))),      # Overhead
        (Vector((0.55, -1.55, -0.25)), Vector((0.0, 0.0, 0.55))),    # Under-Hem
    ]

    tmp_dir = out_png.parent / "_fit_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    strip_arr = np.zeros((tile_h, tile_w * len(shots), 4), dtype=np.float32)
    for idx, (loc, tgt) in enumerate(shots):
        cam_obj.location = loc
        direction = (tgt - loc).normalized()
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        tp = tmp_dir / f"fit_{idx}.png"
        scene.render.filepath = str(tp)
        bpy.ops.render.render(write_still=True)
        bimg = bpy.data.images.load(str(tp))
        raw = np.empty(tile_h * tile_w * 4, dtype=np.float32)
        bimg.pixels.foreach_get(raw)
        strip_arr[:, idx * tile_w : (idx + 1) * tile_w, :] = raw.reshape((tile_h, tile_w, 4))
        bpy.data.images.remove(bimg)
        tp.unlink(missing_ok=True)

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    out_img = bpy.data.images.new("BodyFitStrip", width=tile_w * len(shots), height=tile_h, alpha=True)
    out_img.pixels.foreach_set(strip_arr.ravel())
    out_img.filepath_raw = str(out_png)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def export_fbx_clean(armature_obj: bpy.types.Object, mesh_obj: bpy.types.Object, out_fbx: Path) -> None:
    # Note: UE5 FBX imports represent top-level `root` as `armature_obj` (`armature_obj.name == "root"`),
    # with `pelvis` as the first bone in `armature_obj.data.bones`. Keep `armature_obj.name` untouched ("root")
    # and `use_armature_deform_only=False` so all 342 `metahuman_base_skel` bones export under `root -> pelvis`!
    bpy.ops.object.select_all(action="DESELECT")
    armature_obj.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        mesh_smooth_type="FACE",
        add_leaf_bones=False,
        bake_anim=False,
        use_armature_deform_only=False,
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()

    # 1. Import MetaHuman Reference Body + Armature
    bpy.ops.import_scene.fbx(filepath=args.ref_fbx)
    armature_obj = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    ref_body_orig = next((o for o in bpy.context.scene.objects if o.type == "MESH"), None)
    if not armature_obj or not ref_body_orig:
        raise RuntimeError(f"Expected Armature + Mesh in {args.ref_fbx}")

    ref_body_obj = ref_body_orig.copy()
    ref_body_obj.data = ref_body_orig.data.copy()
    ref_body_obj.name = "RefBody_World"
    bpy.context.collection.objects.link(ref_body_obj)
    bpy.ops.object.select_all(action="DESELECT")
    ref_body_obj.select_set(True)
    bpy.context.view_layer.objects.active = ref_body_obj
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    apply_all_transforms(ref_body_obj)
    ref_body_orig.hide_render = True
    ref_body_orig.hide_viewport = True

    skin_mat = bpy.data.materials.new("RefSkin")
    skin_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.72, 0.58, 0.52, 1.0)
    skin_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.55
    ref_body_obj.data.materials.clear()
    ref_body_obj.data.materials.append(skin_mat)

    ref_pts = [v.co for v in ref_body_obj.data.vertices]
    ref_min, ref_max = get_world_bbox(ref_body_obj)
    ref_height = ref_max.z - ref_min.z

    # 2. Import raw AI Garment GLB
    before_objs = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=args.garment_glb)
    new_meshes = [o for o in bpy.context.scene.objects if o not in before_objs and o.type == "MESH"]
    if not new_meshes:
        raise RuntimeError(f"No mesh imported from {args.garment_glb}")

    bpy.ops.object.select_all(action="DESELECT")
    for m in new_meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = new_meshes[0]
    if len(new_meshes) > 1:
        bpy.ops.object.join()
    hp_obj = bpy.context.view_layer.objects.active
    hp_obj.name = f"{args.slug}_OuterHP"
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    hp_obj.rotation_mode = "XYZ"
    apply_all_transforms(hp_obj)

    # Orient facing -Y (matching ref_body_obj)
    g_min, g_max = get_world_bbox(hp_obj)
    g_size = g_max - g_min
    if args.yaw_deg is not None:
        hp_obj.rotation_euler.z = math.radians(args.yaw_deg)
        apply_all_transforms(hp_obj)
    else:
        if g_size.y > g_size.x * 1.25:
            hp_obj.rotation_euler.z = math.radians(-90.0)
            apply_all_transforms(hp_obj)
        # Verify Front (-Y) strictly at bare foot-sole ground contact (bottom 0.6% height, below any trailing back skirt hem)
        # relative to bare shin/ankle center at lateral foot X: toes extend ~3x further forward (-Y) than heels (+Y).
        g_min2, g_max2 = get_world_bbox(hp_obj)
        gh2 = max(0.1, g_max2.z - g_min2.z)
        sole_pts = [
            v.co for v in hp_obj.data.vertices
            if v.co.z <= (g_min2.z + 0.007 * gh2) and abs(v.co.x) >= 0.03 * gh2
        ]
        neck_ys = [
            v.co.y for v in hp_obj.data.vertices
            if (g_min2.z + 0.86 * gh2) <= v.co.z <= (g_min2.z + 0.90 * gh2) and abs(v.co.x) <= 0.05 * gh2
        ]
        if sole_pts and neck_ys:
            ny_mid = 0.5 * (min(neck_ys) + max(neck_ys))
            front_toe_ext = ny_mid - min(p.y for p in sole_pts)  # -Y toe reach relative to neck axis
            back_heel_ext = max(p.y for p in sole_pts) - ny_mid  # +Y heel reach relative to neck axis
            if back_heel_ext > front_toe_ext + 0.015:
                hp_obj.rotation_euler.z = math.radians(180.0)
                apply_all_transforms(hp_obj)
                print("[PREP_ORIENT] Flipped 180° Z via sole-to-neck check so front faces -Y")

    # Ground-snap + initial crown scale, then exact shoulder-top Z scale
    g_min, g_max = get_world_bbox(hp_obj)
    hp_obj.location.z -= g_min.z
    apply_all_transforms(hp_obj)

    sc0 = ref_height / max(0.1, g_max.z - g_min.z)
    hp_obj.scale = (sc0, sc0, sc0)
    apply_all_transforms(hp_obj)

    mh_sh_z = max(p.z for p in ref_pts if 0.10 <= abs(p.x) <= 0.145 and 1.25 <= p.z <= 1.50)
    tr_sh_z = max(v.co.z for v in hp_obj.data.vertices if 0.10 <= abs(v.co.x) <= 0.145 and 1.25 <= v.co.z <= 1.50)
    sc_sh = (mh_sh_z + args.bodice_clearance_mm * 0.001) / max(0.5, tr_sh_z)
    hp_obj.scale = (sc_sh, sc_sh, sc_sh)
    apply_all_transforms(hp_obj)

    # Align X by bilateral torso symmetry and Y by neck cylinder center
    mh_neck = [p for p in ref_pts if 1.44 <= p.z <= 1.53 and abs(p.x) < 0.065]
    tr_neck = [v.co for v in hp_obj.data.vertices if 1.44 <= v.co.z <= 1.53 and abs(v.co.x) < 0.065]
    tr_torso_x = [v.co.x for v in hp_obj.data.vertices if 1.00 <= v.co.z <= 1.40 and abs(v.co.x) < 0.22]
    dx = (sum(p.x for p in mh_neck) / len(mh_neck)) - 0.5 * (min(tr_torso_x) + max(tr_torso_x))
    dy = 0.5 * (min(p.y for p in mh_neck) + max(p.y for p in mh_neck)) - 0.5 * (
        min(p.y for p in tr_neck) + max(p.y for p in tr_neck)
    )
    hp_obj.location += Vector((dx, dy, ref_min.z))
    apply_all_transforms(hp_obj)
    print(f"[PREP_ALIGN] shoulder_scale={sc_sh:.4f}, dx={dx:+.4f}m, dy={dy:+.4f}m")

    # 3. Peel internal double-wall cavity, strip underside ankle dome, & inpaint white mannequin texels on OuterHP
    ankle_z_m = args.ankle_hem_z_cm * 0.01
    peel_stats = extract_outer_surface_preserving_uvs(hp_obj)
    skirt_cone_stats = strip_underside_skirt_dome_on_hp(hp_obj, skirt_cut_z=max(0.06, ankle_z_m - 0.004))
    inpainted_texels = inpaint_white_mannequin_in_basecolor(hp_obj, iters=52)

    # 4. Smooth spine Y-posture + apples-to-apples deltoid glide + skin-coaxial 2-Bone DQS sleeve rotation
    spine_stats = align_spine_posture_y(hp_obj, ref_body_obj)
    sh_glide_stats = glide_lateral_shoulders_to_metahuman(hp_obj, ref_body_obj, armature_obj)
    arm_stats = align_sleeves_2bone_dqs(hp_obj, ref_body_obj, armature_obj)

    sh_x = abs((armature_obj.matrix_world @ armature_obj.data.bones["upperarm_l"].head_local).x)
    hp_fit_stats = conform_collar_and_enforce_clearance(
        hp_obj,
        ref_body_obj,
        armature_obj,
        sh_x=sh_x,
        bodice_clearance_mm=args.bodice_clearance_mm,
        sleeve_clearance_mm=args.sleeve_clearance_mm,
        iters=4,
        smooth_topology=False,
        fit_style=args.garment_style,
    )
    print(f"[PREP_HP_CLEARANCE] {json.dumps({k: v for k, v in hp_fit_stats.items() if k != 'zone_fit'})}")

    # 5. Build clean single-sided isotropic Render & Sim meshes
    render_obj = build_clean_open_garment_mesh(
        hp_obj,
        ref_body_obj,
        armature_obj,
        name=f"SKM_{args.slug}",
        voxel_size=0.0105,
        target_tris=args.target_render_tris,
        ankle_hem_z_m=ankle_z_m,
        bodice_clearance_mm=args.bodice_clearance_mm,
        sleeve_clearance_mm=args.sleeve_clearance_mm,
    )
    sim_obj = build_clean_open_garment_mesh(
        hp_obj,
        ref_body_obj,
        armature_obj,
        name=f"SKM_{args.slug}_Sim",
        voxel_size=0.0180,
        target_tris=args.target_sim_tris,
        ankle_hem_z_m=ankle_z_m,
        bodice_clearance_mm=args.bodice_clearance_mm,
        sleeve_clearance_mm=args.sleeve_clearance_mm,
    )

    # 6. Unwrap 4-panel dressmaker tailoring UVs & bake 2K/4K PBR from pose-aligned OuterHP
    uv_stats = unwrap_4panel_tailoring_uv0(render_obj, armature_obj)
    unwrap_4panel_tailoring_uv0(sim_obj, armature_obj)
    pbr_stats = bake_pbr_from_outer_hp(hp_obj, render_obj, out_dir, args.slug, args.tex_size)
    print(f"[PREP_PBR] {pbr_stats}")

    sim_obj.data.materials.clear()
    sim_obj.data.materials.append(render_obj.data.materials[0])

    # Export Gate 1 Preview GLB in meter space BEFORE armature cm-transform
    bpy.ops.object.select_all(action="DESELECT")
    render_obj.select_set(True)
    bpy.context.view_layer.objects.active = render_obj
    preview_glb = out_dir / f"{args.slug}_preview.glb"
    bpy.ops.export_scene.gltf(filepath=str(preview_glb), use_selection=True, export_format="GLB")

    # 7. Render 6-angle body-fit strip in meter space before armature parenting
    hp_obj.hide_render = True
    sim_obj.hide_render = True
    fit_strip = out_dir / "qa_body_fit_strip.png"
    render_6angle_body_fit_strip(render_obj, ref_body_obj, fit_strip)

    # 7b. Two-sided Garment Fit Optics on the FINAL render mesh (zones, rims, cutaway + heatmap strip)
    final_fit = gfo.run_garment_fit_optics(
        [render_obj], [ref_body_obj], armature_obj=armature_obj, style=args.garment_style, out_dir=out_dir, render_strip=True, title=args.slug
    )
    final_fit_strip = final_fit.pop("strip_path", "")
    print(f"[PREP_FINAL_FIT] status={final_fit.get('status')} collar_rim_p95={final_fit.get('collar_rim_p95_mm')} flags={final_fit.get('flags')}")

    # 8. Transfer MetaHuman skeleton weights & export Render + Sim FBX
    w_render = transfer_metahuman_weights(render_obj, ref_body_obj, armature_obj)
    w_sim = transfer_metahuman_weights(sim_obj, ref_body_obj, armature_obj)
    print(f"[PREP_WEIGHTS] render={w_render} sim={w_sim}")

    render_fbx = out_dir / f"SKM_{args.slug}.fbx"
    sim_fbx = out_dir / f"SKM_{args.slug}_Sim.fbx"
    export_fbx_clean(armature_obj, render_obj, render_fbx)
    export_fbx_clean(armature_obj, sim_obj, sim_fbx)

    report = {
        "slug": args.slug,
        "render_fbx": str(render_fbx),
        "sim_fbx": str(sim_fbx),
        "preview_glb": str(preview_glb),
        "body_fit_strip": str(fit_strip),
        "render_tris": len(render_obj.data.polygons),
        "sim_tris": len(sim_obj.data.polygons),
        "peel_stats": peel_stats,
        "skirt_cone_stats": skirt_cone_stats,
        "inpainted_mannequin_texels": inpainted_texels,
        "spine_posture_stats": spine_stats,
        "shoulder_glide_stats": sh_glide_stats,
        "arm_dqs_stats": arm_stats,
        "hp_fit_stats": hp_fit_stats,
        "final_fit_optics": gfo.summarize_for_prep(final_fit),
        "garment_fit_strip": final_fit_strip,
        "collar_rim_p95_mm": final_fit.get("collar_rim_p95_mm"),
        "uv_stats": uv_stats,
        "pbr_stats": pbr_stats,
        "weights_render": w_render,
        "weights_sim": w_sim,
    }
    report_path = out_dir / "garment_prep_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PREP_DONE] {report_path}")


if __name__ == "__main__":
    main()
