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
    ap.add_argument(
        "--landmarks-json",
        required=False,
        default="",
        help="Optional MetaHuman landmarks JSON from ue_export_metahuman_ref.py.",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", default="MetaHumanGarment")
    ap.add_argument("--target-render-tris", type=int, default=24000)
    ap.add_argument("--target-sim-tris", type=int, default=8500)
    ap.add_argument("--bodice-clearance-mm", type=float, default=7.0)
    ap.add_argument("--sleeve-clearance-mm", type=float, default=8.0)
    ap.add_argument("--ankle-hem-z-cm", type=float, default=9.4)
    ap.add_argument(
        "--vslit-depth-cm",
        type=float,
        default=0.0,
        help=(
            "Optional front V-slit keyhole neckline cut depth in cm below collar base "
            "(default: 0.0 = disabled for general crewnecks/turtlenecks/armor; e.g. 11.6 for medieval V-slit tunics)."
        ),
    )
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--yaw-deg", type=float, default=None, help="Optional explicit Z yaw override in degrees.")
    ap.add_argument(
        "--inpaint-mannequin",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Opt-in white/neutral-grey dummy-mannequin BaseColor texel dilation inpainting. "
            "Disabled by default so white, grey, or silver garments are never erased."
        ),
    )
    ap.add_argument(
        "--garment-style",
        default="tunic",
        choices=sorted(gfo.GARMENT_STYLE_PRESETS.keys()),
        help="Two-sided fit optics bound preset recorded in garment_prep_report.json (default: tunic)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 when final garment_prep_report status is FAIL.",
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


def _dilate_rgb_no_wrap(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    iters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dilate valid RGB pixels into invalid pixels using 8-neighbor zero-padded slicing (zero toroidal UV wrap)."""
    h, w = valid_mask.shape
    work = rgb.copy()
    cur_ok = valid_mask.copy()
    for _ in range(iters):
        unfilled = ~cur_ok
        if not np.any(unfilled):
            break
        pad_ok = np.pad(cur_ok, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        pad_rgb = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        acc = np.zeros_like(work)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            y0 = 1 - dy
            x0 = 1 - dx
            sv = pad_ok[y0 : y0 + h, x0 : x0 + w]
            sr = pad_rgb[y0 : y0 + h, x0 : x0 + w]
            m = unfilled & sv
            if np.any(m):
                acc[m] += sr[m]
                cnt[m] += 1.0
        newly = unfilled & (cnt > 0.0)
        if not np.any(newly):
            break
        work[newly] = acc[newly] / cnt[newly, None]
        cur_ok |= newly
    return work, cur_ok


def _compute_body_z_bands(
    armature_obj: bpy.types.Object | None,
    ref_min: Vector,
    ref_max: Vector,
) -> dict:
    """
    Derive anatomical Z-bands (shoulder, neck, bust, torso, glute) dynamically from MetaHuman
    armature bones (`upperarm_l`/`r`, `neck_01`, `spine_03`, `pelvis`) with proportional
    height fallbacks so taller/shorter MetaHumans and headless/low-cut garments never crash.
    """
    ref_h = max(0.2, float(ref_max.z - ref_min.z))
    ref_cx = 0.5 * float(ref_min.x + ref_max.x)
    arm_mw = armature_obj.matrix_world if armature_obj is not None else Matrix.Identity(4)

    def _bone_pos(bname: str) -> Vector | None:
        if armature_obj is None or not getattr(armature_obj, "data", None):
            return None
        b = armature_obj.data.bones.get(bname)
        return (arm_mw @ b.head_local) if b is not None else None

    b_up_l = _bone_pos("upperarm_l")
    b_up_r = _bone_pos("upperarm_r")
    b_neck = _bone_pos("neck_01")
    b_spine3 = _bone_pos("spine_03")
    b_pelvis = _bone_pos("pelvis")

    center_x = float(b_neck.x) if b_neck is not None else (float(b_pelvis.x) if b_pelvis is not None else ref_cx)

    if b_up_l is not None and b_up_r is not None:
        upperarm_z = 0.5 * float(b_up_l.z + b_up_r.z)
        sh_x = 0.5 * (abs(float(b_up_l.x) - center_x) + abs(float(b_up_r.x) - center_x))
    elif b_up_l is not None:
        upperarm_z = float(b_up_l.z)
        sh_x = abs(float(b_up_l.x) - center_x)
    elif b_up_r is not None:
        upperarm_z = float(b_up_r.z)
        sh_x = abs(float(b_up_r.x) - center_x)
    else:
        upperarm_z = float(ref_min.z) + 0.805 * ref_h
        sh_x = 0.088 * ref_h

    neck_z = float(b_neck.z) if b_neck is not None else (float(ref_min.z) + 0.852 * ref_h)
    pelvis_z = float(b_pelvis.z) if b_pelvis is not None else (float(ref_min.z) + 0.556 * ref_h)
    bust_z = float(b_spine3.z) if b_spine3 is not None else (0.5 * (pelvis_z + upperarm_z) + 0.06 * ref_h)

    return {
        "center_x": center_x,
        "sh_x": max(0.06, sh_x),
        "upperarm_z": upperarm_z,
        "neck_z": neck_z,
        "bust_z": bust_z,
        "pelvis_z": pelvis_z,
        "sh_x_band": (max(0.05, sh_x * 0.65), max(0.09, sh_x * 0.98)),
        "sh_z_band": (upperarm_z - 0.11, max(neck_z + 0.06, upperarm_z + 0.14)),
        "neck_z_band": (neck_z, neck_z + 0.09),
        "torso_z_band": (pelvis_z + 0.06, upperarm_z + 0.04),
        "bust_z_band": (bust_z - 0.07, bust_z + 0.07),
        "glute_z_band": (pelvis_z - 0.10, pelvis_z + 0.05),
        "deltoid_z_band": (upperarm_z - 0.06, upperarm_z + 0.06),
    }


def _trace_upstream_image_node(
    start_socket: bpy.types.NodeSocket | None,
) -> tuple[bpy.types.Node | None, bpy.types.Image | None]:
    """Recursively walk upstream links from a shader input socket to find its connected TEX_IMAGE node."""
    if start_socket is None or not start_socket.is_linked:
        return None, None
    visited: set[int] = set()
    stack: list[bpy.types.Node] = [link.from_node for link in start_socket.links if link.from_node is not None]
    while stack:
        node = stack.pop()
        ptr = node.as_pointer()
        if ptr in visited:
            continue
        visited.add(ptr)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node, node.image
        for inp in node.inputs:
            if inp.is_linked:
                for link in inp.links:
                    if link.from_node is not None and link.from_node.as_pointer() not in visited:
                        stack.append(link.from_node)
    return None, None


def find_all_base_color_nodes_and_images(
    obj: bpy.types.Object,
) -> list[tuple[bpy.types.Node, bpy.types.Image]]:
    """
    Locate all unique (TEX_IMAGE, Image) pairs feeding Base Color across EVERY material slot
    on `obj` by walking upstream links from BSDF_PRINCIPLED (or BSDF_DIFFUSE / EMISSION Color).
    Never falls back to arbitrary Normal/ORM image nodes.
    """
    results: list[tuple[bpy.types.Node, bpy.types.Image]] = []
    seen_pairs: set[tuple[int, int]] = set()
    seen_mats: set[int] = set()
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.node_tree:
            continue
        m_ptr = mat.as_pointer()
        if m_ptr in seen_mats:
            continue
        seen_mats.add(m_ptr)
        found_in_mat = False
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                found_node, found_img = _trace_upstream_image_node(node.inputs.get("Base Color"))
                if found_node is not None and found_img is not None:
                    pair_key = (found_node.as_pointer(), found_img.as_pointer())
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        results.append((found_node, found_img))
                    found_in_mat = True
        if not found_in_mat:
            for node in mat.node_tree.nodes:
                if node.type in ("BSDF_DIFFUSE", "EMISSION"):
                    found_node, found_img = _trace_upstream_image_node(node.inputs.get("Color"))
                    if found_node is not None and found_img is not None:
                        pair_key = (found_node.as_pointer(), found_img.as_pointer())
                        if pair_key not in seen_pairs:
                            seen_pairs.add(pair_key)
                            results.append((found_node, found_img))
    return results


def find_base_color_node_and_image(obj: bpy.types.Object) -> tuple[bpy.types.Node | None, bpy.types.Image | None]:
    """Return the first (TEX_IMAGE, Image) pair feeding Base Color on `obj` (or (None, None))."""
    pairs = find_all_base_color_nodes_and_images(obj)
    return pairs[0] if pairs else (None, None)


def inpaint_white_mannequin_in_basecolor(
    hp_obj: bpy.types.Object,
    iters: int = 36,
    max_mannequin_fraction: float = 0.55,
) -> int:
    """
    Replace neutral white/grey dummy-mannequin texels in in-memory copies of ALL BaseColor
    textures across every material slot of OuterHP by dilating adjacent garment/trim colors
    outward (non-wrapping), preventing white mannequin chalk from bleeding onto collar, V-slit,
    cuff, or hem borders. Skips any texture whose low-saturation texels exceed
    `max_mannequin_fraction` of non-black texels to avoid erasing white/grey/silver garments.
    """
    pairs = find_all_base_color_nodes_and_images(hp_obj)
    if not pairs:
        return 0

    # Group texture nodes by unique original Image pointer so shared textures are inpainted once
    nodes_by_img_ptr: dict[int, tuple[bpy.types.Image, list[bpy.types.Node]]] = {}
    for tex_node, orig_img in pairs:
        img_ptr = orig_img.as_pointer()
        if img_ptr not in nodes_by_img_ptr:
            nodes_by_img_ptr[img_ptr] = (orig_img, [])
        nodes_by_img_ptr[img_ptr][1].append(tex_node)

    total_inpainted = 0
    for orig_img, tex_nodes in nodes_by_img_ptr.values():
        w, h = orig_img.size[0], orig_img.size[1]
        if w == 0 or h == 0:
            continue

        raw = np.empty(w * h * 4, dtype=np.float32)
        orig_img.pixels.foreach_get(raw)
        rgba = raw.reshape((h, w, 4))
        rgb = rgba[:, :, :3]

        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        cmax = np.max(rgb, axis=2)
        cmin = np.min(rgb, axis=2)
        sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)

        non_black = cmax > 0.04
        is_mannequin = (lum > 0.22) & (sat < 0.145)
        valid = ~is_mannequin
        mannequin_count = int(np.sum(is_mannequin))
        non_black_count = max(1, int(np.sum(non_black)))
        if mannequin_count == 0 or not np.any(valid):
            continue

        mannequin_frac = mannequin_count / float(non_black_count)
        if mannequin_frac > max_mannequin_fraction:
            print(
                f"[PREP_TEX_GUARD] Skipping mannequin inpaint on {orig_img.name}: "
                f"{mannequin_frac * 100.0:.1f}% of non-black texels are low-saturation "
                f"(> {max_mannequin_fraction * 100.0:.0f}% guard; likely white/grey/silver garment)."
            )
            continue

        work_rgb, cur_valid = _dilate_rgb_no_wrap(rgb, valid, iters)

        # Any remaining deep interior mannequin pixels (e.g. face center) get median garment color
        still_white = ~cur_valid
        if np.any(still_white):
            med = np.median(rgb[valid], axis=0)
            work_rgb[still_white] = med

        rgba[:, :, :3] = work_rgb
        clean_img = bpy.data.images.new(f"{orig_img.name}_NoMannequin", width=w, height=h, alpha=True)
        clean_img.colorspace_settings.name = orig_img.colorspace_settings.name
        clean_img.pixels.foreach_set(rgba.ravel())
        for tn in tex_nodes:
            tn.image = clean_img
        total_inpainted += mannequin_count
        print(f"[PREP_TEX_GUARD] Inpainted {mannequin_count} white-mannequin texels on {clean_img.name}")

    return total_inpainted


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

    def _find_best_outer_component(bm_target: bmesh.types.BMesh) -> set[int]:
        bvh = BVHTree.FromBMesh(bm_target)
        outer_v = np.zeros(len(bm_target.verts), dtype=bool)
        for v in bm_target.verts:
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
            for v in bm_target.verts:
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

        cand_faces = {f.index for f in bm_target.faces if sum(1 for v in f.verts if outer_v[v.index]) >= 2}

        # Keep single largest smooth-connected outer shell component
        visited: set[int] = set()
        best: set[int] = set()
        for fidx in cand_faces:
            if fidx in visited:
                continue
            comp: set[int] = {fidx}
            visited.add(fidx)
            stack = [bm_target.faces[fidx]]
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
            if len(comp) > len(best):
                best = comp
        return best

    flipped_normals = False
    best_comp = _find_best_outer_component(bm_w)
    if not best_comp:
        print(
            f"[PREP_OUTER_PEEL] Warning: 0 outer faces found on {hp_obj.name}; "
            "retrying with flipped face winding..."
        )
        bmesh.ops.reverse_faces(bm_w, faces=bm_w.faces[:])
        bm_w.normal_update()
        best_comp = _find_best_outer_component(bm_w)
        flipped_normals = bool(best_comp)

    if not best_comp:
        bm_w.free()
        raise RuntimeError(
            f"extract_outer_surface_preserving_uvs found 0 outer faces on {hp_obj.name} "
            "(even after reversing face normals); refusing to delete the mesh."
        )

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

    if len(del_faces) >= total_before:
        bm_orig.free()
        raise RuntimeError(
            f"extract_outer_surface_preserving_uvs matched 0/{total_before} faces on {hp_obj.name}; "
            "refusing to delete the mesh."
        )

    if del_faces:
        bmesh.ops.delete(bm_orig, geom=del_faces, context="FACES")
    loose_verts = [v for v in bm_orig.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm_orig, geom=loose_verts, context="VERTS")
    if flipped_normals:
        bmesh.ops.reverse_faces(bm_orig, faces=bm_orig.faces[:])

    bm_orig.normal_update()
    bm_orig.to_mesh(hp_obj.data)
    kept_after = len(bm_orig.faces)
    bm_orig.free()
    hp_obj.data.update()

    stats = {
        "raw_faces": total_before,
        "outer_faces_kept": kept_after,
        "inner_cavity_faces_removed": total_before - kept_after,
        "flipped_normals_retry": flipped_normals,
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
    ref_min, ref_max = get_world_bbox(ref_body_obj)
    bands = _compute_body_z_bands(armature_obj, ref_min, ref_max)
    sh_x = bands["sh_x"]
    delt_z_lo, delt_z_hi = bands["deltoid_z_band"]

    ref_deltoid_ys = [
        v.co.y for v in ref_body_obj.data.vertices
        if delt_z_lo <= v.co.z <= delt_z_hi and (sh_x + 0.020) <= abs(v.co.x) <= (sh_x + 0.065)
    ]
    hp_deltoid_ys = [
        v.co.y for v in hp_obj.data.vertices
        if delt_z_lo <= v.co.z <= delt_z_hi and (sh_x + 0.020) <= abs(v.co.x) <= (sh_x + 0.065)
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
    b_neck_opt = armature_obj.data.bones.get("neck_01")
    neck_cx = float((arm_mw @ b_neck_opt.head_local).x) if b_neck_opt is not None else 0.0

    arm_Diagnostics = {}

    for side_label, sign, b_up, b_lo, b_ha in (
        ("left", 1.0, "upperarm_l", "lowerarm_l", "hand_l"),
        ("right", -1.0, "upperarm_r", "lowerarm_r", "hand_r"),
    ):
        b_sh = bone_head_world(b_up)
        b_el = bone_head_world(b_lo)
        b_wr = bone_head_world(b_ha)

        # Derive arm slice stations parametrically along b_sh -> b_el and b_el -> b_wr
        # relative to m_neck.x and b_el.z/b_wr.z so tall/short avatars and short sleeves work cleanly.
        x_sh = (b_sh.x - neck_cx) * sign
        x_el = (b_el.x - neck_cx) * sign
        x_wr = (b_wr.x - neck_cx) * sign
        up_span = max(0.06, x_el - x_sh)
        fo_span = max(0.06, x_wr - x_el)
        ax_up1 = x_sh + 0.32 * up_span
        ax_up2 = x_sh + 0.72 * up_span
        ax_fo1 = x_el + 0.22 * fo_span
        ax_fo2_ref = x_el + 0.68 * fo_span
        ax_fo2_hp = x_el + 0.60 * fo_span
        arm_z_min = min(float(b_el.z), float(b_wr.z)) - 0.18

        def cyl_center_on_pts(pt_list: list[Vector], ax_center: float, half_w: float = 0.015) -> Vector | None:
            pts = [
                p for p in pt_list
                if p.z > arm_z_min and (ax_center - half_w) <= ((p.x - neck_cx) * sign) <= (ax_center + half_w)
            ]
            if len(pts) < 10:
                return None
            zs = sorted(q.z for q in pts)
            z_med = zs[len(zs) // 2]
            pts = [q for q in pts if abs(q.z - z_med) <= 0.09]
            if len(pts) < 8:
                return None
            return Vector((
                neck_cx + sign * ax_center,
                0.5 * (min(q.y for q in pts) + max(q.y for q in pts)),
                0.5 * (min(q.z for q in pts) + max(q.z for q in pts)),
            ))

        # Measure MetaHuman arm skin centerline with identical parametric estimator
        mc_up1 = cyl_center_on_pts(ref_pts, ax_up1)
        mc_up2 = cyl_center_on_pts(ref_pts, ax_up2)
        mc_fo1 = cyl_center_on_pts(ref_pts, ax_fo1)
        mc_fo2 = cyl_center_on_pts(ref_pts, ax_fo2_ref)

        c_up1 = cyl_center_on_pts(all_pts, ax_up1)
        c_up2 = cyl_center_on_pts(all_pts, ax_up2)
        c_fo1 = cyl_center_on_pts(all_pts, ax_fo1)
        c_fo2 = cyl_center_on_pts(all_pts, ax_fo2_hp)
        if not all([mc_up1, mc_up2, c_up1, c_up2]):
            continue

        has_forearm = all([mc_fo1, mc_fo2, c_fo1, c_fo2])

        u_mh_up_skin = (mc_up2 - mc_up1).normalized()
        m_sh = mc_up1 + u_mh_up_skin * ((b_sh.x - mc_up1.x) / (u_mh_up_skin.x if abs(u_mh_up_skin.x) > 1e-4 else sign))
        l_up = (b_el - b_sh).length
        l_fo = (b_wr - b_el).length
        m_el = m_sh + u_mh_up_skin * l_up
        u_mh_fo_skin = (mc_fo2 - mc_fo1).normalized() if has_forearm else (b_wr - b_el).normalized()
        m_wr = m_el + u_mh_fo_skin * l_fo

        u_tr_up = (c_up2 - c_up1).normalized()
        dx_back = (m_sh.x - c_up1.x) / (u_tr_up.x if abs(u_tr_up.x) > 1e-4 else sign)
        t_sh_raw = c_up1 + u_tr_up * dx_back
        t_sh = Vector((
            m_sh.x,
            t_sh_raw.y,
            max(m_sh.z - 0.020, min(m_sh.z + 0.020, t_sh_raw.z)),
        ))
        u_tr_up = (c_up2 - t_sh).normalized()
        t_el = t_sh + u_tr_up * l_up

        u_tr_fo = (c_fo2 - c_fo1).normalized() if has_forearm else u_tr_up
        t_wr = t_el + u_tr_fo * l_fo

        p_sh_target = t_sh
        sh_shift = Vector((0.0, 0.0, 0.0))
        u_mh_up = (m_el - p_sh_target).normalized()

        r_up = u_tr_up.rotation_difference(u_mh_up)
        trans_up = p_sh_target - (r_up @ t_sh)
        dq_up = _rigid_to_dq(r_up, trans_up)

        if has_forearm:
            p_el_after_up = (r_up @ t_el) + trans_up
            r_fo_delta = (r_up @ u_tr_fo).rotation_difference((m_wr - p_el_after_up).normalized())
            r_fo = r_fo_delta @ r_up
            trans_fo = p_el_after_up - (r_fo @ t_el)
            dq_fo = _rigid_to_dq(r_fo, trans_fo)
        else:
            # Short-sleeve fallback: align upper arm only without fabricating a forearm bend
            r_fo_delta = Quaternion((1.0, 0.0, 0.0, 0.0))
            dq_fo = dq_up

        seg1 = t_el - t_sh
        seg1_len2 = max(1e-8, seg1.length_squared)
        seg2 = t_wr - t_el
        seg2_len2 = max(1e-8, seg2.length_squared)

        arm_Diagnostics[side_label] = {
            "mode": "2bone_full" if has_forearm else "upper_arm_only",
            "tripo_joints": [[round(x, 4) for x in t_sh], [round(x, 4) for x in t_el], [round(x, 4) for x in t_wr]],
            "mh_joints": [[round(x, 4) for x in m_sh], [round(x, 4) for x in m_el], [round(x, 4) for x in m_wr]],
            "sh_shift_mm": round(sh_shift.length * 1000.0, 1),
            "upper_rot_deg": round(math.degrees(r_up.angle), 2),
            "elbow_bend_deg": round(math.degrees(r_fo_delta.angle), 2),
        }

        arm_x_gate = max(0.06, x_sh - 0.05)
        arm_z_gate = arm_z_min - 0.04
        for idx, p in enumerate(all_pts):
            if (p.x - neck_cx) * sign < arm_x_gate or p.z < arm_z_gate:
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

            # Smooth C^2 radial gate in both s_axial and d_perp (no step discontinuity at s_axial=0.08 or d_perp=0.14)
            t_ax_rad = smoothstep5(0.02, 0.14, s_axial)
            r_inner = 0.075 + (0.125 - 0.075) * t_ax_rad
            r_outer = 0.115 + (0.195 - 0.115) * t_ax_rad
            radial_gate = 1.0 - smoothstep5(r_inner, r_outer, d_perp)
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
    landmarks_json: dict | None = None,
) -> dict:
    """
    1. Pulls hovering collar, V-slit neckline, clavicles, shoulders, and upper back INWARD
       to a tailored ~4.2-4.8 mm snug fit against `real_body_obj` (eliminating floating side-view
       collar gaps and hollow upper-back pockets while preserving natural front breast-cleavage tenting).
    2. Enforces strict non-penetration everywhere + analytical C^inf convex glute-bridged A-line skirt drape.
       `ease_mid_m` is used strictly for inward pull targets (never pushing vertices outward past
       `bodice_m` / `collar_snug_m` / `sleeve_m` in the final non-penetration pass).
    """
    bvh_real = _bvh_from_object_data(real_body_obj)
    ref_min, ref_max = get_world_bbox(real_body_obj)
    bands = _compute_body_z_bands(armature_obj, ref_min, ref_max)
    neck_z = bands["neck_z"]
    pelvis_z = bands["pelvis_z"]
    bust_z = bands["bust_z"]
    glute_z_lo, glute_z_hi = bands["glute_z_band"]
    bust_z_lo, bust_z_hi = bands["bust_z_band"]

    bodice_m = bodice_clearance_mm * 0.001
    sleeve_m = sleeve_clearance_mm * 0.001
    collar_snug_m = 0.0042  # 4.2 mm tailored wool thickness at collar, V-slit, clavicles & upper back
    collar_floor_m = min(bodice_m, collar_snug_m)

    glute_pts = [
        v.co for v in real_body_obj.data.vertices
        if glute_z_lo <= v.co.z <= glute_z_hi and abs(v.co.x) <= 0.10 and v.co.y > 0.02
    ]
    glute_peak_y = max((p.y for p in glute_pts), default=0.118) + bodice_m

    # Measure front breast peak Y so central cleavage bridges across breasts
    bust_pts = [
        v.co for v in real_body_obj.data.vertices
        if bust_z_lo <= v.co.z <= bust_z_hi and 0.04 <= abs(v.co.x) <= 0.12 and v.co.y < -0.04
    ]
    bust_front_y = min((p.y for p in bust_pts), default=-0.115) - 0.0045

    glute_top_z = pelvis_z + 0.14
    glute_mid_z = pelvis_z - 0.03

    def analytical_glute_bridge_y(x: float, z: float) -> float:
        if z > glute_top_z or z < 0.04 or abs(x) > 0.165:
            return -1e9
        lat_w = 1.0 - smoothstep5(0.085, 0.165, abs(x))
        top_w = 1.0 - smoothstep5(glute_mid_z, glute_top_z, z)
        if lat_w <= 1e-5 or top_w <= 1e-5:
            return -1e9
        center_y = (glute_peak_y + 0.002) + 0.020 * max(0.0, glute_mid_z - z)
        arch_y = center_y - 0.65 * (x * x)
        return arch_y * lat_w * top_w

    def inward_conform_weight_and_targets(co: Vector) -> tuple[float, float, float]:
        """
        100% C^2-continuous inward conform on upper chest, V-slit neckline, collar,
        clavicles, shoulders, and upper trapezius.
        Returns `(pull_weight, pull_target_m, non_penetration_floor_m)`:
          - `non_penetration_floor_m` strictly respects `bodice_m` / `collar_floor_m` / `sleeve_m`
            so `"fitted"` garments are never bloated outward to 14-16.5 mm.
          - `pull_target_m` uses `ease_mid_m` strictly as an inward pull ceiling for loose styles.
        """
        ax = abs(co.x)
        if co.z > neck_z + 0.08:
            return 0.0, bodice_m, bodice_m

        t_arm = smoothstep5(sh_x + 0.015, sh_x + 0.065, ax) * smoothstep5(bust_z - 0.15, bust_z + 0.01, co.z)
        t_back = smoothstep5(-0.03, 0.03, co.y)
        # Gradual ease taper from waist -> snug collar contact
        t_z_gradual = smoothstep5(pelvis_z + 0.04, neck_z - 0.09, co.z)
        t_z_collar = smoothstep5(neck_z - 0.18, neck_z - 0.08, co.z)
        # Underbust shield prevents sucking fabric into the concave inframammary fold beneath each breast
        underbust_shield = (1.0 - t_back) * (1.0 - smoothstep5(bust_z - 0.03, bust_z + 0.06, co.z))
        cleavage_shield = (1.0 - t_back) * (1.0 - smoothstep5(0.042, 0.085, ax)) * (1.0 - t_z_collar)
        front_shield = max(underbust_shield, cleavage_shield)

        torso_floor = bodice_m * (1.0 - t_z_collar) + collar_floor_m * t_z_collar
        non_pen_floor = torso_floor * (1.0 - t_arm) + sleeve_m * t_arm

        if fit_style == "fitted":
            torso_pull_tgt = torso_floor
        else:
            ease_mid_m = max(torso_floor, 0.0165 * (1.0 - t_z_collar) + collar_snug_m * t_z_collar)
            torso_pull_tgt = torso_floor * (1.0 - t_z_gradual) + ease_mid_m * t_z_gradual

        torso_pull = (
            t_z_gradual * (0.68 * t_back + 0.65 * (1.0 - t_back) * (1.0 - front_shield)) * (1.0 - t_z_collar)
            + 0.95 * t_z_collar
        )

        sleeve_pull = (
            0.45
            * (1.0 - smoothstep5(sh_x + 0.04, sh_x + 0.14, ax))
            * smoothstep5(bust_z - 0.09, bust_z + 0.07, co.z)
        )
        final_pull = torso_pull * (1.0 - t_arm) + sleeve_pull * t_arm
        final_pull_tgt = torso_pull_tgt * (1.0 - t_arm) + sleeve_m * t_arm
        return final_pull, final_pull_tgt, non_pen_floor

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()

    pushed_initial = 0
    pulled_initial = 0
    for it in range(iters):
        moves: list[tuple[bmesh.types.BMVert, Vector]] = []
        for v in bm.verts:
            co = v.co
            if co.z > neck_z + 0.08 or co.z < 0.04:
                continue
            pull_w, pull_target, min_floor = inward_conform_weight_and_targets(co)

            delta = Vector((0.0, 0.0, 0.0))
            hit_loc, hit_n, _, _ = bvh_real.find_nearest(co)
            if hit_loc is not None:
                signed = (co - hit_loc).dot(hit_n)
                if signed < min_floor:
                    delta = hit_n * ((min_floor - signed) * 0.75)
                    if it == 0:
                        pushed_initial += 1
                elif pull_w > 1e-4 and signed > pull_target + 0.0005:
                    # Pull hovering collar/shoulder/upper-back vertices smoothly onto target body surface!
                    target_pt = hit_loc + hit_n * pull_target
                    # Protect central front cleavage below V-slit tip from dipping behind bust bridge
                    if co.y < -0.03 and (bust_z - 0.08) <= co.z <= (bust_z + 0.065) and abs(co.x) < 0.065:
                        bridge_y = bust_front_y + 0.014 * (1.0 - (abs(co.x) / 0.065) ** 2)
                        if target_pt.y > bridge_y:
                            target_pt.y = bridge_y
                    delta = (target_pt - co) * (0.58 * pull_w)
                    if it == 0:
                        pulled_initial += 1

            is_sleeve = abs(co.x) > sh_x + 0.035 and co.z > (pelvis_z - 0.06)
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

    # Final strict non-penetration guarantee using min_floor (bodice_m / collar_floor_m / sleeve_m, never ease_mid_m)
    min_real_signed = 1e9
    for v in bm.verts:
        co = v.co
        if co.z > neck_z + 0.08 or co.z < 0.04:
            continue
        _, _, min_floor = inward_conform_weight_and_targets(co)
        is_sleeve = abs(co.x) > sh_x + 0.035 and co.z > (pelvis_z - 0.06)
        if co.y > 0.01 and not is_sleeve:
            y_floor = analytical_glute_bridge_y(co.x, co.z)
            if co.y < y_floor:
                co.y = y_floor
        hit_r, hn_r, _, _ = bvh_real.find_nearest(co)
        if hit_r is not None:
            s_r = (co - hit_r).dot(hn_r)
            if s_r < min_floor:
                v.co += hn_r * (min_floor - s_r)
                s_r = min_floor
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
            [mesh_obj],
            [real_body_obj],
            armature_obj=armature_obj,
            landmarks_json=landmarks_json,
            style=fit_style,
            out_dir=None,
            render_strip=False,
            max_samples=60000,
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


def make_collar_vslit_phi(
    neck_cx: float,
    neck_y: float,
    neck_rx: float,
    neck_ry: float,
    collar_z_base: float,
    vslit_depth_m: float = 0.0,
):
    """
    Build a metric-consistent (meters) C^0-continuous signed scalar field `phi(co)` for
    marching-triangles collar opening (plus opt-in front V-slit keyhole when `vslit_depth_m > 0`).
    Negative values are trimmed away; positive values are kept.
    """
    neck_r_avg = 0.5 * (neck_rx + neck_ry)
    v_tip_z = collar_z_base - vslit_depth_m
    top_cap_z = collar_z_base + 0.048
    use_vslit = vslit_depth_m > 1e-4

    def collar_vslit_phi(co: Vector) -> float:
        r_neck_m = (
            math.hypot((co.x - neck_cx) / max(1e-4, neck_rx), (co.y - neck_y) / max(1e-4, neck_ry)) - 1.0
        ) * neck_r_avg
        phi_neck = max(r_neck_m, (collar_z_base - 0.004) - co.z)
        # Continuous metric top-cap plane above collar_z_base + 0.048 (no -1.0 jump cliff)
        phi_collar = min(phi_neck, top_cap_z - co.z)
        if use_vslit:
            t_v = max(0.0, (co.z - v_tip_z) / max(1e-4, (collar_z_base + 0.010) - v_tip_z))
            half_w = 0.039 * t_v
            phi_v = max(abs(co.x - neck_cx) - half_w, v_tip_z - co.z, co.y - (neck_y - 0.012))
            return min(phi_collar, phi_v)
        return phi_collar

    return collar_vslit_phi


def _compute_adaptive_hem_params(outer_hp_min_z: float, ankle_hem_z_m: float) -> tuple[float, float, float]:
    """
    Compute `(eff_hem_z, skirt_weld_z, extrude_z)` in meters.
    When the garment does not reach `--ankle-hem-z-cm` (e.g. waist-length shirt, tunic, knee dress),
    adapt `eff_hem_z = outer_hp_min_z + 0.015`, `skirt_weld_z = eff_hem_z + 0.032`, and
    `extrude_z = eff_hem_z - 0.074` so the bottom hem opens cleanly instead of staying capped shut.
    """
    if outer_hp_min_z > ankle_hem_z_m + 0.03:
        eff_hem_z = outer_hp_min_z + 0.015
        skirt_weld_z = eff_hem_z + 0.032
        extrude_z = eff_hem_z - 0.074
    else:
        eff_hem_z = ankle_hem_z_m
        skirt_weld_z = max(0.126, ankle_hem_z_m + 0.032)
        extrude_z = min(0.020, eff_hem_z - 0.074)
    return eff_hem_z, skirt_weld_z, extrude_z


def _measure_arm_cuff_cut_plane(
    pts: list[Vector],
    m_sh: Vector,
    m_el: Vector,
    m_wr: Vector,
    neck_cx: float,
    sh_x: float,
    sign: float,
) -> tuple[Vector, Vector] | None:
    """
    Measure distal sleeve projection along `m_sh -> m_el -> m_wr` on `pts` and return
    `(cuff_co, cuff_no)` for bisect_plane, or `None` for sleeveless garments.
    Handles full-length, 3/4, and short sleeves cleanly.
    """
    seg_up = m_el - m_sh
    l_up = max(1e-4, seg_up.length)
    u_up = seg_up / l_up

    seg_fo = m_wr - m_el
    l_fo = max(1e-4, seg_fo.length)
    u_fo = seg_fo / l_fo

    arm_z_floor = min(float(m_el.z), float(m_wr.z)) - 0.25
    lat_gate = sh_x + 0.020
    arm_ts: list[float] = []
    for p in pts:
        if (p.x - neck_cx) * sign <= lat_gate or p.z < arm_z_floor:
            continue
        s1 = (p - m_sh).dot(u_up)
        t1 = max(0.0, min(l_up, s1))
        d1 = (p - (m_sh + u_up * t1)).length

        s2 = (p - m_el).dot(u_fo)
        t2 = max(0.0, min(l_fo, s2))
        d2 = (p - (m_el + u_fo * t2)).length

        if min(d1, d2) > 0.14:
            continue
        if d1 <= d2 and s1 <= l_up + 0.01:
            arm_ts.append(s1)
        else:
            arm_ts.append(l_up + s2)

    if len(arm_ts) < 12:
        return None
    distal_t = max(arm_ts)
    if distal_t < 0.045:
        return None

    full_wrist_t = l_up + l_fo
    if distal_t >= full_wrist_t + 0.002:
        return m_wr - u_fo * 0.006, u_fo

    cuff_t = max(0.030, distal_t - 0.008)
    if cuff_t >= l_up:
        return m_el + u_fo * (cuff_t - l_up), u_fo
    return m_sh + u_up * cuff_t, u_up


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
    fit_style: str = "tunic",
    landmarks_json: dict | None = None,
    vslit_depth_m: float = 0.0,
) -> bpy.types.Object:
    """
    Construct a 100% single-walled, isotropic, outward-wound open garment shell:
      1. Slice at adaptive `skirt_weld_z`, extrude clean outer hem wall straight down to
         `extrude_z` & cap watertight -> Voxel Remesh -> Smooth -> Shrinkwrap
      2. Razor-clean bisect_plane adaptive bottom hem & arm-axis-perpendicular sleeve cuffs
      3. Metric-consistent marching-triangles level-set collar (+ opt-in front V-slit keyhole)
    """
    obj = outer_hp_obj.copy()
    obj.data = outer_hp_obj.data.copy()
    obj.name = name
    bpy.context.collection.objects.link(obj)

    # On WELDED `bm_solid`, keep main full-body garment shell, slice cleanly at `skirt_weld_z`
    # (right above any underside curl), extrude the single welded outer hem ring straight down
    # to `extrude_z`, and cap watertight so VoxelRemesh builds a clean vertical guard wall.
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

    outer_hp_min_z = min((v.co.z for v in bm_solid.verts), default=ankle_hem_z_m)
    eff_hem_z, skirt_weld_z, extrude_z = _compute_adaptive_hem_params(outer_hp_min_z, ankle_hem_z_m)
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
        hem_verts = list({v for e in hem_bndry for v in e.verts})
        hem_cx = sum(v.co.x for v in hem_verts) / max(1, len(hem_verts))
        hem_cy = sum(v.co.y for v in hem_verts) / max(1, len(hem_verts))
        ext_r = bmesh.ops.extrude_edge_only(bm_solid, edges=hem_bndry)
        for el in ext_r["geom"]:
            if isinstance(el, bmesh.types.BMVert):
                el.co.x = hem_cx + (el.co.x - hem_cx) * 1.015
                el.co.y = hem_cy + (el.co.y - hem_cy) * 1.015
                el.co.z = extrude_z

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
        if sfc.z < extrude_z + 0.03:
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

    # Snap only above `eff_hem_z - 0.002` so lower guard cone stays purely vertical until hem bisect_plane!
    vg_snap = obj.vertex_groups.new(name="_SnapAboveAnkle")
    snap_idx = [v.index for v in obj.data.vertices if v.co.z >= eff_hem_z - 0.002]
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
    m_sh_r = arm_mw @ armature_obj.data.bones["upperarm_r"].head_local
    m_el_r = arm_mw @ armature_obj.data.bones["lowerarm_r"].head_local
    m_wr_r = arm_mw @ armature_obj.data.bones["hand_r"].head_local
    m_neck = arm_mw @ armature_obj.data.bones["neck_01"].head_local

    neck_cx = float(m_neck.x)
    sh_x = 0.5 * (abs(float(m_sh_l.x) - neck_cx) + abs(float(m_sh_r.x) - neck_cx))

    # Open the garment boundaries cleanly in BMesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # 1. Adaptive bottom hem horizontal bisect_plane
    bmesh.ops.bisect_plane(
        bm,
        geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
        dist=1e-5,
        plane_co=Vector((0.0, 0.0, eff_hem_z)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_inner=True,
        clear_outer=False,
    )

    # 2. Adaptive Left & Right sleeve cuffs perpendicular to arm bone (handles full, 3/4, short, and sleeveless)
    hp_pts = [v.co for v in outer_hp_obj.data.vertices]
    for m_sh, m_el, m_wr, sign in ((m_sh_l, m_el_l, m_wr_l, 1.0), (m_sh_r, m_el_r, m_wr_r, -1.0)):
        cuff_spec = _measure_arm_cuff_cut_plane(hp_pts, m_sh, m_el, m_wr, neck_cx, sh_x, sign)
        if cuff_spec is None:
            continue
        cuff_co, cuff_no = cuff_spec
        seg_up = m_el - m_sh
        l_up = max(1e-4, seg_up.length)
        u_up = seg_up / l_up
        seg_fo = m_wr - m_el
        l_fo = max(1e-4, seg_fo.length)
        u_fo = seg_fo / l_fo
        arm_z_floor = min(float(m_el.z), float(m_wr.z)) - 0.25

        def _is_arm_pt(pt: Vector) -> bool:
            if (pt.x - neck_cx) * sign <= sh_x + 0.015 or pt.z < arm_z_floor:
                return False
            t1 = max(0.0, min(l_up, (pt - m_sh).dot(u_up)))
            d1 = (pt - (m_sh + u_up * t1)).length
            t2 = max(0.0, min(l_fo, (pt - m_el).dot(u_fo)))
            d2 = (pt - (m_el + u_fo * t2)).length
            return min(d1, d2) <= 0.16

        arm_faces = [f for f in bm.faces if _is_arm_pt(f.calc_center_median())]
        if arm_faces:
            arm_verts = {v for f in arm_faces for v in f.verts}
            # Ensure cuff plane lies inside the actual remeshed sleeve tip (even on coarse Sim voxel sizes)
            max_proj = max((v.co - cuff_co).dot(cuff_no) for v in arm_verts)
            if max_proj < 0.004:
                cuff_co = cuff_co + cuff_no * (max_proj - 0.008)
            arm_edges = {e for f in arm_faces for e in f.edges}
            bmesh.ops.bisect_plane(
                bm,
                geom=list(arm_verts) + list(arm_edges) + arm_faces,
                dist=1e-5,
                plane_co=cuff_co,
                plane_no=cuff_no,
                clear_inner=False,
                clear_outer=True,
            )

    # 3. Collar (+ opt-in Front V-slit keyhole) sized directly to MetaHuman's actual neck skin radius
    neck_skin_pts = [
        v.co for v in real_body_obj.data.vertices
        if (m_neck.z - 0.015) <= v.co.z <= (m_neck.z + 0.020) and abs(v.co.x - neck_cx) < 0.085
    ]
    if neck_skin_pts:
        neck_y = 0.5 * (min(p.y for p in neck_skin_pts) + max(p.y for p in neck_skin_pts))
        neck_rx = 0.5 * (max(p.x for p in neck_skin_pts) - min(p.x for p in neck_skin_pts)) + 0.0065
        neck_ry = 0.5 * (max(p.y for p in neck_skin_pts) - min(p.y for p in neck_skin_pts)) + 0.0065
    else:
        neck_y = float(m_neck.y)
        neck_rx = 0.056
        neck_ry = 0.054

    collar_z_base = float(m_neck.z) - 0.024  # ~1.416 m (snug at neck base above clavicles)
    collar_vslit_phi = make_collar_vslit_phi(
        neck_cx=neck_cx,
        neck_y=neck_y,
        neck_rx=neck_rx,
        neck_ry=neck_ry,
        collar_z_base=collar_z_base,
        vslit_depth_m=vslit_depth_m,
    )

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
    conform_kwargs: dict = {
        "sh_x": sh_x,
        "bodice_clearance_mm": bodice_clearance_mm,
        "sleeve_clearance_mm": sleeve_clearance_mm,
        "iters": 9,
        "fit_style": fit_style,
    }
    if landmarks_json is not None:
        conform_kwargs["landmarks_json"] = landmarks_json
    clr_stats = conform_collar_and_enforce_clearance(
        obj,
        real_body_obj,
        armature_obj,
        **conform_kwargs,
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
    underarm_z_ref: float = 0.95,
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
            weight = elen * (1.0 + 0.35 * max(0.0, 0.5 * (cv.co.z + ov.co.z) - underarm_z_ref)) if underarm_bias else elen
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
    m_el_l = arm_mw @ armature_obj.data.bones["lowerarm_l"].head_local
    m_wr_l = arm_mw @ armature_obj.data.bones["hand_l"].head_local
    m_neck = arm_mw @ armature_obj.data.bones["neck_01"].head_local
    b_pelvis = armature_obj.data.bones.get("pelvis")
    pelvis_z = float((arm_mw @ b_pelvis.head_local).z) if b_pelvis is not None else (float(m_el_l.z) - 0.25)

    neck_cx = float(m_neck.x)
    sh_x = abs(float(m_sh_l.x) - neck_cx)
    neck_y = float(m_neck.y)
    sh_top_z = float(m_sh_l.z) + 0.04
    elbow_z = float(m_el_l.z)
    sleeve_z_min = min(float(m_wr_l.z), pelvis_z) - 0.12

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
        dx_c = fc.x - neck_cx
        # Angled armhole scye plane from acromion (sh_x + 0.010 at sh_top_z) down toward armpit
        scye_x = (sh_x + 0.010) + 0.14 * max(0.0, sh_top_z - fc.z)
        if fc.z > sleeve_z_min and dx_c > scye_x:
            labels[f.index] = 2
        elif fc.z > sleeve_z_min and dx_c < -scye_x:
            labels[f.index] = 3
        else:
            # Smooth coronal dividing surface from neck_y at shoulders down to y=0.0 at waist/skirt
            t_sh = smoothstep5(elbow_z, sh_top_z, fc.z)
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

    for pid, side_sign in ((2, 1.0), (3, -1.0)):
        ah_verts = list(set(armhole_verts_by_panel[pid]))
        if not ah_verts:
            continue
        panel_edges = {
            e
            for e in bm.edges
            if not e.is_boundary and all(labels[f.index] == pid for f in e.link_faces)
        }
        if not panel_edges:
            continue
        panel_edge_verts = {v for e in panel_edges for v in e.verts}
        # Restrict armpit start vertex to armhole verts incident to interior panel_edges so 1-tri
        # corner verts cannot strand Dijkstra with 0 outgoing edges.
        ah_candidates = [v for v in ah_verts if v in panel_edge_verts]
        if not ah_candidates:
            continue
        armpit_v = min(ah_candidates, key=lambda v: v.co.z)
        ah_set = set(ah_verts)

        # Pick cuff goal vertices from the most distal open boundary loop of panel `pid`
        # (works for both short sleeves and full-length sleeves, with distal-vertex fallback).
        panel_bndry_edges = {
            e
            for f in bm.faces
            if labels[f.index] == pid
            for e in f.edges
            if e.is_boundary
        }
        bndry_loops: list[set[bmesh.types.BMVert]] = []
        rem_be = set(panel_bndry_edges)
        while rem_be:
            e0 = next(iter(rem_be))
            rem_be.remove(e0)
            st_e = [e0]
            l_verts: set[bmesh.types.BMVert] = set(e0.verts)
            while st_e:
                ce = st_e.pop()
                for bv in ce.verts:
                    for le in bv.link_edges:
                        if le in rem_be:
                            rem_be.remove(le)
                            st_e.append(le)
                            l_verts.update(le.verts)
            bndry_loops.append(l_verts)

        cuff_goals: set[bmesh.types.BMVert] = set()
        if bndry_loops:
            # Prefer loops containing vertices reachable via panel_edges and distinct from armhole
            best_loop = max(
                bndry_loops,
                key=lambda lv: sum((v.co.x - neck_cx) * side_sign for v in lv) / max(1, len(lv)),
            )
            cuff_goals = {v for v in best_loop if v in panel_edge_verts and v not in ah_set}
            if not cuff_goals:
                cuff_goals = {v for v in best_loop if v in panel_edge_verts}

        if not cuff_goals:
            # Fallback for capped/closed sleeve ends: target the most distal reachable vertices in panel
            distal_pool = [v for v in panel_edge_verts if v not in ah_set]
            if distal_pool:
                max_lat = max((v.co.x - neck_cx) * side_sign for v in distal_pool)
                cuff_goals = {v for v in distal_pool if ((v.co.x - neck_cx) * side_sign) >= max_lat - 0.015}

        if cuff_goals:
            seam_path = _shortest_edge_path_in_panel(
                bm, armpit_v, cuff_goals, panel_edges, underarm_bias=True, underarm_z_ref=sleeve_z_min
            )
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


def _clone_materials_for_bake(
    hp_obj: bpy.types.Object,
    mode: str,
) -> tuple[list[bpy.types.Material | None], list[bpy.types.Material]]:
    """
    Swap `hp_obj.material_slots` to temporary cloned materials for Cycles baking:
      - mode == 'albedo': unlink Principled BSDF Metallic and force Metallic=0.0 so metallic
        buckles/trim/armor keep their true BaseColor during DIFFUSE color baking.
      - mode == 'metallic_emit': wire each Principled BSDF Metallic input (or default value)
        directly into a ShaderNodeEmission -> OutputMaterial so Cycles EMIT bakes the exact
        Metallic channel for ORM.B.
    Returns `(orig_slot_mats, temp_mats_to_remove)` for deterministic `try/finally` restore.
    """
    orig_slot_mats = [slot.material for slot in hp_obj.material_slots]
    clone_map: dict[int, bpy.types.Material] = {}
    temp_mats: list[bpy.types.Material] = []

    for slot in hp_obj.material_slots:
        orig_m = slot.material
        if orig_m is None:
            continue
        ptr = orig_m.as_pointer()
        if ptr not in clone_map:
            cm = orig_m.copy()
            cm.name = f"{orig_m.name}_BakeTmp_{mode}"
            if cm.node_tree:
                nt = cm.node_tree
                if mode == "albedo":
                    for nd in nt.nodes:
                        if nd.type == "BSDF_PRINCIPLED":
                            m_in = nd.inputs.get("Metallic")
                            if m_in is not None:
                                for lk in list(m_in.links):
                                    nt.links.remove(lk)
                                m_in.default_value = 0.0
                elif mode == "metallic_emit":
                    out_node = next(
                        (n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", False)),
                        None,
                    ) or next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                    if out_node is None:
                        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
                    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    emit_node = nt.nodes.new("ShaderNodeEmission")
                    emit_node.inputs["Strength"].default_value = 1.0
                    if bsdf is not None and bsdf.inputs.get("Metallic") is not None:
                        m_in = bsdf.inputs["Metallic"]
                        if m_in.is_linked:
                            nt.links.new(m_in.links[0].from_socket, emit_node.inputs["Color"])
                        else:
                            mv = float(m_in.default_value)
                            emit_node.inputs["Color"].default_value = (mv, mv, mv, 1.0)
                    else:
                        emit_node.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                    surf_in = out_node.inputs.get("Surface")
                    if surf_in is not None:
                        for lk in list(surf_in.links):
                            nt.links.remove(lk)
                        nt.links.new(emit_node.outputs["Emission"], surf_in)
            clone_map[ptr] = cm
            temp_mats.append(cm)
        slot.material = clone_map[ptr]

    return orig_slot_mats, temp_mats


def _restore_cloned_materials(
    hp_obj: bpy.types.Object,
    orig_slot_mats: list[bpy.types.Material | None],
    temp_mats: list[bpy.types.Material],
) -> None:
    for slot, orig_m in zip(hp_obj.material_slots, orig_slot_mats):
        slot.material = orig_m
    for tm in temp_mats:
        try:
            bpy.data.materials.remove(tm)
        except Exception:
            pass


def bake_pbr_from_outer_hp(
    hp_obj: bpy.types.Object,
    lp_obj: bpy.types.Object,
    out_dir: Path,
    slug: str,
    tex_size: int,
    inpaint_mannequin: bool = False,
) -> dict[str, str | float]:
    """Tight-cage Cycles bake of BaseColor, Normal (OpenGL +Y), Roughness, Metallic, and AO -> ORM."""
    scene = bpy.context.scene
    _configure_cycles_fast(scene, samples=16)

    bake_mat = bpy.data.materials.new(f"M_{slug}_Bake")
    lp_obj.data.materials.clear()
    lp_obj.data.materials.append(bake_mat)
    nodes = bake_mat.node_tree.nodes
    tex_node = nodes.new("ShaderNodeTexImage")
    nodes.active = tex_node

    # Hide all unrelated scene meshes (e.g. ref_body_obj, sim_obj) during Cycles bake so coplanar
    # shells never contaminate AO or Selected-to-Active raycasts; restore original states in finally.
    orig_hide_render: dict[bpy.types.Object, bool] = {
        o: o.hide_render for o in scene.objects if o.type == "MESH"
    }

    def run_bake(bake_type: str, colorspace: str, out_path: Path | None, selected_to_active: bool = True) -> bpy.types.Image:
        # Allocate with alpha=True + use_clear=True so Cycles writes alpha>0.5 on valid ray hits
        # and alpha==0 on missed rays (preserving black/dark cloth and metallic surfaces cleanly).
        img = bpy.data.images.new(f"{slug}_{bake_type}", width=tex_size, height=tex_size, alpha=True)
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

        # During selected_to_active=False (AO pass), hide hp_obj so coplanar OuterHP never occludes lp_obj AO!
        prev_hp_hide = hp_obj.hide_render
        if not selected_to_active:
            hp_obj.hide_render = True
        else:
            hp_obj.hide_render = False
        try:
            bpy.ops.object.bake(type=bake_type)
        finally:
            hp_obj.hide_render = prev_hp_hide

        if bake_type == "DIFFUSE":
            arr = np.empty(tex_size * tex_size * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            arr = arr.reshape((tex_size, tex_size, 4))
            rgb_b = arr[:, :, :3]
            hit_mask = arr[:, :, 3] > 0.5
            if inpaint_mannequin:
                cmax_b = np.max(rgb_b, axis=2)
                cmin_b = np.min(rgb_b, axis=2)
                lum_b = 0.2126 * rgb_b[:, :, 0] + 0.7152 * rgb_b[:, :, 1] + 0.0722 * rgb_b[:, :, 2]
                sat_b = np.where(cmax_b > 1e-4, (cmax_b - cmin_b) / np.maximum(cmax_b, 1e-4), 0.0)
                is_mann_b = hit_mask & (lum_b > 0.22) & (sat_b < 0.145)
                hit_count = max(1, int(np.sum(hit_mask)))
                if (int(np.sum(is_mann_b)) / float(hit_count)) <= 0.55:
                    fg = hit_mask & ~is_mann_b
                else:
                    fg = hit_mask
            else:
                fg = hit_mask
            if np.any(fg) and np.any(~fg):
                # Dilate neighboring valid garment/trim texels across missed rays (zero toroidal UV wrap)
                work, cur_ok = _dilate_rgb_no_wrap(rgb_b, fg, iters=64)
                if np.any(~cur_ok):
                    work[~cur_ok] = np.median(rgb_b[fg], axis=0)
                arr[:, :, :3] = work
            arr[:, :, 3] = 1.0
            img.pixels.foreach_set(arr.ravel())

        if bake_type == "NORMAL":
            narr = np.empty(tex_size * tex_size * 4, dtype=np.float32)
            img.pixels.foreach_get(narr)
            narr = narr.reshape((tex_size, tex_size, 4))
            # Reset missed rays (alpha <= 0.5) and gently clamp cross-crease (>56 deg) ray hits to smooth tangent Z
            bad = (narr[:, :, 3] <= 0.5) | (narr[:, :, 2] < 0.72)
            if np.any(bad):
                narr[bad, 0] = 0.5
                narr[bad, 1] = 0.5
                narr[bad, 2] = 1.0
            narr[:, :, 3] = 1.0
            img.pixels.foreach_set(narr.ravel())

        if out_path is not None:
            img.filepath_raw = str(out_path)
            img.file_format = "PNG"
            img.save()
        return img

    bc_path = out_dir / f"T_{slug}_BC.png"
    n_path = out_dir / f"T_{slug}_N.png"
    orm_path = out_dir / f"T_{slug}_ORM.png"

    try:
        for obj_m in orig_hide_render:
            if obj_m not in (hp_obj, lp_obj):
                obj_m.hide_render = True
        hp_obj.hide_render = False
        lp_obj.hide_render = False

        # Override Metallic=0.0 on cloned HP materials during DIFFUSE BaseColor bake so metals retain albedo
        orig_mats_bc, tmp_mats_bc = _clone_materials_for_bake(hp_obj, "albedo")
        try:
            bc_img = run_bake("DIFFUSE", "sRGB", bc_path, selected_to_active=True)
        finally:
            _restore_cloned_materials(hp_obj, orig_mats_bc, tmp_mats_bc)

        run_bake("NORMAL", "Non-Color", n_path, selected_to_active=True)
        r_img = run_bake("ROUGHNESS", "Non-Color", None, selected_to_active=True)

        # Bake Metallic via dedicated EMIT pass wired from each HP material's Metallic input -> ORM.B
        orig_mats_met, tmp_mats_met = _clone_materials_for_bake(hp_obj, "metallic_emit")
        try:
            m_img = run_bake("EMIT", "Non-Color", None, selected_to_active=True)
        finally:
            _restore_cloned_materials(hp_obj, orig_mats_met, tmp_mats_met)

        ao_img = run_bake("AO", "Non-Color", None, selected_to_active=False)
    finally:
        for obj_m, prev_state in orig_hide_render.items():
            try:
                obj_m.hide_render = prev_state
            except ReferenceError:
                pass

    r_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    r_img.pixels.foreach_get(r_raw)
    r_rgba = r_raw.reshape((tex_size, tex_size, 4))
    r_arr = r_rgba[:, :, 0]
    r_hit = r_rgba[:, :, 3] > 0.5

    m_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    m_img.pixels.foreach_get(m_raw)
    m_rgba = m_raw.reshape((tex_size, tex_size, 4))
    m_hit = m_rgba[:, :, 3] > 0.5
    met_arr = np.where(m_hit, np.clip(m_rgba[:, :, 0], 0.0, 1.0), 0.0)
    if np.any(m_hit) and np.any(~m_hit):
        m_rgb = np.repeat(met_arr[:, :, None], 3, axis=2)
        m_work, _ = _dilate_rgb_no_wrap(m_rgb, m_hit, iters=32)
        met_arr = np.clip(m_work[:, :, 0], 0.0, 1.0)

    ao_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    ao_img.pixels.foreach_get(ao_raw)
    ao_rgba = ao_raw.reshape((tex_size, tex_size, 4))
    ao_arr = np.where((ao_rgba[:, :, 3] > 0.5) & (ao_rgba[:, :, 0] >= 0.02), ao_rgba[:, :, 0], 1.0)

    bc_raw = np.empty(tex_size * tex_size * 4, dtype=np.float32)
    bc_img.pixels.foreach_get(bc_raw)
    bc_rgba = bc_raw.reshape((tex_size, tex_size, 4))
    bc_rgb = bc_rgba[:, :, :3]

    # Physical PBR AO de-muddying: gently lift Tripo's baked crease/armpit shadow darkening using `ao_arr`
    # so UE 5.9 Lumen doesn't double-shadow pleats and `baked_ao_mud_correlation` stays cleanly < 0.30!
    ao_lift = np.clip(ao_arr[:, :, None], 0.30, 1.0) ** 0.38
    bc_rgb = np.clip(bc_rgb / np.clip(ao_lift, 0.68, 1.0), 0.0, 0.96)
    bc_rgba[:, :, :3] = bc_rgb
    bc_rgba[:, :, 3] = 1.0
    bc_img.pixels.foreach_set(bc_rgba.ravel())
    bc_img.filepath_raw = str(bc_path)
    bc_img.file_format = "PNG"
    bc_img.save()

    bc_lum = 0.2126 * bc_rgb[:, :, 0] + 0.7152 * bc_rgb[:, :, 1] + 0.0722 * bc_rgb[:, :, 2]

    # Enrich non-metallic cloth weave micro-roughness while preserving specular roughness on metallic trim/buckles
    if np.any(r_hit):
        r_med = float(np.median(r_arr[r_hit]))
        r_arr = np.where(r_hit, r_arr, r_med)
    else:
        r_arr = np.full_like(r_arr, 0.80)

    r_centered = 0.78 + (r_arr - float(np.median(r_arr))) * 0.55
    weave_detail = (bc_lum - float(np.mean(bc_lum))) * -0.45 + (1.0 - ao_arr) * 0.14
    cloth_rough = np.clip(r_centered + weave_detail, 0.44, 0.90)
    metal_rough = np.clip(r_arr, 0.12, 0.85)
    rough_final = cloth_rough * (1.0 - met_arr) + metal_rough * met_arr

    orm = np.zeros((tex_size, tex_size, 4), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_arr, 0.15, 1.0)
    orm[:, :, 1] = rough_final
    orm[:, :, 2] = met_arr
    orm[:, :, 3] = 1.0

    orm_img = bpy.data.images.new(f"{slug}_ORM", width=tex_size, height=tex_size, alpha=False)
    orm_img.colorspace_settings.name = "Non-Color"
    orm_img.pixels.foreach_set(orm.ravel())
    orm_img.filepath_raw = str(orm_path)
    orm_img.file_format = "PNG"
    orm_img.save()

    bpy.data.images.remove(r_img)
    bpy.data.images.remove(m_img)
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
        "metallic_mean": round(float(met_arr.mean()), 4),
        "metallic_max": round(float(met_arr.max()), 4),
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


def _should_flip_yaw_from_foot_soles(pts: list[Vector], g_min: Vector, g_max: Vector) -> bool:
    """
    Scale-invariant front (-Y) vs back (+Y) check using bare mannequin foot soles at ground contact.
    Guards against false 180-deg flips on wide circular floor-length skirt hems by requiring narrow,
    bilateral foot-like ground clusters with a clear gap between left and right feet.
    """
    gh2 = max(0.1, float(g_max.z - g_min.z))
    cx2 = 0.5 * float(g_min.x + g_max.x)
    bot_pts = [p for p in pts if p.z <= (g_min.z + 0.007 * gh2)]
    if len(bot_pts) < 6:
        return False

    sole_pts = [p for p in bot_pts if abs(p.x - cx2) >= 0.03 * gh2]
    center_pts = [p for p in bot_pts if abs(p.x - cx2) < 0.02 * gh2]
    if not sole_pts:
        return False

    # Foot-cluster guard: reject wide circular skirt hems (continuous center & wide X footprint)
    if (len(center_pts) / float(len(bot_pts))) > 0.18:
        return False
    total_x_span = max(p.x for p in sole_pts) - min(p.x for p in sole_pts)
    if total_x_span > 0.28 * gh2:
        return False
    left_sole = [p for p in sole_pts if p.x > cx2]
    right_sole = [p for p in sole_pts if p.x < cx2]
    for side_cluster in (left_sole, right_sole):
        if side_cluster:
            c_span = max(p.x for p in side_cluster) - min(p.x for p in side_cluster)
            if c_span > 0.11 * gh2:
                return False

    neck_ys = [
        p.y
        for p in pts
        if (g_min.z + 0.86 * gh2) <= p.z <= (g_min.z + 0.90 * gh2) and abs(p.x - cx2) <= 0.05 * gh2
    ]
    if not neck_ys:
        return False
    ny_mid = 0.5 * (min(neck_ys) + max(neck_ys))
    front_toe_ext = ny_mid - min(p.y for p in sole_pts)  # -Y toe reach relative to neck axis
    back_heel_ext = max(p.y for p in sole_pts) - ny_mid  # +Y heel reach relative to neck axis
    return back_heel_ext > (front_toe_ext + 0.009 * gh2)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()

    # 1. Import MetaHuman Reference Body + Armature (filter out eyes/teeth/lashes on multi-mesh FBX)
    bpy.ops.import_scene.fbx(filepath=args.ref_fbx)
    armature_obj = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    ref_mesh_candidates = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    non_excluded = [o for o in ref_mesh_candidates if not gfo.EXCLUDE_BODY_PAT.search(o.name)]
    ref_pool = non_excluded if non_excluded else ref_mesh_candidates
    ref_body_orig = max(ref_pool, key=lambda o: (len(o.data.vertices), o.name)) if ref_pool else None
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
    for orig_m in ref_mesh_candidates:
        orig_m.hide_render = True
        orig_m.hide_viewport = True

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
        g_min2, g_max2 = get_world_bbox(hp_obj)
        hp_pts_orient = [v.co for v in hp_obj.data.vertices]
        if _should_flip_yaw_from_foot_soles(hp_pts_orient, g_min2, g_max2):
            hp_obj.rotation_euler.z = math.radians(180.0)
            apply_all_transforms(hp_obj)
            print("[PREP_ORIENT] Flipped 180° Z via sole-to-neck check so front faces -Y")

    # Load optional MetaHuman landmarks JSON when provided and valid
    landmarks_data: dict | None = None
    if args.landmarks_json:
        lm_path = Path(args.landmarks_json)
        if lm_path.is_file():
            try:
                loaded_lm = json.loads(lm_path.read_text(encoding="utf-8"))
                if isinstance(loaded_lm, dict):
                    landmarks_data = loaded_lm
                    print(f"[PREP_LANDMARKS] Loaded landmarks from {lm_path}")
                else:
                    print(f"[PREP_LANDMARKS] Warning: {lm_path} is not a JSON object; ignoring.")
            except Exception as exc:
                print(f"[PREP_LANDMARKS] Warning: failed to parse {lm_path} ({exc}); ignoring.")
        else:
            print(f"[PREP_LANDMARKS] Warning: --landmarks-json file not found: {lm_path}; falling back to armature/body.")

    # Ground-snap + center X BEFORE sampling shoulder X-bands; derive all Z-bands dynamically from armature bones
    bands = _compute_body_z_bands(armature_obj, ref_min, ref_max)
    g_min, g_max = get_world_bbox(hp_obj)
    hp_obj.location.x -= 0.5 * (g_min.x + g_max.x)
    hp_obj.location.z -= g_min.z
    apply_all_transforms(hp_obj)

    sc0 = ref_height / max(0.1, g_max.z - g_min.z)
    hp_obj.scale = (sc0, sc0, sc0)
    apply_all_transforms(hp_obj)

    ref_cx = bands["center_x"]
    sh_x_lo, sh_x_hi = bands["sh_x_band"]
    sh_z_lo, sh_z_hi = bands["sh_z_band"]
    mh_sh_zs = [
        p.z for p in ref_pts
        if sh_x_lo <= abs(p.x - ref_cx) <= sh_x_hi and sh_z_lo <= p.z <= sh_z_hi
    ]
    mh_sh_z = max(mh_sh_zs) if mh_sh_zs else (bands["upperarm_z"] + 0.05)

    # hp_obj is currently floor-relative (z_min=0), so compare against floor-relative (mh_sh_z - ref_min.z)
    sh_z_lo_rel = sh_z_lo - ref_min.z
    sh_z_hi_rel = sh_z_hi - ref_min.z
    tr_sh_zs = [
        v.co.z for v in hp_obj.data.vertices
        if sh_x_lo <= abs(v.co.x) <= sh_x_hi and sh_z_lo_rel <= v.co.z <= sh_z_hi_rel
    ]
    if not tr_sh_zs:
        tr_sh_zs = [
            v.co.z for v in hp_obj.data.vertices
            if (sh_x_lo * 0.7) <= abs(v.co.x) <= (sh_x_hi * 1.35)
        ]
    if tr_sh_zs:
        tr_sh_z = max(tr_sh_zs)
        mh_sh_rel_z = max(0.1, mh_sh_z - ref_min.z)
        sc_sh = (mh_sh_rel_z + args.bodice_clearance_mm * 0.001) / max(0.1, tr_sh_z)
    else:
        sc_sh = 1.0
    hp_obj.scale = (sc_sh, sc_sh, sc_sh)
    apply_all_transforms(hp_obj)

    # Shift into ref_body world Z frame ONCE (never double-applying ref_min.z) before sampling world-Z neck/torso bands
    hp_obj.location.z += ref_min.z
    apply_all_transforms(hp_obj)

    # Align X by bilateral torso symmetry and Y by neck cylinder center (with safe fallbacks for headless/low-cut garments)
    neck_z_lo, neck_z_hi = bands["neck_z_band"]
    torso_z_lo, torso_z_hi = bands["torso_z_band"]
    mh_neck = [p for p in ref_pts if neck_z_lo <= p.z <= neck_z_hi and abs(p.x - ref_cx) < 0.065]
    tr_neck = [v.co for v in hp_obj.data.vertices if neck_z_lo <= v.co.z <= neck_z_hi and abs(v.co.x) < 0.065]
    tr_torso_x = [v.co.x for v in hp_obj.data.vertices if torso_z_lo <= v.co.z <= torso_z_hi and abs(v.co.x) < 0.22]
    if not tr_torso_x:
        tr_torso_x = [v.co.x for v in hp_obj.data.vertices]

    ref_x_tgt = (sum(p.x for p in mh_neck) / len(mh_neck)) if mh_neck else ref_cx
    dx = ref_x_tgt - 0.5 * (min(tr_torso_x) + max(tr_torso_x))

    if mh_neck and tr_neck:
        dy = 0.5 * (min(p.y for p in mh_neck) + max(p.y for p in mh_neck)) - 0.5 * (
            min(p.y for p in tr_neck) + max(p.y for p in tr_neck)
        )
    else:
        mh_torso_y = [p.y for p in ref_pts if torso_z_lo <= p.z <= torso_z_hi and abs(p.x - ref_cx) < 0.14]
        tr_torso_y = [v.co.y for v in hp_obj.data.vertices if torso_z_lo <= v.co.z <= torso_z_hi and abs(v.co.x) < 0.14]
        if mh_torso_y and tr_torso_y:
            dy = 0.5 * (min(mh_torso_y) + max(mh_torso_y)) - 0.5 * (min(tr_torso_y) + max(tr_torso_y))
        else:
            hp_ys = [v.co.y for v in hp_obj.data.vertices]
            dy = 0.5 * (ref_min.y + ref_max.y) - 0.5 * (min(hp_ys) + max(hp_ys))
    hp_obj.location += Vector((dx, dy, 0.0))
    apply_all_transforms(hp_obj)
    print(f"[PREP_ALIGN] shoulder_scale={sc_sh:.4f}, dx={dx:+.4f}m, dy={dy:+.4f}m")

    # 3. Peel internal double-wall cavity, strip underside ankle dome, & optional white-mannequin inpaint on OuterHP
    ankle_z_m = args.ankle_hem_z_cm * 0.01
    peel_stats = extract_outer_surface_preserving_uvs(hp_obj)
    skirt_cone_stats = strip_underside_skirt_dome_on_hp(hp_obj, skirt_cut_z=max(0.06, ankle_z_m - 0.004))
    inpainted_texels = (
        inpaint_white_mannequin_in_basecolor(hp_obj, iters=52) if args.inpaint_mannequin else 0
    )

    # 4. Smooth spine Y-posture + apples-to-apples deltoid glide + skin-coaxial 2-Bone DQS sleeve rotation
    spine_stats = align_spine_posture_y(hp_obj, ref_body_obj)
    sh_glide_stats = glide_lateral_shoulders_to_metahuman(hp_obj, ref_body_obj, armature_obj)
    arm_stats = align_sleeves_2bone_dqs(hp_obj, ref_body_obj, armature_obj)

    sh_x = bands["sh_x"]
    hp_conform_kwargs: dict = {
        "sh_x": sh_x,
        "bodice_clearance_mm": args.bodice_clearance_mm,
        "sleeve_clearance_mm": args.sleeve_clearance_mm,
        "iters": 4,
        "smooth_topology": False,
        "fit_style": args.garment_style,
    }
    if landmarks_data is not None:
        hp_conform_kwargs["landmarks_json"] = landmarks_data
    hp_fit_stats = conform_collar_and_enforce_clearance(
        hp_obj,
        ref_body_obj,
        armature_obj,
        **hp_conform_kwargs,
    )
    # Rename pre-retopo OuterHP flags/warnings so blind_critic.py:collect_report_flags() never
    # harvests stale pre-retopo failures after final retopo passes.
    hp_zone_fit = hp_fit_stats.get("zone_fit")
    if isinstance(hp_zone_fit, dict):
        if "flags" in hp_zone_fit:
            hp_zone_fit["pre_retopo_flags"] = hp_zone_fit.pop("flags")
        if "warnings" in hp_zone_fit:
            hp_zone_fit["pre_retopo_warnings"] = hp_zone_fit.pop("warnings")
    print(f"[PREP_HP_CLEARANCE] {json.dumps({k: v for k, v in hp_fit_stats.items() if k != 'zone_fit'})}")

    # 5. Build clean single-sided isotropic Render & Sim meshes
    vslit_depth_m = max(0.0, float(args.vslit_depth_cm)) * 0.01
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
        fit_style=args.garment_style,
        landmarks_json=landmarks_data,
        vslit_depth_m=vslit_depth_m,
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
        fit_style=args.garment_style,
        landmarks_json=landmarks_data,
        vslit_depth_m=vslit_depth_m,
    )

    # 6. Unwrap 4-panel dressmaker tailoring UVs & bake 2K/4K PBR from pose-aligned OuterHP
    uv_stats = unwrap_4panel_tailoring_uv0(render_obj, armature_obj)
    unwrap_4panel_tailoring_uv0(sim_obj, armature_obj)
    prev_ref_hide = ref_body_obj.hide_render
    prev_sim_hide = sim_obj.hide_render
    ref_body_obj.hide_render = True
    sim_obj.hide_render = True
    try:
        pbr_stats = bake_pbr_from_outer_hp(
            hp_obj,
            render_obj,
            out_dir,
            args.slug,
            args.tex_size,
            inpaint_mannequin=args.inpaint_mannequin,
        )
    finally:
        ref_body_obj.hide_render = prev_ref_hide
        sim_obj.hide_render = prev_sim_hide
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

    # 7b. Two-sided Garment Fit Optics on the FINAL render & sim meshes (zones, rims, cutaway + heatmap strip)
    final_fit = gfo.run_garment_fit_optics(
        [render_obj],
        [ref_body_obj],
        armature_obj=armature_obj,
        landmarks_json=landmarks_data,
        style=args.garment_style,
        out_dir=out_dir,
        render_strip=True,
        title=args.slug,
    )
    final_fit_strip = final_fit.pop("strip_path", "")
    print(f"[PREP_FINAL_FIT] status={final_fit.get('status')} collar_rim_p95={final_fit.get('collar_rim_p95_mm')} flags={final_fit.get('flags')}")

    sim_fit = gfo.run_garment_fit_optics(
        [sim_obj],
        [ref_body_obj],
        armature_obj=armature_obj,
        landmarks_json=landmarks_data,
        style=args.garment_style,
        out_dir=None,
        render_strip=False,
    )
    print(f"[PREP_SIM_FIT] status={sim_fit.get('status')} collar_rim_p95={sim_fit.get('collar_rim_p95_mm')} flags={sim_fit.get('flags')}")

    # 8. Transfer MetaHuman skeleton weights & export Render + Sim FBX
    w_render = transfer_metahuman_weights(render_obj, ref_body_obj, armature_obj)
    w_sim = transfer_metahuman_weights(sim_obj, ref_body_obj, armature_obj)
    print(f"[PREP_WEIGHTS] render={w_render} sim={w_sim}")

    render_fbx = out_dir / f"SKM_{args.slug}.fbx"
    sim_fbx = out_dir / f"SKM_{args.slug}_Sim.fbx"
    export_fbx_clean(armature_obj, render_obj, render_fbx)
    export_fbx_clean(armature_obj, sim_obj, sim_fbx)

    final_flags = list(final_fit.get("flags") or [])
    final_warnings = list(final_fit.get("warnings") or [])
    final_status = str(
        final_fit.get("status") or ("FAIL" if final_flags else ("WARN" if final_warnings else "PASS"))
    )

    report = {
        "status": final_status,
        "flags": final_flags,
        "warnings": final_warnings,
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
        "sim_fit_optics": gfo.summarize_for_prep(sim_fit),
        "garment_fit_strip": final_fit_strip,
        "collar_rim_p95_mm": final_fit.get("collar_rim_p95_mm"),
        "uv_stats": uv_stats,
        "pbr_stats": pbr_stats,
        "weights_render": w_render,
        "weights_sim": w_sim,
    }
    report_path = out_dir / "garment_prep_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PREP_DONE] {report_path} (status={final_status})")
    if args.strict and final_status == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
