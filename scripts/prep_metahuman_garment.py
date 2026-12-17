"""
GameAssetPipeline — Reusable MetaHuman Garment Prep (Blender 5.3)

Converts a raw AI-generated 3D garment+mannequin GLB (Tripo H3.1 MV, Hunyuan, etc.)
into a clean, hollow, open-shell, non-penetrating, UE5 MetaHuman-rigged Render + Sim
FBX pair with re-baked PBR textures (BaseColor, ORM, Normal).

Usage:
  powershell -File scripts/run_blender.ps1 -ScriptPath scripts/prep_metahuman_garment.py -- ^
      --garment-glb output/.../tripo_mv.glb ^
      --ref-fbx output/.../mh_female_fullbody.fbx ^
      --landmarks-json output/.../mh_landmarks.json ^
      --out-dir output/medieval_tunic_dress/prepped ^
      --slug MedievalTunicDress
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

HELPER_BONE_PATTERN = re.compile(
    r"(latissimus|_pec_|_fwd_|_bck_|_in_|_out_|_bulge_|corrective|twist_02|deltoid|triceps|biceps|quad|calf_twist)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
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
    ap.add_argument("--ankle-hem-z-cm", type=float, default=9.5)
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--yaw-deg", type=float, default=None, help="Optional explicit Z yaw override in degrees.")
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


def find_base_color_image(obj: bpy.types.Object) -> bpy.types.Image | None:
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bc_in = node.inputs.get("Base Color")
                if bc_in and bc_in.is_linked:
                    src = bc_in.links[0].from_node
                    if src.type == "TEX_IMAGE" and src.image:
                        return src.image
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                return node.image
    return None


def sample_vertex_colors_from_uv(obj: bpy.types.Object, img: bpy.types.Image) -> np.ndarray:
    """Return (N_verts, 3) float32 sRGB [0..1] color sampled at each vertex's primary UV."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    out = np.full((n_verts, 3), 0.5, dtype=np.float32)
    if not mesh.uv_layers or img is None:
        return out

    w, h = img.size[0], img.size[1]
    if w == 0 or h == 0:
        return out
    px = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, :3]

    uv_layer = mesh.uv_layers.active.data
    v_u = np.zeros(n_verts, dtype=np.float32)
    v_v = np.zeros(n_verts, dtype=np.float32)
    v_seen = np.zeros(n_verts, dtype=bool)
    for loop in mesh.loops:
        vi = loop.vertex_index
        if not v_seen[vi]:
            uv = uv_layer[loop.index].uv
            v_u[vi] = uv[0] % 1.0
            v_v[vi] = uv[1] % 1.0
            v_seen[vi] = True

    ix = np.clip((v_u * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip((v_v * (h - 1)).astype(np.int32), 0, h - 1)
    out = px[iy, ix]
    return out


def ensure_outward_normals_against_body(obj: bpy.types.Object, ref_body_obj: bpy.types.Object) -> int:
    """Flip any individual face whose normal points inward toward ref_body_obj."""
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(ref_body_obj, deps)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    flipped_count = 0
    for f in bm.faces:
        fc = f.calc_center_median()
        hit_loc, hit_n, _, _ = bvh.find_nearest(fc)
        if hit_loc is not None:
            out_dir = fc - hit_loc
            ref_dir = out_dir.normalized() if out_dir.length > 1e-4 else hit_n
            if f.normal.dot(ref_dir) < 0.0:
                f.normal_flip()
                flipped_count += 1
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    print(f"[PREP_NORMALS] {obj.name}: flipped {flipped_count}/{len(obj.data.polygons)} inward faces")
    return flipped_count


def strip_mannequin_and_open_shell(
    obj: bpy.types.Object,
    lm_bones: dict,
    ankle_hem_z_m: float,
) -> dict:
    """Remove white/grey mannequin head/hands/feet/V-slit skin and solid bottom cap."""
    # Weld coincident glTF UV-seam vertices first (preserves loop UVs while making topology manifold)
    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts[:], dist=0.0002)
    bm_w.normal_update()
    bm_w.to_mesh(obj.data)
    bm_w.free()
    obj.data.update()

    img = find_base_color_image(obj)
    v_rgb = sample_vertex_colors_from_uv(obj, img)
    lum = 0.2126 * v_rgb[:, 0] + 0.7152 * v_rgb[:, 1] + 0.0722 * v_rgb[:, 2]
    cmax = v_rgb.max(axis=1)
    cmin = v_rgb.min(axis=1)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / cmax, 0.0)
    is_mannequin_white = (lum > 0.78) & (sat < 0.08)

    clav_z = lm_bones.get("clavicle_l", {}).get("z", 139.0) * 0.01
    pelvis_z = lm_bones.get("pelvis", {}).get("z", 95.0) * 0.01
    hand_l_v = Vector((
        lm_bones.get("hand_l", {}).get("x", 42.4) * 0.01,
        -lm_bones.get("hand_l", {}).get("y", 12.8) * 0.01,
        lm_bones.get("hand_l", {}).get("z", 102.4) * 0.01,
    ))
    lowerarm_l_v = Vector((
        lm_bones.get("lowerarm_l", {}).get("x", 29.6) * 0.01,
        -lm_bones.get("lowerarm_l", {}).get("y", -2.9) * 0.01,
        lm_bones.get("lowerarm_l", {}).get("z", 117.7) * 0.01,
    ))
    hand_r_v = Vector((
        lm_bones.get("hand_r", {}).get("x", -42.4) * 0.01,
        -lm_bones.get("hand_r", {}).get("y", 12.8) * 0.01,
        lm_bones.get("hand_r", {}).get("z", 102.4) * 0.01,
    ))
    lowerarm_r_v = Vector((
        lm_bones.get("lowerarm_r", {}).get("x", -29.6) * 0.01,
        -lm_bones.get("lowerarm_r", {}).get("y", -2.9) * 0.01,
        lm_bones.get("lowerarm_r", {}).get("z", 117.7) * 0.01,
    ))

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    del_verts = set()
    for v in bm.verts:
        co = v.co
        vi = v.index
        white = bool(is_mannequin_white[vi])

        # 1. Head & neck ONLY inside |x| < 0.068m (preserving full shoulder caps |x| >= 0.068m)
        if co.z > clav_z + 0.060:
            del_verts.add(v)
            continue
        if co.z > clav_z + 0.005 and abs(co.x) < 0.068:
            del_verts.add(v)
            continue

        # 2. V-slit / chest skin strictly inside front neckline opening
        if co.z > 1.24 and abs(co.x) < 0.055 and co.y < -0.04 and white:
            del_verts.add(v)
            continue

        # 3. Rough hand removal past wrist (followed by exact bisect_plane cuff cut)
        if abs(co.x) > abs(hand_l_v.x) - 0.010:
            del_verts.add(v)
            continue

    bmesh.ops.delete(bm, geom=list(del_verts), context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # 4. Remove solid bottom skirt cap before clean bisect_plane ankle cut
    cap_faces = []
    for f in bm.faces:
        fc = f.calc_center_median()
        fn = f.normal
        if fc.z < ankle_hem_z_m + 0.08 and abs(fn.z) > 0.72:
            cap_faces.append(f)
    if cap_faces:
        bmesh.ops.delete(bm, geom=cap_faces, context="FACES")

    # 5. Razor-clean bisect_plane cuts at ankle hem & L/R wrist cuffs
    geom_all = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        dist=1e-5,
        plane_co=Vector((0.0, 0.0, ankle_hem_z_m)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_inner=True,
        clear_outer=False,
    )

    for hand_v, low_v in ((hand_l_v, lowerarm_l_v), (hand_r_v, lowerarm_r_v)):
        arm_dir = (hand_v - low_v).normalized()
        cuff_co = hand_v - arm_dir * 0.035
        # Only bisect arm vertices near that side so we don't slice torso
        side_sign = 1.0 if hand_v.x > 0 else -1.0
        arm_geom = [
            f for f in bm.faces if f.calc_center_median().x * side_sign > 0.25 and f.calc_center_median().z > 0.90
        ]
        arm_verts = {v for f in arm_geom for v in f.verts}
        arm_edges = {e for f in arm_geom for e in f.edges}
        if arm_geom:
            bmesh.ops.bisect_plane(
                bm,
                geom=list(arm_verts) + list(arm_edges) + arm_geom,
                dist=1e-5,
                plane_co=cuff_co,
                plane_no=arm_dir,
                clear_inner=False,
                clear_outer=True,
            )

    # 6. Keep only largest connected island
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    visited = set()
    islands = []
    for v in bm.verts:
        if v in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if ov not in visited:
                    visited.add(ov)
                    stack.append(ov)
        islands.append(comp)

    islands.sort(key=len, reverse=True)
    if len(islands) > 1:
        trash_verts = [v for isl in islands[1:] for v in isl]
        bmesh.ops.delete(bm, geom=trash_verts, context="VERTS")

    # Fill ONLY tiny interior pinholes (<= 6 edges, away from ankle hem/cuffs/collar)
    bndry_interior = [
        e for e in bm.edges
        if e.is_boundary
        and (ankle_hem_z_m + 0.10 < e.verts[0].co.z < 1.25)
        and abs(e.verts[0].co.x) < 0.25
    ]
    if bndry_interior:
        bmesh.ops.holes_fill(bm, edges=bndry_interior, sides=6)

    # Smooth boundary loops gently
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bndry_verts = [v for v in bm.verts if v.is_boundary]
    for _ in range(3):
        updates = {}
        for v in bndry_verts:
            nbrs = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            if len(nbrs) >= 2:
                avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                updates[v] = v.co.lerp(avg, 0.45)
        for v, pos in updates.items():
            v.co = pos

    # Count open boundary loops
    bndry_edges = {e for e in bm.edges if e.is_boundary}
    loop_count = 0
    while bndry_edges:
        loop_count += 1
        seed_e = next(iter(bndry_edges))
        stack = [seed_e]
        bndry_edges.remove(seed_e)
        while stack:
            ce = stack.pop()
            for v in ce.verts:
                for le in v.link_edges:
                    if le in bndry_edges:
                        bndry_edges.remove(le)
                        stack.append(le)

    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return {
        "islands_removed": max(0, len(islands) - 1),
        "open_boundary_loops": loop_count,
        "shell_verts": len(obj.data.vertices),
        "shell_tris": len(obj.data.polygons),
    }


def align_sleeves_and_push_clearance(
    garment_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    lm_bones: dict,
    bodice_clearance_mm: float,
    sleeve_clearance_mm: float,
) -> dict:
    """Ensure sleeves follow exact MetaHuman arm axis and zero vertices penetrate body."""
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(ref_body_obj, deps)

    bodice_clear_m = bodice_clearance_mm * 0.001
    sleeve_clear_m = sleeve_clearance_mm * 0.001

    # Piecewise 5-slice arm-centerline alignment (|x| = 0.16..0.39m)
    mesh = garment_obj.data
    hand_l = lm_bones.get("hand_l", {})
    upperarm_l = lm_bones.get("upperarm_l", {})
    sh_x = abs(upperarm_l.get("x", 14.5) * 0.01) + 0.03
    wrist_x = abs(hand_l.get("x", 42.4) * 0.01)
    slices_x = [sh_x + i * (wrist_x - sh_x - 0.02) / 4.0 for i in range(5)]

    def build_arm_deltas(sign: float) -> list[tuple[float, float, float]]:
        table = []
        for sx in slices_x:
            lo, hi = sx - 0.035, sx + 0.035
            r_pts = [v.co for v in ref_body_obj.data.vertices if v.co.z > 0.90 and lo <= v.co.x * sign <= hi]
            g_pts = [v.co for v in mesh.vertices if v.co.z > 0.90 and lo <= v.co.x * sign <= hi]
            if r_pts and g_pts:
                ry = sum(p.y for p in r_pts) / len(r_pts)
                rz = sum(p.z for p in r_pts) / len(r_pts)
                gy = sum(p.y for p in g_pts) / len(g_pts)
                gz = sum(p.z for p in g_pts) / len(g_pts)
                table.append((sx, ry - gy, rz - gz))
            else:
                table.append((sx, 0.0, 0.0))
        return table

    left_tbl = build_arm_deltas(1.0)
    right_tbl = build_arm_deltas(-1.0)

    def interp_delta(tbl: list[tuple[float, float, float]], ax: float) -> tuple[float, float]:
        if ax <= sh_x:
            return 0.0, 0.0
        if ax <= tbl[0][0]:
            t = (ax - sh_x) / max(1e-4, tbl[0][0] - sh_x)
            return tbl[0][1] * t, tbl[0][2] * t
        for i in range(len(tbl) - 1):
            if ax <= tbl[i + 1][0]:
                t = (ax - tbl[i][0]) / max(1e-4, tbl[i + 1][0] - tbl[i][0])
                return tbl[i][1] * (1.0 - t) + tbl[i + 1][1] * t, tbl[i][2] * (1.0 - t) + tbl[i + 1][2] * t
        return tbl[-1][1], tbl[-1][2]

    for v in mesh.vertices:
        ax = abs(v.co.x)
        if ax > sh_x and v.co.z > 1.02:
            dy, dz = interp_delta(left_tbl if v.co.x > 0 else right_tbl, ax)
            # Ramp smoothly from shoulder & above hip/armpit so zero shelf forms at z=0.90
            t_arm = min(1.0, (ax - sh_x) / 0.08) * min(1.0, (v.co.z - 1.02) / 0.10)
            v.co.y += dy * t_arm
            v.co.z += dz * t_arm

    # Iterative signed-distance body clearance push-out + smooth neighborhood relaxation
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    pushed_count = 0
    for it in range(10):
        pass_pushes = []
        for v in bm.verts:
            hit_loc, hit_n, _, dist = bvh.find_nearest(v.co)
            if hit_loc is None:
                continue
            signed = (v.co - hit_loc).dot(hit_n)
            target = sleeve_clear_m if (abs(v.co.x) > sh_x + 0.02 and v.co.z > 0.90) else bodice_clear_m
            if signed < target:
                # Apply 65% per pass so relaxation blends smoothly into surrounding cloth
                delta = hit_n * ((target - signed) * 0.65)
                pass_pushes.append((v, delta))
                if it == 0:
                    pushed_count += 1
        for v, delta in pass_pushes:
            v.co += delta

        # Smooth pushed vertices + 2-ring neighbors to eliminate glute/hip ridges
        if pass_pushes:
            smooth_set = {v for v, _ in pass_pushes}
            for _ring in range(2):
                expand = set(smooth_set)
                for v in smooth_set:
                    for e in v.link_edges:
                        expand.add(e.other_vert(v))
                smooth_set = expand
            for _sm in range(2):
                updates = {}
                for v in smooth_set:
                    if v.is_boundary:
                        continue
                    nbrs = [e.other_vert(v).co for e in v.link_edges]
                    if nbrs:
                        avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                        updates[v] = v.co.lerp(avg, 0.35)
                for v, pos in updates.items():
                    v.co = pos

    # Final strict clearance clamp (no smoothing after final clamp)
    min_signed = 1e9
    for v in bm.verts:
        hit_loc, hit_n, _, _ = bvh.find_nearest(v.co)
        if hit_loc is not None:
            signed = (v.co - hit_loc).dot(hit_n)
            target = sleeve_clear_m if (abs(v.co.x) > sh_x + 0.02 and v.co.z > 0.90) else bodice_clear_m
            if signed < target:
                v.co += hit_n * (target - signed)
                signed = target
            if signed < min_signed:
                min_signed = signed

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return {
        "initial_penetrating_or_close_verts": pushed_count,
        "min_signed_body_clearance_mm": round(min_signed * 1000.0, 2),
    }


def decimate_and_project(
    source_obj: bpy.types.Object,
    name: str,
    target_tris: int,
    ref_body_obj: bpy.types.Object,
    bodice_clearance_mm: float,
    sleeve_clearance_mm: float,
    sh_x: float,
) -> bpy.types.Object:
    dup = source_obj.copy()
    dup.data = source_obj.data.copy()
    dup.name = name
    bpy.context.collection.objects.link(dup)

    cur_tris = len(dup.data.polygons)
    if cur_tris > target_tris:
        dec = dup.modifiers.new("Decimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.002, min(1.0, float(target_tris) / float(cur_tris)))
        dec.use_collapse_triangulate = True
        bpy.ops.object.select_all(action="DESELECT")
        dup.select_set(True)
        bpy.context.view_layer.objects.active = dup
        bpy.ops.object.modifier_apply(modifier="Decimate")

    # Shrinkwrap back onto high-poly fitted shell for crisp silhouette
    sw = dup.modifiers.new("Shrinkwrap", "SHRINKWRAP")
    sw.target = source_obj
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    bpy.ops.object.select_all(action="DESELECT")
    dup.select_set(True)
    bpy.context.view_layer.objects.active = dup
    bpy.ops.object.modifier_apply(modifier="Shrinkwrap")

    # Re-enforce non-penetration clearance on decimated vertices
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(ref_body_obj, deps)
    bodice_clear_m = bodice_clearance_mm * 0.001
    sleeve_clear_m = sleeve_clearance_mm * 0.001
    for v in dup.data.vertices:
        hit_loc, hit_n, _, _ = bvh.find_nearest(v.co)
        if hit_loc is not None:
            signed = (v.co - hit_loc).dot(hit_n)
            target = sleeve_clear_m if (abs(v.co.x) > sh_x + 0.02 and v.co.z > 0.90) else bodice_clear_m
            if signed < target:
                v.co += hit_n * (target - signed)
    dup.data.update()
    return dup


def unwrap_clean_uv0(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    while len(obj.data.uv_layers) > 0:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.015, area_weight=0.25)
    bpy.ops.object.mode_set(mode="OBJECT")


def bake_pbr_from_highpoly(
    hp_obj: bpy.types.Object,
    lp_obj: bpy.types.Object,
    out_dir: Path,
    slug: str,
    tex_size: int,
) -> dict[str, str]:
    """Cycles Selected-to-Active bake of BaseColor, Normal, Roughness, Metallic, AO -> ORM."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    # Prepare clean target material on lp_obj
    bake_mat = bpy.data.materials.new(f"M_{slug}_Bake")
    bake_mat.use_nodes = True
    lp_obj.data.materials.clear()
    lp_obj.data.materials.append(bake_mat)
    nodes = bake_mat.node_tree.nodes
    tex_node = nodes.new("ShaderNodeTexImage")
    nodes.active = tex_node

    def run_bake(bake_type: str, colorspace: str, out_path: Path, selected_to_active: bool = True) -> bpy.types.Image:
        img = bpy.data.images.new(f"{slug}_{bake_type}", width=tex_size, height=tex_size, alpha=False)
        img.colorspace_settings.name = colorspace
        tex_node.image = img
        bpy.ops.object.select_all(action="DESELECT")
        if selected_to_active:
            hp_obj.select_set(True)
        lp_obj.select_set(True)
        bpy.context.view_layer.objects.active = lp_obj
        scene.render.bake.use_selected_to_active = selected_to_active
        scene.render.bake.cage_extrusion = 0.08
        scene.render.bake.max_ray_distance = 0.16
        scene.render.bake.margin = 32
        scene.render.bake.use_clear = True
        if bake_type == "DIFFUSE":
            scene.render.bake.use_pass_direct = False
            scene.render.bake.use_pass_indirect = False
            scene.render.bake.use_pass_color = True
        bpy.ops.object.bake(type=bake_type)
        # Replace pure-black unmapped UV gutter in DIFFUSE with median fabric color so mipmaps & QA stay clean
        if bake_type == "DIFFUSE":
            arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((tex_size, tex_size, 4))
            fg = arr[:, :, :3].sum(axis=2) > 0.01
            if fg.any():
                med = np.median(arr[fg][:, :3], axis=0)
                arr[~fg, :3] = med
                img.pixels.foreach_set(arr.ravel())
        if bake_type == "NORMAL":
            narr = np.asarray(img.pixels[:], dtype=np.float32).reshape((tex_size, tex_size, 4))
            bad = (narr[:, :, 2] < 0.51) | (narr[:, :, :3].sum(axis=2) < 0.1)
            if bad.any():
                narr[bad, 0] = 0.5
                narr[bad, 1] = 0.5
                narr[bad, 2] = 1.0
                img.pixels.foreach_set(narr.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
        return img

    bc_path = out_dir / f"T_{slug}_BC.png"
    n_path = out_dir / f"T_{slug}_N.png"
    rough_tmp = out_dir / f"_tmp_{slug}_R.png"
    ao_tmp = out_dir / f"_tmp_{slug}_AO.png"
    orm_path = out_dir / f"T_{slug}_ORM.png"

    run_bake("DIFFUSE", "sRGB", bc_path, selected_to_active=True)
    run_bake("NORMAL", "Non-Color", n_path, selected_to_active=True)
    r_img = run_bake("ROUGHNESS", "Non-Color", rough_tmp, selected_to_active=True)
    ao_img = run_bake("AO", "Non-Color", ao_tmp, selected_to_active=False)

    # Pack ORM: R=AO, G=Roughness, B=Metallic (0.0 for wool/linen/trim)
    r_arr = np.asarray(r_img.pixels[:], dtype=np.float32).reshape((tex_size, tex_size, 4))[:, :, 0]
    ao_arr = np.asarray(ao_img.pixels[:], dtype=np.float32).reshape((tex_size, tex_size, 4))[:, :, 0]
    orm = np.zeros((tex_size, tex_size, 4), dtype=np.float32)
    orm[:, :, 0] = ao_arr
    orm[:, :, 1] = np.clip(r_arr, 0.25, 0.96)
    orm[:, :, 2] = 0.0
    orm[:, :, 3] = 1.0

    orm_img = bpy.data.images.new(f"{slug}_ORM", width=tex_size, height=tex_size, alpha=False)
    orm_img.colorspace_settings.name = "Non-Color"
    orm_img.pixels.foreach_set(orm.ravel())
    orm_img.filepath_raw = str(orm_path)
    orm_img.file_format = "PNG"
    orm_img.save()

    rough_tmp.unlink(missing_ok=True)
    ao_tmp.unlink(missing_ok=True)

    # Wire final PBR material onto lp_obj
    final_mat = bpy.data.materials.new(f"M_{slug}")
    final_mat.use_nodes = True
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
        "roughness_mean": round(float(r_arr.mean()), 4),
        "roughness_std": round(float(r_arr.std()), 4),
    }


def transfer_metahuman_weights(
    target_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    pelvis_z_m: float,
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

    # Strip MetaHuman RBF/corrective helper bone groups
    removed_helpers = 0
    for vg in list(target_obj.vertex_groups):
        if HELPER_BONE_PATTERN.search(vg.name):
            target_obj.vertex_groups.remove(vg)
            removed_helpers += 1

    # Smooth skirt weights below waist for clean bilateral leg blending
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.35, repeat=3)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=8)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Check unweighted vertices and assign fallback to pelvis if any
    pelvis_vg = target_obj.vertex_groups.get("pelvis") or target_obj.vertex_groups.new(name="pelvis")
    fallback_count = 0
    for v in target_obj.data.vertices:
        wsum = sum(g.weight for g in v.groups)
        if wsum < 1e-4:
            pelvis_vg.add([v.index], 1.0, "REPLACE")
            fallback_count += 1

    arm_mod = target_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = armature_obj
    # Match armature_obj's FBX scale (typically 0.01) so world-space size stays 1.688 m
    # and UE 5.9 imports at exact 168.8 cm MetaHuman scale.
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


def render_4angle_body_fit_strip(
    garment_obj: bpy.types.Object,
    ref_body_obj: bpy.types.Object,
    out_png: Path,
) -> None:
    """Render Front, Oblique, Overhead, and Bottom-up Under-Hem body-fit strip using Blender + numpy."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    tile_w, tile_h = 512, 640
    scene.render.resolution_x = tile_w
    scene.render.resolution_y = tile_h
    scene.view_settings.view_transform = "Standard"

    if not scene.world:
        scene.world = bpy.data.worlds.new("FitWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.16, 0.16, 0.18, 1.0)
    bg.inputs["Strength"].default_value = 0.9

    for name, loc, energy in [
        ("FitKey", (1.2, -2.5, 2.2), 200.0),
        ("FitFill", (-1.5, -1.8, 1.4), 100.0),
        ("FitUnder", (0.0, -1.2, -0.8), 110.0),
    ]:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = 2.0
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = (Vector((0, 0, 0.85)) - Vector(loc)).normalized()
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    cam_data = bpy.data.cameras.new("FitCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("FitCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    ref_body_obj.hide_render = False
    garment_obj.hide_render = False

    center = Vector((0.0, 0.0, 0.86))
    angles = [
        Vector((0.0, -2.55, 0.90)),
        Vector((1.65, -1.95, 0.98)),
        Vector((0.0, -0.35, 2.75)),
        Vector((0.55, -1.45, -0.25)),
    ]
    targets = [
        center,
        center,
        Vector((0.0, 0.0, 1.05)),
        Vector((0.0, 0.0, 0.55)),
    ]

    tmp_dir = out_png.parent / "_fit_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    strip_arr = np.zeros((tile_h, tile_w * len(angles), 4), dtype=np.float32)
    for idx, (loc, tgt) in enumerate(zip(angles, targets)):
        cam_obj.location = loc
        direction = (tgt - loc).normalized()
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        tp = tmp_dir / f"fit_{idx}.png"
        scene.render.filepath = str(tp)
        bpy.ops.render.render(write_still=True)
        bimg = bpy.data.images.load(str(tp))
        arr = np.asarray(bimg.pixels[:], dtype=np.float32).reshape((tile_h, tile_w, 4))
        strip_arr[:, idx * tile_w : (idx + 1) * tile_w, :] = arr
        bpy.data.images.remove(bimg)

    out_img = bpy.data.images.new("BodyFitStrip", width=tile_w * len(angles), height=tile_h, alpha=True)
    out_img.pixels.foreach_set(strip_arr.ravel())
    out_img.filepath_raw = str(out_png)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def export_fbx_clean(armature_obj: bpy.types.Object, mesh_obj: bpy.types.Object, out_fbx: Path) -> None:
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
        use_armature_deform_only=True,
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lm_data = json.loads(Path(args.landmarks_json).read_text(encoding="utf-8"))
    lm_bones = lm_data.get("bones_cm", {})

    clear_scene()

    # 1. Import MetaHuman Reference Body + Armature
    bpy.ops.import_scene.fbx(filepath=args.ref_fbx)
    armature_obj = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    ref_body_orig = next((o for o in bpy.context.scene.objects if o.type == "MESH"), None)
    if not armature_obj or not ref_body_orig:
        raise RuntimeError(f"Expected Armature + Mesh in {args.ref_fbx}")

    # Create a world-space meter-baked copy of ref_body for BVHTree & DATA_TRANSFER
    # (UE FBX imports with Armature scale=0.01 and raw vertex coords in cm)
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

    # Assign neutral clay to ref_body for fit check renders
    skin_mat = bpy.data.materials.new("RefSkin")
    skin_mat.use_nodes = True
    skin_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.72, 0.58, 0.52, 1.0)
    skin_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.55
    ref_body_obj.data.materials.clear()
    ref_body_obj.data.materials.append(skin_mat)

    ref_min, ref_max = get_world_bbox(ref_body_obj)
    ref_height = ref_max.z - ref_min.z

    # 2. Import raw Tripo GLB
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
    hp_obj.name = f"{args.slug}_HP"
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
        if g_size.y > g_size.x * 1.35:
            hp_obj.rotation_euler.z = math.radians(-90.0)
            apply_all_transforms(hp_obj)
        # Verify front faces -Y: on human/A-pose figures, feet/toes + bust protrude further in -Y than +Y
        g_min2, g_max2 = get_world_bbox(hp_obj)
        g_mid_y = 0.5 * (g_min2.y + g_max2.y)
        foot_pts = [v.co.y - g_mid_y for v in hp_obj.data.vertices if v.co.z < g_min2.z + 0.12 * (g_max2.z - g_min2.z)]
        if foot_pts:
            # Toes extend further toward front than heels; if max(+y) > abs(min(-y)), flip 180°
            if abs(max(foot_pts)) > abs(min(foot_pts)) + 0.01:
                hp_obj.rotation_euler.z = math.radians(180.0)
                apply_all_transforms(hp_obj)
                print("[PREP_ORIENT] Flipped 180° Z so front faces -Y")

    # Scale uniformly & align to ref_body_obj
    g_min, g_max = get_world_bbox(hp_obj)
    g_height = max(0.1, g_max.z - g_min.z)
    scale_factor = ref_height / g_height
    hp_obj.scale = (scale_factor, scale_factor, scale_factor)
    apply_all_transforms(hp_obj)

    # Refresh bbox AFTER scaling!
    g_min, g_max = get_world_bbox(hp_obj)
    g_height = max(0.1, g_max.z - g_min.z)

    # Align XY using torso/shoulder centroid (z in 60%..82% height) so flared skirt/toes don't skew Y
    ref_torso_pts = [v.co for v in ref_body_obj.data.vertices if 0.95 <= v.co.z <= 1.38]
    g_torso_pts = [v.co for v in hp_obj.data.vertices if (g_min.z + 0.56 * g_height) <= v.co.z <= (g_min.z + 0.82 * g_height)]
    ref_tx = sum(p.x for p in ref_torso_pts) / len(ref_torso_pts)
    ref_ty = sum(p.y for p in ref_torso_pts) / len(ref_torso_pts)
    g_tx = sum(p.x for p in g_torso_pts) / len(g_torso_pts)
    g_ty = sum(p.y for p in g_torso_pts) / len(g_torso_pts)
    hp_obj.location += Vector((ref_tx - g_tx, ref_ty - g_ty, ref_min.z - g_min.z))
    apply_all_transforms(hp_obj)

    # Duplicate into working open-shell object
    shell_obj = hp_obj.copy()
    shell_obj.data = hp_obj.data.copy()
    shell_obj.name = f"{args.slug}_ShellHP"
    bpy.context.collection.objects.link(shell_obj)

    shell_stats = strip_mannequin_and_open_shell(
        shell_obj, lm_bones=lm_bones, ankle_hem_z_m=args.ankle_hem_z_cm * 0.01
    )
    ensure_outward_normals_against_body(shell_obj, ref_body_obj)
    print(f"[PREP_SHELL] {shell_stats}")

    fit_stats = align_sleeves_and_push_clearance(
        shell_obj,
        ref_body_obj,
        lm_bones=lm_bones,
        bodice_clearance_mm=args.bodice_clearance_mm,
        sleeve_clearance_mm=args.sleeve_clearance_mm,
    )
    print(f"[PREP_FIT] {fit_stats}")

    sh_x = abs(lm_bones.get("upperarm_l", {}).get("x", 14.5) * 0.01)
    pelvis_z_m = lm_bones.get("pelvis", {}).get("z", 95.0) * 0.01

    # 3. Decimate Render + Sim meshes
    render_obj = decimate_and_project(
        shell_obj,
        f"SKM_{args.slug}",
        args.target_render_tris,
        ref_body_obj,
        args.bodice_clearance_mm,
        args.sleeve_clearance_mm,
        sh_x,
    )
    sim_obj = decimate_and_project(
        shell_obj,
        f"SKM_{args.slug}_Sim",
        args.target_sim_tris,
        ref_body_obj,
        args.bodice_clearance_mm,
        args.sleeve_clearance_mm,
        sh_x,
    )
    ensure_outward_normals_against_body(render_obj, ref_body_obj)
    ensure_outward_normals_against_body(sim_obj, ref_body_obj)

    # 4. Unwrap UV0 & Re-Bake PBR from fitted shell_obj (which retains original Tripo UVs & material)
    unwrap_clean_uv0(render_obj)
    pbr_stats = bake_pbr_from_highpoly(shell_obj, render_obj, out_dir, args.slug, args.tex_size)
    print(f"[PREP_PBR] {pbr_stats}")

    # Assign same baked material to Sim mesh
    sim_obj.data.materials.clear()
    sim_obj.data.materials.append(render_obj.data.materials[0])

    # Export Gate 1 Preview GLB in meter space before armature cm-transform
    bpy.ops.object.select_all(action="DESELECT")
    render_obj.select_set(True)
    bpy.context.view_layer.objects.active = render_obj
    preview_glb = out_dir / f"{args.slug}_preview.glb"
    bpy.ops.export_scene.gltf(filepath=str(preview_glb), use_selection=True, export_format="GLB")

    # 5. Transfer MetaHuman skeleton weights
    w_render = transfer_metahuman_weights(render_obj, ref_body_obj, armature_obj, pelvis_z_m)
    w_sim = transfer_metahuman_weights(sim_obj, ref_body_obj, armature_obj, pelvis_z_m)
    print(f"[PREP_WEIGHTS] render={w_render} sim={w_sim}")

    # 6. Export FBX
    render_fbx = out_dir / f"SKM_{args.slug}.fbx"
    sim_fbx = out_dir / f"SKM_{args.slug}_Sim.fbx"
    export_fbx_clean(armature_obj, render_obj, render_fbx)
    export_fbx_clean(armature_obj, sim_obj, sim_fbx)

    # 7. Render 4-angle body-fit strip (hide HP & Sim)
    hp_obj.hide_render = True
    shell_obj.hide_render = True
    sim_obj.hide_render = True
    fit_strip = out_dir / "qa_body_fit_strip.png"
    render_4angle_body_fit_strip(render_obj, ref_body_obj, fit_strip)

    report = {
        "slug": args.slug,
        "render_fbx": str(render_fbx),
        "sim_fbx": str(sim_fbx),
        "preview_glb": str(preview_glb),
        "body_fit_strip": str(fit_strip),
        "render_tris": len(render_obj.data.polygons),
        "sim_tris": len(sim_obj.data.polygons),
        "shell_stats": shell_stats,
        "fit_stats": fit_stats,
        "pbr_stats": pbr_stats,
        "weights_render": w_render,
        "weights_sim": w_sim,
    }
    report_path = out_dir / "garment_prep_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PREP_DONE] {report_path}")


if __name__ == "__main__":
    main()
