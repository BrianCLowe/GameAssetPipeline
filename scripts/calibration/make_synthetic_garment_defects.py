"""
Calibration corpus helper — deterministic SYNTHETIC garment controls for Data Optics calibration.

Runs INSIDE Blender 5.3:
  blender --background --factory-startup --python scripts/calibration/make_synthetic_garment_defects.py -- \
      --garment <good_garment.glb> --ref-body <body.fbx> --out-dir <dir> [--variants all]

Every variant's label is known BY CONSTRUCTION (no human judgement needed), which makes them ideal
controls next to the real (human-labelled) builds:

  float_support_20mm   support zones (collar/shoulders/upper chest/back) pushed +20 mm off the body
                       with a smooth falloff  -> expected FAIL (GARMENT_*_FLOATING_GAP)
  lift_z_25mm          whole garment lifted 25 mm (hovering on the shoulders)  -> expected FAIL
  shrink_12mm          whole garment pulled 12 mm into the body               -> expected FAIL (poke)
  oversize_xy_108      torso/sleeves scaled 108 % in X/Y about the body axis  -> expected FAIL (hover)
  bodysuit_offset_5mm  body surface offset +5 mm (knee..neck, long sleeves), a
                       perfectly snug fitted shell                             -> expected PASS (fitted)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import garment_fit_optics as gfo  # noqa: E402

ALL_VARIANTS = ("float_support_20mm", "lift_z_25mm", "shrink_12mm", "oversize_xy_108", "bodysuit_offset_5mm")


def _args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    ap.add_argument("--ref-body", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--variants", default="all")
    return ap.parse_args(argv)


def _import(path: str) -> list[bpy.types.Object]:
    before = set(bpy.context.scene.objects)
    if path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.context.scene.objects if o not in before]


def _visible_non_boneshape_meshes(objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    arms = [o for o in objs if o.type == "ARMATURE"]
    bone_shapes = {
        pb.custom_shape
        for a in arms
        if a.pose is not None
        for pb in a.pose.bones
        if pb.custom_shape is not None
    }
    return [
        o
        for o in objs
        if o.type == "MESH"
        and not o.hide_get()
        and o.visible_get()
        and o not in bone_shapes
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
    ]


def _adjacency_blur(weights: np.ndarray, tris: np.ndarray, iters: int) -> np.ndarray:
    n = len(weights)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    w = weights.astype(np.float64).copy()
    for _ in range(iters):
        acc = np.bincount(e[:, 0], weights=w[e[:, 1]], minlength=n)
        w = 0.5 * w + 0.5 * acc / np.maximum(deg, 1.0)
    return w


def _export_obj(obj: bpy.types.Object, path: Path) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_format="GLB")


def main() -> None:
    args = _args()
    if args.variants.strip().lower() == "all":
        variants = ALL_VARIANTS
    else:
        variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
        unknown = [v for v in variants if v not in ALL_VARIANTS]
        if not variants or unknown:
            print(
                f"ERROR: Unknown --variants {unknown or ['<empty>']}. Valid: {', '.join(ALL_VARIANTS)} (or 'all')",
                file=sys.stderr,
            )
            raise SystemExit(2)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    body_new = _import(args.ref_body)
    body_visible = _visible_non_boneshape_meshes(body_new)
    if not body_visible:
        raise RuntimeError(f"--ref-body imported 0 visible non-boneshape mesh objects: {args.ref_body}")
    body_meshes = gfo.collect_body_meshes(body_visible)
    if not body_meshes:
        raise RuntimeError(f"--ref-body yielded 0 body skin meshes after filtering: {args.ref_body}")
    body_arm = next((o for o in body_new if o.type == "ARMATURE"), None)
    bv0, bt0 = gfo.world_mesh_arrays(body_meshes)
    body = gfo.BodyField(bv0, bt0)
    lm = gfo.compute_landmarks(body.v, body_arm, None)

    g_new = _import(args.garment)
    g_meshes = _visible_non_boneshape_meshes(g_new)
    if not g_meshes:
        raise RuntimeError(f"--garment imported 0 visible non-boneshape mesh objects: {args.garment}")
    bpy.ops.object.select_all(action="DESELECT")
    for o in g_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = g_meshes[0]
    if len(g_meshes) > 1:
        bpy.ops.object.join()
    gobj = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    nv = len(gobj.data.vertices)
    co0 = np.empty(nv * 3)
    gobj.data.vertices.foreach_get("co", co0)
    co0 = co0.reshape(nv, 3)
    tri0 = np.array([lt.vertices[:] for lt in (gobj.data.calc_loop_triangles() or gobj.data.loop_triangles)], dtype=np.int64)
    gv, gt, inv = gfo.weld(co0, tri0)
    clear_w, near_w, bn_w = body.query(gv)
    rims = gfo.classify_rims(gv, gfo.boundary_loops(gt, len(gv)), lm)
    zones_w = gfo.classify_zones(gv, bn_w, lm, rims)
    support_w = np.isin(zones_w, gfo.SUPPORT_ZONES).astype(np.float64)
    labels: dict[str, dict] = {}

    def write_variant(name: str, new_co: np.ndarray, expected: str, defects: list[str]) -> None:
        gobj.data.vertices.foreach_set("co", new_co.ravel())
        gobj.data.update()
        p = out_dir / f"synthetic_{name}.glb"
        _export_obj(gobj, p)
        labels[name] = {"path": str(p), "expected_verdict": expected, "known_defects": defects}
        gobj.data.vertices.foreach_set("co", co0.ravel())
        gobj.data.update()

    if "float_support_20mm" in variants:
        w = _adjacency_blur(support_w, gt, 8)
        w = np.clip(w / max(w.max(), 1e-6) * 1.15, 0.0, 1.0)
        disp_w = bn_w * (0.020 * w)[:, None]
        write_variant("float_support_20mm", co0 + disp_w[inv], "FAIL", ["GARMENT_COLLAR_FLOATING_GAP", "GARMENT_SHOULDER_FLOATING_GAP"])
    if "lift_z_25mm" in variants:
        write_variant("lift_z_25mm", co0 + np.array([0.0, 0.0, 0.025]), "FAIL", ["GARMENT_SHOULDER_FLOATING_GAP"])
    if "shrink_12mm" in variants:
        disp_w = -bn_w * 0.012
        write_variant("shrink_12mm", co0 + disp_w[inv], "FAIL", ["GARMENT_BODY_POKE_THROUGH"])
    if "oversize_xy_108" in variants:
        axis = np.array([lm["center_x"], float(np.median(body.v[:, 1])), 0.0])
        sc = np.array([1.08, 1.08, 1.0])
        write_variant("oversize_xy_108", (co0 - axis) * sc + axis, "FAIL", ["GARMENT_SHOULDER_FLOATING_GAP", "GARMENT_COLLAR_FLOATING_GAP"])

    if "bodysuit_offset_5mm" in variants:
        bvn = body.vn
        vz = body.v[:, 2]
        d_hand = np.minimum(
            np.linalg.norm(body.v - np.asarray(lm["arm_l"][2]), axis=1),
            np.linalg.norm(body.v - np.asarray(lm["arm_r"][2]), axis=1),
        )
        keep_v = (vz >= lm["knee_z"]) & (vz <= lm["neck_z"] - 0.025) & (d_hand > 0.075)
        keep_t = keep_v[body.t].all(axis=1)
        t_keep = body.t[keep_t]
        used = np.unique(t_keep)
        remap = -np.ones(len(body.v), dtype=np.int64)
        remap[used] = np.arange(len(used))
        v_new = body.v[used] + bvn[used] * 0.005
        # Bridge concave creases (glute cleft, armpit folds) like real fabric: a raw normal offset
        # self-intersects wherever crease radius < 5 mm, so project any vertex still closer than
        # 5 mm back out to exactly 5 mm.
        for _ in range(4):
            c_mm, loc, nrm = body.query(v_new)
            close = c_mm < 4.9
            if not close.any():
                break
            v_new[close] = loc[close] + nrm[close] * 0.005
        me = bpy.data.meshes.new("Synthetic_Bodysuit")
        me.from_pydata(v_new.tolist(), [], remap[t_keep].tolist())
        me.update()
        for poly in me.polygons:
            poly.use_smooth = True
        ob = bpy.data.objects.new("Synthetic_Bodysuit", me)
        bpy.context.scene.collection.objects.link(ob)
        p = out_dir / "synthetic_bodysuit_offset_5mm.glb"
        _export_obj(ob, p)
        labels["bodysuit_offset_5mm"] = {"path": str(p), "expected_verdict": "PASS", "known_defects": [], "garment_style": "fitted"}

    (out_dir / "synthetic_labels.json").write_text(json.dumps(labels, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[SYNTH_DONE] {json.dumps(labels)}")


if __name__ == "__main__":
    main()
