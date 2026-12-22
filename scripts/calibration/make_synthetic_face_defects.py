"""
Calibration corpus helper — deterministic SYNTHETIC face defects for Tier-1/Tier-2 face optics calibration.

Runs INSIDE Blender 5.3:
  blender --background --factory-startup --python scripts/calibration/make_synthetic_face_defects.py -- \
      --body <clean character .fbx/.glb with head> --out-dir <dir> [--variants all]

Writes GLBs (mesh + armature, so the head bone survives) for:
  face_clean_roundtrip      unmodified control (same export path)                 -> expected PASS
  face_melt_sag_left        left cheek/eye/mouth corner sag up to 15 mm (wax melt) -> expected FAIL
  face_lumpy_noise_3mm      2.8 mm / 8 mm-wavelength surface bumps (lumpy AI clay) -> expected FAIL
  face_blob_lowfreq_8mm     10 mm / 30 mm-wavelength blobby deformation (gargoyle) -> expected FAIL
  face_collapsed_features   nose pushed 16 mm inward + eyes/mouth flattened (wax)  -> expected FAIL
  face_flat_camouflage      front face projected onto shallow flat oval (PBR kept) -> expected FAIL
  face_jaw_shift_asym       lower face shifted 12 mm sideways (crooked jaw)        -> expected FAIL
Labels are known by construction (synthetic_face_labels.json).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import garment_fit_optics as gfo  # noqa: E402

ALL = (
    "face_clean_roundtrip",
    "face_melt_sag_left",
    "face_lumpy_noise_3mm",
    "face_blob_lowfreq_8mm",
    "face_collapsed_features",
    "face_flat_camouflage",
    "face_jaw_shift_asym",
)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="", help="Optional filename prefix (e.g. 'lyra_')")
    ap.add_argument("--variants", default="all")
    return ap.parse_args(argv)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sin_noise(p: np.ndarray, wavelength: float, n_waves: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_waves, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    k = 2.0 * math.pi / wavelength
    ph = rng.uniform(0, 2 * math.pi, n_waves)
    amp = rng.uniform(0.6, 1.0, n_waves)
    val = np.zeros(len(p))
    for d, a, f in zip(dirs, amp, ph):
        val += a * np.sin(k * (p @ d) + f)
    return val / max(np.abs(val).max(), 1e-9)


def main():
    a = _args()
    if a.variants.strip().lower() == "all":
        variants = ALL
    else:
        variants = tuple(v.strip() for v in a.variants.split(",") if v.strip())
        unknown = [v for v in variants if v not in ALL]
        if not variants or unknown:
            print(
                f"ERROR: Unknown --variants {unknown or ['<empty>']}. Valid: {', '.join(ALL)} (or 'all')",
                file=sys.stderr,
            )
            raise SystemExit(2)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if a.body.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=a.body)
    else:
        bpy.ops.import_scene.gltf(filepath=a.body)
    arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    mw = np.array(body.matrix_world)
    nv = len(body.data.vertices)
    co_local = np.empty(nv * 3)
    body.data.vertices.foreach_get("co", co_local)
    co_local = co_local.reshape(nv, 3)
    co = co_local @ mw[:3, :3].T + mw[:3, 3]
    body.data.calc_loop_triangles()
    tri = np.empty(len(body.data.loop_triangles) * 3, dtype=np.int64)
    body.data.loop_triangles.foreach_get("vertices", tri)
    vw, tw, inv = gfo.weld(co, tri.reshape(-1, 3), tol=0.0001)
    vn_w = gfo.vertex_normals(vw, tw)
    vn = vn_w[inv]

    lm = gfo.compute_landmarks(vw, arm, None)
    head_z = lm["head_z"] if lm["source"] == "armature" else lm["neck_z"] + 0.09
    cx = lm["center_x"]
    head_sel = (co[:, 2] > lm["neck_z"]) & (np.abs(co[:, 0] - cx) < 0.12)
    hy_mid = 0.5 * (co[head_sel, 1].min() + co[head_sel, 1].max())
    face_front_y = co[head_sel, 1].min()
    fc = np.array([cx, face_front_y + 0.03, head_z + 0.045])
    rad = np.array([0.075, 0.085, 0.105])
    r = np.linalg.norm((co - fc) / rad, axis=1)
    w_face = (1.0 - _smoothstep(0.75, 1.0, r)) * (co[:, 1] < hy_mid + 0.01)
    nose_tip = co[head_sel][np.argmin(co[head_sel, 1])]
    labels = {}
    minv = np.linalg.inv(mw[:3, :3])

    def export(name, new_world, expected, defects):
        fname = f"{a.prefix}{name}"
        new_local = (new_world - mw[:3, 3]) @ minv.T
        body.data.vertices.foreach_set("co", new_local.ravel())
        body.data.update()
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        if arm:
            arm.select_set(True)
        bpy.context.view_layer.objects.active = body
        p = out / f"{fname}.glb"
        bpy.ops.export_scene.gltf(filepath=str(p), use_selection=True, export_format="GLB")
        body.data.vertices.foreach_set("co", co_local.ravel())
        body.data.update()
        labels[fname] = {"path": str(p), "expected_verdict": expected, "known_defects": defects}

    if "face_clean_roundtrip" in variants:
        export("face_clean_roundtrip", co, "PASS", [])
    if "face_melt_sag_left" in variants:
        side = _smoothstep(cx - 0.005, cx + 0.03, co[:, 0])
        low = 1.0 - _smoothstep(nose_tip[2] + 0.035, nose_tip[2] + 0.085, co[:, 2])
        d = np.zeros_like(co)
        d[:, 2] = -0.015 * w_face * side * low
        d[:, 1] = 0.006 * w_face * side * low
        export("face_melt_sag_left", co + d, "FAIL", ["FACE_3D_MIRROR_ASYMMETRY", "FACE_IDENTITY_DRIFT", "FACE_LANDMARK_ASYMMETRY"])
    if "face_lumpy_noise_3mm" in variants:
        n = _sin_noise(co, 0.008, 48, seed=3)
        export("face_lumpy_noise_3mm", co + vn * (0.0028 * n * w_face)[:, None], "FAIL", ["FACE_SKIN_LUMPINESS", "FACE_NORMAL_RELIEF_CAMOUFLAGE"])
    if "face_blob_lowfreq_8mm" in variants:
        n = _sin_noise(co, 0.030, 24, seed=5)
        export("face_blob_lowfreq_8mm", co + vn * (0.010 * n * w_face)[:, None], "FAIL", ["FACE_3D_MIRROR_ASYMMETRY", "FACE_IDENTITY_DRIFT", "FACE_DINO_STRUCTURE_MISMATCH", "FACE_SKIN_LUMPINESS"])
    if "face_collapsed_features" in variants:
        # Locate nose/eyes/mouth relative to the measured nose tip (works for MetaHuman, Lyra, and unrigged meshes)
        eye_z = nose_tip[2] + 0.022
        mouth_z = nose_tip[2] - 0.032
        rn = np.linalg.norm((co - nose_tip) / np.array([0.025, 0.04, 0.035]), axis=1)
        w_nose = 1.0 - _smoothstep(0.35, 1.0, rn)
        d = np.zeros_like(co)
        # Collapse nose bridge/tip inward (+Y) and squish nostrils flat
        d[:, 1] += 0.016 * w_nose
        # Fill/flatten both eye sockets outward into smooth wax ovals + smear brow ridge
        for sx in (-1.0, 1.0):
            ec = np.array([cx + sx * 0.031, nose_tip[1] + 0.022, eye_z])
            re = np.linalg.norm((co - ec) / np.array([0.024, 0.030, 0.020]), axis=1)
            w_e = (1.0 - _smoothstep(0.35, 1.0, re)) * w_face
            # Flatten toward a smooth front plane Y = nose_tip[1] + 0.018
            target_y = nose_tip[1] + 0.018
            d[:, 1] += (target_y - co[:, 1]) * 0.85 * w_e
        # Flatten mouth/lips inward toward the jaw plane
        mc = np.array([cx, nose_tip[1] + 0.014, mouth_z])
        rm = np.linalg.norm((co - mc) / np.array([0.035, 0.030, 0.022]), axis=1)
        w_m = (1.0 - _smoothstep(0.35, 1.0, rm)) * w_face
        d[:, 1] += ((nose_tip[1] + 0.025) - co[:, 1]) * 0.80 * w_m
        export("face_collapsed_features", co + d, "FAIL", ["FACE_DETECTION_COLLAPSE", "FACE_IDENTITY_DRIFT", "FACE_NORMAL_RELIEF_CAMOUFLAGE"])
    if "face_flat_camouflage" in variants:
        # Project front-face vertices onto a nearly flat shallow ellipsoid while preserving 100% of UVs/PBR albedo!
        # Classic "projected 2D portrait texture hiding flat/collapsed 3D facial geometry" failure.
        flat_y = nose_tip[1] + 0.022 + 0.14 * ((co[:, 0] - cx) ** 2 + 0.6 * (co[:, 2] - (nose_tip[2] + 0.01)) ** 2)
        d = np.zeros_like(co)
        d[:, 1] = (flat_y - co[:, 1]) * 0.88 * w_face
        export("face_flat_camouflage", co + d, "FAIL", ["FACE_NORMAL_RELIEF_CAMOUFLAGE", "FACE_IDENTITY_DRIFT"])
    if "face_jaw_shift_asym" in variants:
        low = 1.0 - _smoothstep(nose_tip[2] - 0.01, nose_tip[2] + 0.025, co[:, 2])
        d = np.zeros_like(co)
        d[:, 0] = 0.012 * w_face * low
        export("face_jaw_shift_asym", co + d, "FAIL", ["FACE_3D_MIRROR_ASYMMETRY", "FACE_LANDMARK_ASYMMETRY"])
    (out / "synthetic_face_labels.json").write_text(json.dumps(labels, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[SYNTH_FACE_DONE] {list(labels)} head_z={head_z:.3f} face_front_y={face_front_y:.3f}")


if __name__ == "__main__":
    main()
