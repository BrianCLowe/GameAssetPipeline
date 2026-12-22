"""
Calibration helper — generate stylized-proportion clean & deformed character variants in Blender 5.3
for empirical calibration of `optics_thresholds.json["learned_optics"]["stylized"]`.

Clean stylized controls (valid non-photoreal proportions that MUST NOT false-fail under --style stylized):
  stylized_clean_pixar     1.22x larger eyes, slightly slimmer jaw/chin, 1.08x larger head (Pixar/Disney proportions)
  stylized_clean_anime     1.35x larger eyes, narrower pointed chin, smaller refined nose (anime/JRPG proportions)
  stylized_clean_heroic    1.15x wider brow/jaw, bolder cheekbones, subtle angular planes (stylized RPG hero)

Deformed stylized failures (MUST still fail or escalate cleanly under --style stylized):
  stylized_bad_monster     Pixar base + 10 mm asymmetric low-freq blobby warp
  stylized_bad_melt        Pixar base + 16 mm one-sided vertical facial melt/sag
  stylized_bad_flat_mask   Pixar base projected flat (normal-relief camouflage)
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


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if args.body.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=args.body)
    else:
        bpy.ops.import_scene.gltf(filepath=args.body)
    arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    body = max((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    mw = np.array(body.matrix_world)
    minv = np.linalg.inv(mw[:3, :3])
    nv = len(body.data.vertices)
    co_local = np.empty(nv * 3)
    body.data.vertices.foreach_get("co", co_local)
    co_local = co_local.reshape(nv, 3)
    co = co_local @ mw[:3, :3].T + mw[:3, 3]
    body.data.calc_loop_triangles()
    tri = np.empty(len(body.data.loop_triangles) * 3, dtype=np.int64)
    body.data.loop_triangles.foreach_get("vertices", tri)
    vw, tw, inv = gfo.weld(co, tri.reshape(-1, 3), tol=0.0001)
    vn = gfo.vertex_normals(vw, tw)[inv]
    lm = gfo.compute_landmarks(vw, arm, None)
    cx = lm["center_x"]
    neck_z = lm["neck_z"]
    head_sel = (co[:, 2] > neck_z) & (np.abs(co[:, 0] - cx) < 0.14)
    hy_mid = 0.5 * (co[head_sel, 1].min() + co[head_sel, 1].max())
    nose_tip = co[head_sel][np.argmin(co[head_sel, 1])]
    eye_z = nose_tip[2] + 0.022
    head_center = np.array([cx, hy_mid, nose_tip[2] + 0.02])
    w_head = _smoothstep(neck_z - 0.01, neck_z + 0.04, co[:, 2]) * (
        1.0 - _smoothstep(0.11, 0.16, np.linalg.norm(co[:, :2] - head_center[:2], axis=1))
    )
    fc = np.array([cx, nose_tip[1] + 0.03, nose_tip[2] + 0.01])
    w_face = (1.0 - _smoothstep(0.75, 1.0, np.linalg.norm((co - fc) / np.array([0.075, 0.085, 0.105]), axis=1))) * (
        co[:, 1] < hy_mid + 0.01
    )

    def stylize(base_co: np.ndarray, head_scale: float, eye_scale: float, jaw_pinch: float, nose_trim: float) -> np.ndarray:
        p = base_co.copy()
        # Symmetric head scaling
        p += (p - head_center) * ((head_scale - 1.0) * w_head)[:, None]
        # Symmetric eye enlargement around left/right eye centers
        for sx in (-1.0, 1.0):
            ec = np.array([cx + sx * 0.031, nose_tip[1] + 0.024, eye_z])
            re = np.linalg.norm((base_co - ec) / np.array([0.024, 0.028, 0.022]), axis=1)
            we = (1.0 - _smoothstep(0.35, 1.0, re)) * w_head
            p += (base_co - ec) * ((eye_scale - 1.0) * we)[:, None]
        # Symmetric jawline tapering (anime/Pixar V-chin)
        low_jaw = (1.0 - _smoothstep(nose_tip[2] - 0.02, nose_tip[2] + 0.02, base_co[:, 2])) * w_head
        p[:, 0] -= (base_co[:, 0] - cx) * (jaw_pinch * low_jaw)
        # Subtle nose refinement
        rn = np.linalg.norm((base_co - nose_tip) / np.array([0.018, 0.025, 0.025]), axis=1)
        wn = (1.0 - _smoothstep(0.3, 1.0, rn)) * w_head
        p[:, 1] += nose_trim * wn
        return p

    pixar = stylize(co, head_scale=1.08, eye_scale=1.22, jaw_pinch=0.10, nose_trim=0.0025)
    anime = stylize(co, head_scale=1.12, eye_scale=1.34, jaw_pinch=0.18, nose_trim=0.0040)
    heroic = stylize(co, head_scale=1.04, eye_scale=1.10, jaw_pinch=-0.08, nose_trim=-0.0020)

    labels = {}

    def export(name: str, new_world: np.ndarray, expected: str, defects: list[str]) -> None:
        new_local = (new_world - mw[:3, 3]) @ minv.T
        body.data.vertices.foreach_set("co", new_local.ravel())
        body.data.update()
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        if arm:
            arm.select_set(True)
        bpy.context.view_layer.objects.active = body
        p = out / f"{name}.glb"
        bpy.ops.export_scene.gltf(filepath=str(p), use_selection=True, export_format="GLB")
        body.data.vertices.foreach_set("co", co_local.ravel())
        body.data.update()
        labels[name] = {"path": str(p), "expected_verdict": expected, "known_defects": defects, "style": "stylized"}

    export("stylized_clean_pixar", pixar, "PASS", [])
    export("stylized_clean_anime", anime, "PASS", [])
    export("stylized_clean_heroic", heroic, "PASS", [])

    # Bad stylized variants (built on top of the Pixar stylized base!)
    n_blob = _sin_noise(co, 0.030, 24, seed=9)
    export(
        "stylized_bad_monster",
        pixar + vn * (0.011 * n_blob * w_face)[:, None],
        "FAIL",
        ["FACE_3D_MIRROR_ASYMMETRY", "FACE_SKIN_LUMPINESS", "FACE_IDENTITY_DRIFT"],
    )
    side = _smoothstep(cx - 0.005, cx + 0.03, co[:, 0])
    low = 1.0 - _smoothstep(nose_tip[2] + 0.035, nose_tip[2] + 0.085, co[:, 2])
    d_melt = np.zeros_like(co)
    d_melt[:, 2] = -0.018 * w_face * side * low
    d_melt[:, 1] = 0.007 * w_face * side * low
    export(
        "stylized_bad_melt",
        pixar + d_melt,
        "FAIL",
        ["FACE_3D_MIRROR_ASYMMETRY", "FACE_LANDMARK_ASYMMETRY", "FACE_IDENTITY_DRIFT"],
    )
    flat_y = nose_tip[1] + 0.022 + 0.14 * ((co[:, 0] - cx) ** 2 + 0.6 * (co[:, 2] - (nose_tip[2] + 0.01)) ** 2)
    d_flat = np.zeros_like(co)
    d_flat[:, 1] = (flat_y - pixar[:, 1]) * 0.90 * w_face
    export(
        "stylized_bad_flat_mask",
        pixar + d_flat,
        "WARN",
        ["FACE_NORMAL_RELIEF_CAMOUFLAGE"],
    )

    (out / "stylized_labels.json").write_text(json.dumps(labels, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[STYLIZED_DONE] {list(labels)}")


if __name__ == "__main__":
    main()
