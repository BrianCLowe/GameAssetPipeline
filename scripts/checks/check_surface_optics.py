#!/usr/bin/env python3
"""Fail when Gate 1 misses a known surface fault, or reports one on a clean model.

Needs Blender's Python module (`pip install bpy`, Python 3.13) and takes about a minute.
Fix: the measurement named in the message, in scripts/surface_optics.py or scripts/reference_pose.py, or its rule in scripts/mesh_qa_inspect.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import bpy  # noqa: E402  (first: bmesh comes with it)
import bmesh  # noqa: E402
import numpy as np  # noqa: E402

import mesh_qa_inspect  # noqa: E402
import reference_pose  # noqa: E402

TOKENS = ("PARTS_FACING_INWARDS", "BACK_FACES_IN_VIEW", "UNPAINTED_TEXTURE_IN_VIEW", "RIPPLED_REFLECTIONS", "EXPECTED_GLOW_MISSING",
          "EXPECTED_GLASS_MISSING", "EXPECTED_MOVING_PARTS_MISSING", "TWO_SIDED_PARTS_FACING_INWARDS", "MIRRORED_GLOW_TEXTURE",
          "ROUGH_METAL_SHEET_LOOKS_LIKE_NORMAL_MAP", "TORN_UV_SEAMS", "FLOATING_TRASH_ISLANDS")
NEED_ALL = ("--expect", "glow,glass,parts:2")


def gloss(name: str = "gloss", two_sided: bool = False, **inputs: object) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = not two_sided
    for key, value in {"Roughness": 0.1, **{k.replace("_", " "): v for k, v in inputs.items()}}.items():
        mat.node_tree.nodes["Principled BSDF"].inputs[key].default_value = value
    return mat


def finish(mat: bpy.types.Material | None = None) -> bpy.types.Object:
    obj = bpy.context.object
    bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat or gloss())
    return obj


def ball(lump_m: float = 0.0, mat: bpy.types.Material | None = None, **kw: object) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256 if lump_m else 96, ring_count=128 if lump_m else 48, radius=0.5, location=(0, 0, 0.5))
    if lump_m:
        tex = bpy.data.textures.new("lumps", "CLOUDS")
        tex.noise_scale = 0.03
        mod = bpy.context.object.modifiers.new("lumps", "DISPLACE")
        mod.texture, mod.strength = tex, lump_m
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return finish(mat)


def ring(reverse: bool, two_sided: bool = False) -> None:
    bpy.ops.mesh.primitive_torus_add(major_radius=0.52, minor_radius=0.02, location=(0, 0, 0.5))
    if reverse:
        bpy.context.object.data.flip_normals()
    finish(gloss(two_sided=two_sided))


def picture(mat: bpy.types.Material, socket: str, pixels: np.ndarray) -> bpy.types.Material:
    """Feed one input of the material, or roughness and metal as one glTF sheet, from a picture."""
    h, w, _ = pixels.shape
    img = bpy.data.images.new("picture", w, h)
    img.pixels.foreach_set(np.dstack([pixels, np.ones((h, w))]).astype(np.float32).ravel())
    img.pack()
    nt = mat.node_tree
    tex, bsdf = nt.nodes.new("ShaderNodeTexImage"), nt.nodes["Principled BSDF"]
    tex.image = img
    if socket != "RoughMetal":
        nt.links.new(tex.outputs["Color"], bsdf.inputs[socket])
        return mat
    img.colorspace_settings.name = "Non-Color"
    split = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex.outputs["Color"], split.inputs[0])
    nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    return mat


def sign(mirrored: bool) -> None:
    """Two lit panels with the same lopsided picture, the second one plain or mirrored."""
    lit = np.zeros((64, 64, 3))
    lit[8:56, 8:20] = 1.0
    mat = picture(gloss("sign", Emission_Strength=2.0), "Emission Color", lit)
    ball()
    for x in (-0.8, 0.8):
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=(x, 0, 0.5))
        if mirrored and x > 0:
            for loop in bpy.context.object.data.uv_layers.active.uv:
                loop.vector.x = 1.0 - loop.vector.x
        bpy.context.object.data.materials.append(mat)


def sheet(red: float) -> None:
    ball(mat=picture(gloss(), "RoughMetal", np.full((64, 64, 3), (red, 0.42, 0.95))))


def many_pieces() -> None:
    """Open two-sided tiles stuck into a slab and each other at all angles, and a small knob that only touches its own small stem."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    finish()
    rng = np.random.default_rng(2)
    for _ in range(120):
        x, y = rng.uniform(-0.4, 0.4, 2)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.2, location=(x, y, 1.0),
                                        rotation=(*rng.uniform(-0.5, 0.5, 2), rng.uniform(0, 6.28)))
        finish(gloss(two_sided=True))
    for z, r in ((1.03, 0.012), (1.06, 0.012), (1.1, 0.03)):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(0.45, 0.45, z))
        finish()


def torn_block() -> None:
    """A lumpy block split at its sharp edges, as UV seams do, and then reduced without a weld."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    obj = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=40, use_grid_fill=True)
    for v in bm.verts:
        v.co *= 1.0 + 0.1 * math.sin(4 * v.co.x + 5 * v.co.y) + 0.03 * math.sin(15 * v.co.x + 9 * v.co.y + 11 * v.co.z)
    bm.normal_update()
    bmesh.ops.split_edges(bm, edges=[e for e in bm.edges if e.calc_face_angle(0.0) > math.radians(60.0)])
    bm.to_mesh(obj.data)
    bm.free()
    mod = obj.modifiers.new("reduce", "DECIMATE")
    mod.ratio = 0.15
    bpy.ops.object.modifier_apply(modifier=mod.name)
    finish(gloss(Roughness=0.8, two_sided=True))


def crumbs() -> None:
    ball()
    for x in (0.9, 0.93):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.01, location=(x, 0, 0.5))
        finish()


def cup() -> None:
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.2, depth=0.5, end_fill_type="NOTHING", location=(0, 0, 0.25))
    finish()


def painted(blank: bool) -> None:
    """A ball on a sheet painted in its lower half only. `blank` sends the top cap to the unpainted half."""
    colours = np.zeros((256, 256, 3))
    colours[:128] = (0.5, 0.2, 0.2) + np.random.default_rng(0).random((128, 256, 3)) * 0.2
    obj = ball(mat=picture(gloss(), "Base Color", colours))
    uv = obj.data.uv_layers.active.uv
    for poly in obj.data.polygons:
        cap = blank and poly.center.z > 0.45
        for i in poly.loop_indices:
            uv[i].vector.y = 0.45 * uv[i].vector.y + (0.52 if cap else 0.02)


def featured() -> None:
    ball()
    for x, mat in ((0.8, gloss("lamp", Emission_Strength=3.0)), (-0.8, gloss("window", Alpha=0.4))):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(x, 0, 0.5))
        finish(mat)


def gate1(make, d: Path, *args: str) -> set[str]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make()
    path = d / "model.glb"
    bpy.ops.export_scene.gltf(filepath=str(path))
    sys.argv = ["mesh_qa_inspect.py", "--input", str(path), "--mode", "prop", "--no-render", "--out-dir", str(d), *args]
    with contextlib.redirect_stdout(io.StringIO()):
        if mesh_qa_inspect.main():
            raise SystemExit("ERROR: mesh_qa_inspect.py could not run")
    report = json.loads((d / "mesh_qa_report.json").read_text(encoding="utf-8"))
    return {t for t in TOKENS for line in report["flags"] + report["warnings"] if line.startswith(t + " ")}


def pose_errors() -> list[str]:
    """An L-shaped block with a tall back, seen from known cameras."""
    rng = np.random.default_rng(1)
    pts = np.concatenate([rng.random((20000, 3)) * (1, 2, 0.4) + (-0.5, -1, -0.3), rng.random((20000, 3)) * (0.6, 0.6, 0.5) + (-0.5, 0.4, 0.1)])
    errors = []
    for yaw, pitch in ((30, 20), (-50, 10), (140, 15)):
        mask = reference_pose._outline_from(pts, math.radians(yaw), math.radians(pitch), 5.0)
        p = reference_pose.find_three_quarter(pts, mask, 0.0, rear=abs(yaw) > 90)
        if abs(p.yaw_deg - yaw) > 5 or abs(p.pitch_deg - pitch) > 6:
            errors.append(f"camera at yaw {yaw}, pitch {pitch} was taken for {p}")
    wedge = pts[:20000] * np.stack([1 + 0.4 * pts[:20000, 1], np.ones(20000), np.ones(20000)], axis=1)  # narrow at the front, -Y
    seen = reference_pose._outline_from(wedge, math.pi, math.pi / 2, 20.0)
    for turns in range(4):
        found = reference_pose.find_top(wedge, np.rot90(seen, -turns), 0.0, "auto").picture_turns
        if found != turns:
            errors.append(f"a top picture needing {turns} quarter turns got {found}")
    return errors


def picture_errors(d: Path) -> list[str]:
    """A picture of a ring as a ready-made cut-out, and a picture with nothing in it."""
    y, x = np.mgrid[-1:1:96j, -1:1:96j]
    ring_mask = np.abs(np.hypot(x, y) - 0.6) < 0.2
    paths = []
    for name, alpha in (("ring", ring_mask), ("empty", np.zeros_like(ring_mask))):
        img = bpy.data.images.new(name, 96, 96, alpha=True)
        img.pixels.foreach_set(np.dstack([np.full((96, 96, 3), 0.5), alpha]).astype(np.float32).ravel())
        img.filepath_raw, img.file_format = str(d / f"{name}.png"), "PNG"
        img.save()
        paths.append(img.filepath_raw)
    gate1(ball, d, "--ref-top", paths[0], "--ref-rear-three-quarter", paths[1], "--samples", "8")
    report = json.loads((d / "mesh_qa_report.json").read_text(encoding="utf-8"))
    errors = []
    if any(w.startswith("REF_TOP_RAGGED_CUTOUT") for w in report["warnings"]):
        errors.append("the hole in a clean cut-out of a ring was called ragged")
    if not any(f.startswith("REF_REAR_THREE_QUARTER_SILHOUETTE_MISMATCH") for f in report["flags"]):
        errors.append("an empty picture did not fail")
    return errors


def side_errors(d: Path) -> list[str]:
    """A cart facing -Y with a low nose: a picture of its left side has the nose on the left and must fit without mirroring."""
    def cart() -> None:
        for y0, y1, h in ((-1.0, -0.4, 0.3), (-0.4, 1.0, 1.0)):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, (y0 + y1) / 2, h / 2), scale=(0.8, y1 - y0, h))
            finish()

    alpha = np.zeros((128, 256))
    alpha[14:44, 28:88] = alpha[14:114, 88:228] = 1.0  # rows run bottom to top
    img = bpy.data.images.new("left", 256, 128, alpha=True)
    img.pixels.foreach_set(np.dstack([np.full((128, 256, 3), 0.5), alpha]).astype(np.float32).ravel())
    img.filepath_raw, img.file_format = str(d / "left.png"), "PNG"
    img.save()
    gate1(cart, d, "--ref-side", img.filepath_raw, "--samples", "8")
    view = json.loads((d / "mesh_qa_report.json").read_text(encoding="utf-8"))["reference_views"][0]
    if view["auto_mirrored_horizontal"] or view["silhouette_iou"] < 0.9:
        return [f"a picture of the left side was not compared with the left side (mirrored {view['auto_mirrored_horizontal']}, overlap {view['silhouette_iou']})"]
    return []


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cases = [
        ("smooth glossy ball", ball, (), set()),
        ("glossy ball with lumps", lambda: ball(0.012), (), {"RIPPLED_REFLECTIONS"}),
        ("matt ball with lumps", lambda: ball(0.012, gloss(Roughness=0.8)), (), set()),
        ("ball with a ring", lambda: (ball(), ring(False)), (), set()),
        ("ball with a reversed ring", lambda: (ball(), ring(True)), (), {"PARTS_FACING_INWARDS"}),
        ("ball with a reversed ring marked two-sided", lambda: (ball(), ring(True, True)), (), {"TWO_SIDED_PARTS_FACING_INWARDS"}),
        ("slab covered in separate tiles", many_pieces, (), set()),
        ("block torn along its sharp edges", torn_block, (), {"TORN_UV_SEAMS"}),
        ("roughness picture without metal", lambda: ball(mat=picture(gloss(), "Roughness", np.full((64, 64, 3), 0.8))), (), set()),
        ("ball with two crumbs beside it", crumbs, (), {"FLOATING_TRASH_ISLANDS"}),
        ("two signs", lambda: sign(False), (), set()),
        ("two signs, one mirrored", lambda: sign(True), (), {"MIRRORED_GLOW_TEXTURE"}),
        ("gold sheet with white in red", lambda: sheet(1.0), (), set()),
        ("gold sheet that looks like a normal map", lambda: sheet(0.76), (), {"ROUGH_METAL_SHEET_LOOKS_LIKE_NORMAL_MAP"}),
        ("cup without an inner wall", cup, (), {"BACK_FACES_IN_VIEW"}),
        ("ball on the painted half of its sheet", lambda: painted(False), (), set()),
        ("ball with an unpainted cap", lambda: painted(True), (), {"UNPAINTED_TEXTURE_IN_VIEW"}),
        ("model with a lamp, a window and loose parts", featured, NEED_ALL, set()),
        ("plain ball that should have all features", ball, NEED_ALL,
         {"EXPECTED_GLOW_MISSING", "EXPECTED_GLASS_MISSING", "EXPECTED_MOVING_PARTS_MISSING"}),
    ]
    errors = pose_errors()
    with tempfile.TemporaryDirectory() as tmp:
        errors += picture_errors(Path(tmp)) + side_errors(Path(tmp))
        for title, make, args, want in cases:
            got = gate1(make, Path(tmp), *args)
            if got != want:
                errors.append(f"{title}: expected {sorted(want) or 'nothing'}, got {sorted(got) or 'nothing'}")
    if errors:
        print("ERROR: surface optics check failed:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"surface optics check OK ({len(cases)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
