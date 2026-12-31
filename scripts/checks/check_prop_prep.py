#!/usr/bin/env python3
"""Fail when prop prep tears a model along its UV seams, or Gate 1 misses such a tear.

Needs Blender's Python module (`pip install bpy`, Python 3.13) and takes a few seconds.
Fix: keep the weld before decimation and the texture bake in scripts/prep_prop.py, and TORN_UV_SEAMS in scripts/mesh_qa_inspect.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
TARGET_TRIS = 9000


def make_source(path: Path) -> None:
    """A lumpy smooth ball cut into many UV islands, exported to glTF so its seam vertices are split."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=192, ring_count=96, radius=0.5, location=(0, 0, 0.5))
    ball = bpy.context.object
    tex = bpy.data.textures.new("lumps", "CLOUDS")
    tex.noise_scale = 0.08
    mod = ball.modifiers.new("lumps", "DISPLACE")
    mod.texture, mod.strength = tex, 0.03
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.shade_smooth()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.01)
    bpy.ops.object.mode_set(mode="OBJECT")
    # Coloured spots painted by position, so they run unbroken across seams and any smear shows a wrong colour
    mat = bpy.data.materials.new("spots")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    coords, cells, glow, tex = (nt.nodes.new(f"ShaderNode{n}") for n in ("TexCoord", "TexVoronoi", "Emission", "TexImage"))
    cells.inputs["Scale"].default_value = 12.0
    tex.image = bpy.data.images.new("spots", 2048, 2048)
    nt.links.new(coords.outputs["Object"], cells.inputs["Vector"])
    nt.links.new(cells.outputs["Color"], glow.inputs["Color"])
    nt.links.new(glow.outputs[0], out.inputs["Surface"])
    ball.data.materials.append(mat)
    nt.nodes.active = tex
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.samples = 1
    bpy.ops.object.bake(type="EMIT", margin=8)
    tex.image.pack()
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bpy.ops.export_scene.gltf(filepath=str(path))


def make_torn(source: Path, path: Path) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    obj = next(o for o in bpy.data.objects if o.type == "MESH")
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("d", "DECIMATE")
    mod.ratio = TARGET_TRIS / len(obj.data.polygons)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.export_scene.gltf(filepath=str(path))


def overlapping_after_tidy() -> tuple[int, int]:
    """Faces sharing texels before and after prep's UV step, on a grid whose UVs are folded in half."""
    import bpy
    import numpy as np
    from prep_prop import _overlapping_faces, _tidy_uvs

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8)
    obj = bpy.context.object
    mod = obj.modifiers.new("t", "TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier=mod.name)
    for loop in obj.data.uv_layers.active.uv:
        loop.vector.x = min(loop.vector.x, 1.0 - loop.vector.x)

    def count() -> int:
        uv = np.array([loop.vector[:] for loop in obj.data.uv_layers.active.uv]).reshape(-1, 3, 2)
        return int(_overlapping_faces(uv, 512, np.ones(len(uv), dtype=bool)).sum())

    before = count()
    _tidy_uvs(obj, 512)
    return before, count()


def make_cup(path: Path) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.2, depth=0.5, end_fill_type="NOTHING", location=(0, 0, 0.25))
    bpy.ops.export_scene.gltf(filepath=str(path))


def gate1(path: Path, out: Path) -> dict:
    cmd = [sys.executable, str(SCRIPTS / "mesh_qa_inspect.py"), "--input", str(path),
           "--mode", "prop", "--no-render", "--out-dir", str(out)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads((out / "mesh_qa_report.json").read_text(encoding="utf-8"))


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        src, torn, cup, good = d / "src.glb", d / "torn.glb", d / "cup.glb", d / "good.glb"
        make_source(src)
        make_torn(src, torn)
        make_cup(cup)
        prep = subprocess.run(
            [sys.executable, str(SCRIPTS / "prep_prop.py"), "--input", str(src), "--out", str(good),
             "--target-tris", str(TARGET_TRIS), "--height-m", "1.5", "--texture-size", "2048"],
            capture_output=True, text=True,
        )
        errors = []
        if prep.returncode != 0:
            errors.append(f"prep_prop.py exited {prep.returncode}:\n{prep.stdout[-1500:]}{prep.stderr[-1500:]}")
        else:
            report = json.loads((d / "good_prep_report.json").read_text(encoding="utf-8"))
            if not report["textures_baked"] or report["color_mismatch_pct"] is None:
                errors.append(f"prep did not bake and compare the textures: {report}")
            r = gate1(good, d / "g")
            if r["open_boundary_edge_count"] or r["triangle_count"] > TARGET_TRIS or abs(r["size_xyz_m"][2] - 1.5) > 0.001:
                errors.append(f"prepped model is not closed, on budget and 1.5 m tall: {r['open_boundary_edge_count']} open edges, "
                              f"{r['triangle_count']} tris, {r['size_xyz_m']}")
        if not any(f.startswith("TORN_UV_SEAMS") for f in gate1(torn, d / "t")["flags"]):
            errors.append("Gate 1 did not flag a torn model")
        before, after = overlapping_after_tidy()
        if not before or after:
            errors.append(f"prep left faces sharing the same texels: {before} before, {after} after")
        if gate1(cup, d / "c")["torn_seam_edge_count"]:
            errors.append("Gate 1 called the open rim of a cup a tear")
    if errors:
        print("ERROR: prop prep check failed:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("prop prep check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
