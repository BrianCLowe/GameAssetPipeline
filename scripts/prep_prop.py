"""
GameAssetPipeline — Prop Prep: weld, clean, level and decimate a generated model for Unreal without tearing it.

Generated GLBs (Tripo, Hunyuan, Pixal3D) store a separate copy of every vertex on each side of a UV
seam. Decimating that directly moves the two copies apart and tears the model open along its texture
seams. This script welds the copies first, so the seam stays one edge, then decimates to `--target-tris`.
UVs and textures are kept as they are; shading normals are copied from the source so its normal map
still matches.

Steps: import -> join -> weld -> drop floating crumbs -> decimate -> source normals -> yaw, height,
centre and sole at Z = 0 -> export GLB -> `<out>_prep_report.json`.

Exit codes: 0 = ready for Gate 1, 1 = the result has more open edges than the welded source or its
textures slid too far (the GLB is still written so it can be inspected), 2 = bad input.

Runs from ordinary Python (launches Blender 5.x headlessly) or through `scripts/run_blender.ps1`:
  python scripts/prep_prop.py --input raw_tripo.glb --out output/sm_barrel.glb --target-tris 65000 --height-m 0.9
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import blender_launch  # noqa: E402

# Worst acceptable texture movement (95th percentile), as a percentage of the model's bounding-box diagonal.
MAX_UV_SLIDE_P95_PCT = 2.0


def parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weld, clean, level and decimate a generated prop for Unreal without tearing UV seams.")
    parser.add_argument("--input", required=True, help="Generated model (.glb or .gltf)")
    parser.add_argument("--out", required=True, help="Output .glb path")
    parser.add_argument("--target-tris", type=int, default=65000, help="LOD0 triangle budget (default: 65000; smaller models are not decimated)")
    parser.add_argument("--height-m", type=float, default=None, help="Scale uniformly to this height in metres (default: keep size)")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Rotate about Z in Blender space so the model faces the way your project expects")
    parser.add_argument("--keep-crumbs", action="store_true", help="Keep small disconnected pieces that float clear of the model")
    args = parser.parse_args(argv)
    if args.target_tris < 100:
        parser.error("--target-tris must be >= 100")
    if args.height_m is not None and not (math.isfinite(args.height_m) and args.height_m > 0.0):
        parser.error("--height-m must be finite and > 0")
    if not math.isfinite(args.yaw_deg):
        parser.error("--yaw-deg must be finite")
    if Path(args.input).suffix.lower() not in (".glb", ".gltf"):
        parser.error("--input must be a .glb or .gltf file")
    if Path(args.out).suffix.lower() != ".glb":
        parser.error("--out must end in .glb")
    if Path(args.out).resolve() == Path(args.input).resolve():
        parser.error("--out must not overwrite --input")
    return args


def _open_edges(bm) -> int:
    return sum(1 for e in bm.edges if e.is_boundary)


def _drop_floating_crumbs(bm, diag: float) -> int:
    """Delete small islands floating clear of the main body (same size and gap limits as Gate 1). Needs a welded mesh."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    seen = [False] * len(bm.faces)
    islands = []
    for start in bm.faces:
        if seen[start.index]:
            continue
        seen[start.index] = True
        stack, faces = [start], []
        while stack:
            f = stack.pop()
            faces.append(f)
            for v in f.verts:
                for g in v.link_faces:
                    if not seen[g.index]:
                        seen[g.index] = True
                        stack.append(g)
        cos = [v.co for f in faces for v in f.verts]
        lo = Vector([min(c[i] for c in cos) for i in range(3)])
        hi = Vector([max(c[i] for c in cos) for i in range(3)])
        islands.append((faces, (hi - lo).length))
    if len(islands) < 2:
        return 0
    main = max(range(len(islands)), key=lambda i: (len(islands[i][0]), islands[i][1]))
    small = [i for i, (_, d) in enumerate(islands) if i != main and d < diag * 0.065]
    if not small:
        return 0
    small_set = set(small)
    bm.verts.index_update()
    tree = BVHTree.FromPolygons(
        [v.co.copy() for v in bm.verts],
        [[v.index for v in f.verts] for i, (faces, _) in enumerate(islands) if i not in small_set for f in faces],
    )
    doomed = []
    dropped = 0
    for i in small:
        faces = islands[i][0]
        gaps = [tree.find_nearest(v.co)[3] for f in faces for v in f.verts]
        if min(g for g in gaps if g is not None) > diag * 0.015:
            doomed.extend(faces)
            dropped += 1
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="FACES")
    return dropped


def _surface_samples(mesh, count: int, seed: int):
    """Area-weighted random surface points and the UV each one shows."""
    import numpy as np

    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    vi = np.empty(n * 3, dtype=np.int64)
    li = np.empty(n * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", vi)
    mesh.loop_triangles.foreach_get("loops", li)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    uv = np.empty(len(mesh.loops) * 2)
    mesh.uv_layers.active.uv.foreach_get("vector", uv)
    pts = co.reshape(-1, 3)[vi.reshape(-1, 3)]
    uvs = uv.reshape(-1, 2)[li.reshape(-1, 3)]
    area = np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(n, count, p=area / area.sum())
    bary = rng.dirichlet((1.0, 1.0, 1.0), count)[..., None]
    return (pts[pick] * bary).sum(1), (uvs[pick] * bary).sum(1)


def _uv_slide_p95_pct(source, result, diag: float) -> float:
    """How far a texture detail moved: 3D distance between a result point and where its UV sat on the source."""
    import numpy as np
    from mathutils.kdtree import KDTree

    src_pts, src_uvs = _surface_samples(source, 200_000, 0)
    tree = KDTree(len(src_uvs))
    for i, (u, v) in enumerate(src_uvs.tolist()):
        tree.insert((u, v, 0.0), i)
    tree.balance()
    pts, uvs = _surface_samples(result, 10_000, 1)
    idx = [tree.find((u, v, 0.0))[1] for u, v in uvs.tolist()]
    return float(np.percentile(np.linalg.norm(src_pts[idx] - pts, axis=1), 95) / diag * 100.0)


def main() -> int:
    args = parse_cli_args(blender_launch.script_args())
    in_path, out_path = Path(args.input).resolve(), Path(args.out).resolve()
    if not in_path.is_file():
        sys.stderr.write(f"ERROR: --input not found: {in_path}\n")
        return 2
    blender_launch.relaunch_inside_blender_if_needed(__file__)

    import bmesh
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_path))
    if any(o.type == "ARMATURE" for o in bpy.data.objects):
        sys.stderr.write("ERROR: --input is rigged. Prep the model before rigging it.\n")
        return 2
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not parts:
        sys.stderr.write("ERROR: --input has no mesh faces.\n")
        return 2

    # Flatten parenting and transforms, then join into one object
    worlds = {o: o.matrix_world.copy() for o in parts}
    for o in parts:
        if o.data.users > 1:
            o.data = o.data.copy()
        o.parent = None
        o.data.transform(worlds[o])
        if worlds[o].determinant() < 0:
            o.data.flip_normals()
        o.matrix_world = Matrix.Identity(4)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    for o in list(bpy.data.objects):
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.name = obj.data.name = out_path.stem

    # The untouched source is kept to copy normals from and to measure texture movement against
    source = obj.copy()
    source.data = obj.data.copy()
    bpy.context.scene.collection.objects.link(source)

    diag = max(obj.dimensions.length, 1e-9)
    src_tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    open_unwelded = _open_edges(bm)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=diag * 1e-6)
    crumbs = 0 if args.keep_crumbs else _drop_floating_crumbs(bm, diag)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    open_welded = _open_edges(bm)
    welded_tris = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()

    bpy.context.view_layer.objects.active = obj
    if welded_tris > args.target_tris:
        dec = obj.modifiers.new("LOD0", "DECIMATE")
        dec.ratio = args.target_tris / welded_tris
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)

    for p in obj.data.polygons:
        p.use_smooth = True
    xfer = obj.modifiers.new("SourceNormals", "DATA_TRANSFER")
    xfer.object = source
    xfer.use_loop_data = True
    xfer.data_types_loops = {"CUSTOM_NORMAL"}
    xfer.loop_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.modifier_apply(modifier=xfer.name)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    open_result = _open_edges(bm)
    bm.free()
    has_uv = obj.data.uv_layers.active is not None
    slide = _uv_slide_p95_pct(source.data, obj.data, diag) if has_uv else None
    bpy.data.objects.remove(source, do_unlink=True)

    # Face the right way, scale, centre and stand on Z = 0
    obj.data.transform(Matrix.Rotation(math.radians(args.yaw_deg), 4, "Z"))
    lo = [min(v.co[i] for v in obj.data.vertices) for i in range(3)]
    hi = [max(v.co[i] for v in obj.data.vertices) for i in range(3)]
    scale = args.height_m / max(hi[2] - lo[2], 1e-9) if args.height_m else 1.0
    move = Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    obj.data.transform(Matrix.Scale(scale, 4) @ move)
    obj.data.update()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out_path), export_format="GLB", use_selection=True, export_animations=False)

    problems = []
    if open_result > open_welded + 8:
        problems.append(f"TORN_BY_DECIMATION (open edges {open_welded} -> {open_result})")
    if slide is not None and slide > MAX_UV_SLIDE_P95_PCT:
        problems.append(f"TEXTURE_SLIDE (p95 {slide:.2f}% of size > {MAX_UV_SLIDE_P95_PCT}%; raise --target-tris)")
    report = {
        "status": "FAIL" if problems else "OK",
        "problems": problems,
        "input": str(in_path),
        "output": str(out_path),
        "source_tris": src_tris,
        "result_tris": len(obj.data.polygons),
        "open_edges_unwelded_source": open_unwelded,
        "open_edges_welded_source": open_welded,
        "open_edges_result": open_result,
        "crumbs_dropped": crumbs,
        "uv_slide_p95_pct_of_size": None if slide is None else round(slide, 3),
        "size_m": [round((hi[i] - lo[i]) * scale, 4) for i in range(3)],
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    out_path.with_name(f"{out_path.stem}_prep_report.json").write_text(text, encoding="utf-8")
    print(f"\n=== PROP PREP REPORT ===\n{text}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
