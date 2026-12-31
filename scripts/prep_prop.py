"""
GameAssetPipeline — Prop Prep: weld, clean, level and decimate a generated model for Unreal without tearing it.

Generated GLBs (Tripo, Hunyuan, Pixal3D) store a separate copy of every vertex on each side of a UV
seam. Decimating that directly moves the two copies apart and tears the model open along its texture
seams. This script welds the copies first, so the model stays closed.

Removing most of the triangles also drags the original textures across their seams, which shows as
jagged smears close up. So a decimated model gets a new UV layout, and its colour, occlusion /
roughness / metallic, normal and glow maps are re-baked from the full-quality source into one material.
A model already within `--target-tris` keeps its own UVs, textures and normals.

Steps: import -> join -> weld -> drop floating crumbs -> decimate -> new UVs -> bake -> yaw, height,
centre and sole at Z = 0 -> export GLB -> `<out>_prep_report.json`.

Exit codes: 0 = ready for Gate 1, 1 = the result has more open edges than the welded source or its
colours do not match the source surface (the GLB is still written so it can be inspected), 2 = bad input.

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

# Share of the surface whose colour may differ from the source at the same spot by more than the tolerance.
# On four ChessMatch3 pieces, smeared versions scored 0.62-1.89% and good ones 0.05-0.12%.
COLOR_TOLERANCE = 0.04
MAX_COLOR_MISMATCH_PCT = 0.3
# Bake cages as a share of the bounding-box diagonal (the wide one is proven on the same pieces, 3 mm at ~2 m).
MIN_TIGHT_CAGE = 0.0002
MIN_WIDE_CAGE = 0.0015


def parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weld, clean, level and decimate a generated prop for Unreal without tearing UV seams.")
    parser.add_argument("--input", required=True, help="Generated model (.glb or .gltf)")
    parser.add_argument("--out", required=True, help="Output .glb path")
    parser.add_argument("--target-tris", type=int, default=65000, help="LOD0 triangle budget (default: 65000; smaller models are not decimated)")
    parser.add_argument("--height-m", type=float, default=None, help="Scale uniformly to this height in metres (default: keep size)")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Rotate about Z in Blender space so the model faces the way your project expects")
    parser.add_argument("--texture-size", type=int, choices=[1024, 2048, 4096], default=4096, help="Baked texture size (default: 4096)")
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


def _drop_floating_crumbs(bm, diag: float, height_m: float | None) -> int:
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
    # Gate 1 also allows any gap up to 15 mm at the final size, so that limit is converted to the source's units.
    # The height comes from the large parts alone, because a loose piece above or below would skew it
    heights = [v.co.z for i, (faces, _) in enumerate(islands) if i not in small_set for f in faces for v in f.verts]
    scale = height_m / max(max(heights) - min(heights), 1e-9) if height_m else 1.0
    max_gap = max(0.015 / scale, diag * 0.015)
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
        if min(g for g in gaps if g is not None) > max_gap:
            doomed.extend(faces)
            dropped += 1
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="FACES")
    return dropped


def _principled(mat):
    if mat is None or mat.node_tree is None:
        return None
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def _occlusion_socket(mat):
    """The glTF importer keeps ambient occlusion on a separate group node that Cycles ignores."""
    for n in mat.node_tree.nodes:
        if n.type == "GROUP" and n.node_tree and n.node_tree.name.startswith("glTF Material Output"):
            return n.inputs.get("Occlusion")
    return None


def _has_image(materials) -> bool:
    return any(n.type == "TEX_IMAGE" and n.image for m in materials if m and m.node_tree for n in m.node_tree.nodes)


def _emit(mat, channel: str) -> None:
    """Make `mat` show one texture channel as pure emission so it can be baked without lighting."""
    nt = mat.node_tree
    bsdf = _principled(mat)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    emission = nt.nodes.new("ShaderNodeEmission")

    def feed(socket, target, fallback) -> None:
        if socket is not None and socket.is_linked:
            nt.links.new(socket.links[0].from_socket, target)
        else:
            target.default_value = fallback if socket is None else socket.default_value

    if channel == "basecolor":
        feed(bsdf.inputs["Base Color"], emission.inputs["Color"], (0.8, 0.8, 0.8, 1.0))
    elif channel == "emissive":
        feed(bsdf.inputs["Emission Color"], emission.inputs["Color"], (0.0, 0.0, 0.0, 1.0))
        feed(bsdf.inputs["Emission Strength"], emission.inputs["Strength"], 0.0)
    else:
        orm = nt.nodes.new("ShaderNodeCombineColor")
        feed(_occlusion_socket(mat), orm.inputs["Red"], 1.0)
        feed(bsdf.inputs["Roughness"], orm.inputs["Green"], 0.5)
        feed(bsdf.inputs["Metallic"], orm.inputs["Blue"], 0.0)
        nt.links.new(orm.outputs[0], emission.inputs["Color"])
    nt.links.new(emission.outputs[0], out.inputs["Surface"])


def _glows(mat) -> bool:
    bsdf = _principled(mat)
    strength, color = bsdf.inputs["Emission Strength"], bsdf.inputs["Emission Color"]
    if not strength.is_linked and strength.default_value <= 0.0:
        return False
    return color.is_linked or max(color.default_value[:3]) > 0.0


def _cage_sizes(source, obj, diag: float) -> tuple[float, float]:
    """A tight cage for most of the surface and a wide one that clears the source everywhere.

    A wide cage alone reaches through thin walls and across narrow gaps (ears, nostrils) and picks up the
    colour of the other side, so it only fills what the tight one misses.
    """
    import numpy as np
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons([v.co for v in source.data.vertices], [p.vertices for p in source.data.polygons])
    gaps = np.array([tree.find_nearest(p.center)[3] for p in obj.data.polygons])
    return (
        max(diag * MIN_TIGHT_CAGE, 1.2 * float(np.percentile(gaps, 95))),
        max(diag * MIN_WIDE_CAGE, 1.2 * float(gaps.max())),
    )


def _overlapping_faces(uv, size: int, active):
    """Triangles that land on texels an earlier triangle already uses. `uv` is (faces, 3, 2) in 0..1."""
    import numpy as np

    used = np.zeros((size, size), dtype=bool)
    bad = np.zeros(len(uv), dtype=bool)
    pts = uv * size - 0.5
    for t in np.flatnonzero(active):
        a, b, c = pts[t]
        x0, y0 = np.maximum(np.ceil(pts[t].min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.floor(pts[t].max(0)).astype(int), size - 1)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if x1 < x0 or y1 < y0 or abs(den) < 1e-9:
            continue
        x, y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / den
        v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / den
        inside = (u > 1e-3) & (v > 1e-3) & (u + v < 1.0 - 1e-3)
        block = used[y0 : y1 + 1, x0 : x1 + 1]
        bad[t] = bool((inside & block).any())
        if not bad[t]:
            block |= inside
    return bad


def _tidy_uvs(obj, size: int) -> int:
    """Give faces that share texels with others their own UV islands, pack tightly, and return how many there were.

    Smart UV Project can fold an island over itself (nostril rims, ears, hair), and then one place bakes over
    the other. It also packs very loosely when there are many small islands: on a rough 65,000-triangle test
    shape, a fixed gap of 4 pixels used 32% of the texture instead of 8%. Expects triangles only.
    """
    import bpy
    import numpy as np

    n = len(obj.data.polygons)
    layer = obj.data.uv_layers.active.uv
    uv = np.empty(n * 6, dtype=np.float32)
    layer.foreach_get("vector", uv)
    uv = uv.reshape(n, 3, 2).astype(float)
    level = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    while active.any():  # ends: the first active triangle never overlaps
        active = _overlapping_faces(uv, size, active)
        level[active] += 1
    uv[:, :, 0] += level[:, None] * 2.0  # moved apart, so packing sees separate islands
    layer.foreach_set("vector", uv.astype(np.float32).ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=4 / size, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    return int((level > 0).sum())


def _bake(source, obj, size: int, diag: float) -> dict:
    """New UV layout on `obj`, then bake the source's channels into one glTF material. Returns the images."""
    import bpy
    import numpy as np

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4

    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0008, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    moved = _tidy_uvs(obj, size)
    print(f"[prep] gave {moved} overlapping faces their own UV islands", flush=True)

    mat = bpy.data.materials.new(f"M_{obj.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    target = nt.nodes.new("ShaderNodeTexImage")
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    tight, wide = _cage_sizes(source, obj, diag)
    originals = list(source.data.materials)
    channels = ["basecolor", "orm", "normal"]
    if any(_glows(m) for m in originals):
        channels.append("emissive")
    images = {}
    hit = None
    for ch in channels:
        is_data = ch in ("normal", "orm")
        for i, m in enumerate(originals):
            source.data.materials[i] = m if ch == "normal" else m.copy()
            if ch != "normal":
                _emit(source.data.materials[i], ch)
        source.hide_render = False
        source.select_set(True)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        layers = []
        for cage, margin in ((tight, 0), (wide, max(8, size // 128))):
            img = bpy.data.images.new("_bake", size, size, alpha=True, is_data=is_data)
            img.generated_color = (0.0, 0.0, 0.0, 0.0)
            target.image = img
            nt.nodes.active = target
            bpy.ops.object.bake(
                type="NORMAL" if ch == "normal" else "EMIT", use_selected_to_active=True, normal_space="TANGENT",
                cage_extrusion=cage, max_ray_distance=cage * 2.3, margin=margin, margin_type="EXTEND",
            )
            px = np.empty(size * size * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            layers.append(px.reshape(-1, 4))
            bpy.data.images.remove(img)
        # A normal bake fills missed rays with a flat normal and full alpha, so only the colour bake shows the misses
        if hit is None:
            hit = layers[0][:, 3] > 0.0
        px = layers[1]
        px[hit] = layers[0][hit]
        # Unused texture space gets a neutral fill, so distant mips do not darken towards black
        empty = px[:, 3] <= 0.0
        px[empty, :3] = (0.5, 0.5, 1.0) if ch == "normal" else px[~empty, :3].mean(0)
        px[:, 3] = 1.0
        final = bpy.data.images.new(f"T_{obj.name}_{ch}", size, size, alpha=False, is_data=is_data)
        final.pixels.foreach_set(px.ravel())
        final.update()
        final.pack()
        images[ch] = final
        print(f"[prep] baked {ch}", flush=True)
    for i, m in enumerate(originals):
        source.data.materials[i] = m

    nt.nodes.remove(target)
    bsdf = _principled(mat)

    def tex(ch: str):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = images[ch]
        return n.outputs["Color"]

    nt.links.new(tex("basecolor"), bsdf.inputs["Base Color"])
    split = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex("orm"), split.inputs[0])
    nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex("normal"), nmap.inputs["Color"])
    nt.links.new(nmap.outputs[0], bsdf.inputs["Normal"])
    if "emissive" in images:
        nt.links.new(tex("emissive"), bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
    # The glTF exporter reads occlusion from a group with this name
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    extra = nt.nodes.new("ShaderNodeGroup")
    extra.node_tree = group
    nt.links.new(split.outputs["Red"], extra.inputs["Occlusion"])
    return images


def _color_mismatch_pct(source, obj, baked_color) -> float | None:
    """Share of the surface whose colour is clearly not the source's colour at the same place.

    Compares real colours, so it catches smears, missed rays and black spots. None when a source material
    does not take its colour straight from an image.
    """
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    def pixels(img):
        px = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        return px.reshape(img.size[1], img.size[0], img.channels)[:, :, :3]

    def lookup(px, uv):
        h, w = px.shape[:2]
        return px[np.floor(uv[:, 1] * h).astype(int) % h, np.floor(uv[:, 0] * w).astype(int) % w]

    def triangles(mesh):
        mesh.calc_loop_triangles()
        n = len(mesh.loop_triangles)
        vi, li, mi = np.empty(n * 3, dtype=np.int32), np.empty(n * 3, dtype=np.int32), np.empty(n, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", vi)
        mesh.loop_triangles.foreach_get("loops", li)
        mesh.loop_triangles.foreach_get("material_index", mi)
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        mesh.uv_layers.active.uv.foreach_get("vector", uv)
        return co.reshape(-1, 3), vi.reshape(-1, 3), uv.reshape(-1, 2)[li.reshape(-1, 3)], mi

    source_px = []
    for m in source.data.materials:
        links = _principled(m).inputs["Base Color"].links
        node = links[0].from_node if links else None
        if node is None or node.type != "TEX_IMAGE" or node.image is None:
            return None
        source_px.append(pixels(node.image))

    s_co, s_vi, s_uv, s_mi = triangles(source.data)
    tree = BVHTree.FromPolygons(s_co.tolist(), s_vi.tolist())
    co, vi, uvs, _ = triangles(obj.data)
    tri = co[vi]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    count, tries = 10_000, 12
    pick = rng.choice(len(area), count, p=area / area.sum())
    bary = rng.dirichlet((1.0, 1.0, 1.0), count)[..., None]
    pts, shown = (tri[pick] * bary).sum(1), lookup(pixels(baked_color), (uvs[pick] * bary).sum(1))

    # Fine texture differs from texel to texel and baking blends neighbours, so accept any colour that lies
    # between the ones found within a couple of baked texels
    texel = math.sqrt(area.sum() / 2.0 / (baked_color.size[0] * baked_color.size[1] * 0.5))
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    for t in range(tries):
        near = pts + (rng.normal(scale=texel * 1.5, size=pts.shape) if t else 0.0)
        hit_uv, hit_mat = np.empty((count, 2)), np.empty(count, dtype=int)
        for i, p in enumerate(near.tolist()):
            loc, _, ti, _ = tree.find_nearest(p)
            a, b, c = (Vector(s_co[k]) for k in s_vi[ti])
            e0, e1, e2 = b - a, c - a, loc - a
            d00, d01, d11, d20, d21 = e0.dot(e0), e0.dot(e1), e1.dot(e1), e2.dot(e0), e2.dot(e1)
            den = d00 * d11 - d01 * d01
            v, w = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den) if den > 0.0 else (0.0, 0.0)
            hit_uv[i] = s_uv[ti, 0] * (1.0 - v - w) + s_uv[ti, 1] * v + s_uv[ti, 2] * w
            hit_mat[i] = s_mi[ti]
        for k, px in enumerate(source_px):
            sel = hit_mat == k
            found = lookup(px, hit_uv[sel])
            low[sel], high[sel] = np.minimum(low[sel], found), np.maximum(high[sel], found)
    off = np.maximum(low - shown, shown - high).max(1)
    return float((off > COLOR_TOLERANCE).mean() * 100.0)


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

    has_uv = obj.data.uv_layers.active is not None
    for m in obj.data.materials:
        if _principled(m) is None:
            sys.stderr.write("ERROR: --input has a material without a standard glTF surface (unlit or missing).\n")
            return 2
        if _principled(m).inputs["Alpha"].is_linked:
            sys.stderr.write(f"ERROR: material {m.name} is see-through, which this script cannot bake.\n")
            return 2

    # The untouched source is what the textures are baked from and checked against
    source = obj.copy()
    source.data = obj.data.copy()
    bpy.context.scene.collection.objects.link(source)

    diag = max(obj.dimensions.length, 1e-9)
    src_tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    open_unwelded = _open_edges(bm)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=diag * 1e-6)
    crumbs = 0 if args.keep_crumbs else _drop_floating_crumbs(bm, diag, args.height_m)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    open_welded = _open_edges(bm)
    welded_tris = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()

    bpy.context.view_layer.objects.active = obj
    decimated = welded_tris > args.target_tris
    if decimated:
        dec = obj.modifiers.new("LOD0", "DECIMATE")
        dec.ratio = args.target_tris / welded_tris
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)
    for p in obj.data.polygons:
        p.use_smooth = True

    mismatch = None
    baked = decimated and has_uv and _has_image(source.data.materials)
    if baked:
        if obj.data.has_custom_normals:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        images = _bake(source, obj, args.texture_size, diag)
        mismatch = _color_mismatch_pct(source, obj, images["basecolor"])
    else:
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
    if mismatch is not None and mismatch > MAX_COLOR_MISMATCH_PCT:
        problems.append(f"TEXTURE_MISMATCH ({mismatch:.2f}% of the surface shows the wrong colour > {MAX_COLOR_MISMATCH_PCT}%)")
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
        "textures_baked": baked,
        "color_mismatch_pct": None if mismatch is None else round(mismatch, 3),
        "size_m": [round((hi[i] - lo[i]) * scale, 4) for i in range(3)],
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    out_path.with_name(f"{out_path.stem}_prep_report.json").write_text(text, encoding="utf-8")
    print(f"\n=== PROP PREP REPORT ===\n{text}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
