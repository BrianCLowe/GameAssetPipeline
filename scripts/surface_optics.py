"""
GameAssetPipeline — Gate 1 surface optics (Blender 5.3): ripple, back faces, unpainted texture and real features.

Used by scripts/mesh_qa_inspect.py. Each function reads the plain arrays of `collect_surface`, so none needs a render:

  measure_ripple         How wavy glossy smooth panels look in reflections. A panel's true curve makes its normals change
                         linearly across a small patch, so the patch is fitted with a linear normal field and what is left
                         over, in degrees, is ripple. Normal maps count. Patches with an edge or ornament are left out.
  measure_back_faces     Parts whose faces point inwards. Points on each connected part are checked for a clear line to the
                         outside from their front and from their back. Unreal draws one-sided materials from the front only.
  measure_unpainted_uvs  Triangles that read the sheet's blank fill colour because their UVs miss the painted area.
  find_mirrored_glow     Glowing pictures shown both plain and mirrored, where lettering would read backwards.
  find_normal_lookalikes Roughness/metal sheets that Unreal may take for normal maps.
  measure_features       Whether glow, see-through glass and separate moving parts exist as such, or are only painted on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GLOSSY_ROUGHNESS = 0.45      # rougher surfaces blur a reflection too much for ripple to show
RIPPLE_RADIUS = 0.006        # patch radius as a share of the model's diagonal
RIPPLE_PROBES = 4000
RIPPLE_DISC_POINTS = 32
WELD_M = 0.0002              # same weld distance as the topology audit
INWARD_SHARE = 0.7           # a part seen from its back more often than this faces inwards
INWARD_EXPOSURE = 0.15       # below this a part's back is only glimpsed through gaps
MIN_SEEN_RAYS = 12           # fewer clear lines than this is too little to judge a part by

Trace = Callable[[Any], "tuple[Any, int | None]"]


@dataclass
class MaterialInfo:
    name: str
    base: np.ndarray | None = None
    rough: np.ndarray | None = None       # single channel
    normal: np.ndarray | None = None      # tangent-space XYZ
    emission: np.ndarray | None = None
    alpha: np.ndarray | None = None       # single channel
    roughness: float = 0.5
    alpha_value: float = 1.0
    transmission: float = 0.0
    emission_strength: float = 0.0
    emission_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal_strength: float = 1.0
    two_sided: bool = False               # as marked in a glTF file; other formats do not say
    rough_metal: np.ndarray | None = None
    rough_metal_name: str = ""


@dataclass
class Surface:
    tri: np.ndarray        # (T, 3, 3) world positions
    nrm: np.ndarray        # (T, 3, 3) world shading normals
    uv: np.ndarray         # (T, 3, 2)
    mat: np.ndarray        # (T,) index into materials
    obj: np.ndarray        # (T,) index into objects
    materials: list[MaterialInfo]
    objects: list[bpy.types.Object]
    has_uv: np.ndarray     # (T,)
    face_n: np.ndarray = field(init=False)
    area: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        c = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        ln = np.linalg.norm(c, axis=1)
        self.area = 0.5 * ln
        self.face_n = c / np.maximum(ln, 1e-20)[:, None]


def _pixels(img: bpy.types.Image | None, cache: dict[int, np.ndarray | None]) -> np.ndarray | None:
    if img is None:
        return None
    key = img.as_pointer()
    if key not in cache:
        w, h = img.size[0], img.size[1]
        arr = None
        if getattr(img, "source", "") != "TILED" and w > 0 and h > 0 and len(img.pixels) == w * h * 4:
            arr = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            arr = arr.reshape(h, w, 4)
        cache[key] = arr
    return cache[key]


def _read_material(mat: bpy.types.Material | None, trace: Trace, cache: dict[int, np.ndarray | None], is_gltf: bool) -> MaterialInfo:
    info = MaterialInfo(name=mat.name if mat else "(no material)")
    info.two_sided = bool(is_gltf and mat and not mat.use_backface_culling)
    nodes = mat.node_tree.nodes if mat and mat.node_tree else []
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return info
    inp = bsdf.inputs
    info.base = _pixels(trace(inp["Base Color"])[0], cache)
    rough_img, ch = trace(inp["Roughness"])
    rough = _pixels(rough_img, cache)
    if rough is not None:
        info.rough = rough[:, :, ch if ch is not None else 1]
        if trace(inp["Metallic"])[0] == rough_img:
            info.rough_metal, info.rough_metal_name = rough, rough_img.name
    info.roughness = float(inp["Roughness"].default_value)
    info.normal = _pixels(trace(inp["Normal"])[0], cache)
    nmap = next((n for n in nodes if n.type == "NORMAL_MAP"), None)
    if nmap is not None:
        info.normal_strength = float(nmap.inputs["Strength"].default_value)
    alpha_img, ch = trace(inp["Alpha"])
    alpha = _pixels(alpha_img, cache)
    if alpha is not None:
        info.alpha = alpha[:, :, ch if ch is not None else 3]
    info.alpha_value = float(inp["Alpha"].default_value)
    info.transmission = float(inp["Transmission Weight"].default_value)
    info.emission_strength = float(inp["Emission Strength"].default_value)
    info.emission = _pixels(trace(inp["Emission Color"])[0], cache)
    info.emission_color = tuple(inp["Emission Color"].default_value[:3])
    return info


def collect_surface(mesh_objs: list[bpy.types.Object], trace: Trace, is_gltf: bool) -> Surface:
    """World-space triangles, shading normals, UVs and materials of the evaluated meshes."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cache: dict[int, np.ndarray | None] = {}
    materials: list[MaterialInfo] = []
    mat_index: dict[int, int] = {}
    parts: list[tuple[np.ndarray, ...]] = []
    for oi, obj in enumerate(mesh_objs):
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        if not me:
            continue
        me.calc_loop_triangles()
        n_tri = len(me.loop_triangles)
        if n_tri == 0:
            ev.to_mesh_clear()
            continue
        slots = []
        for m in [s.material for s in ev.material_slots] or [None]:
            key = m.as_pointer() if m else 0
            if key not in mat_index:
                mat_index[key] = len(materials)
                materials.append(_read_material(m, trace, cache, is_gltf))
            slots.append(mat_index[key])

        def grab(source: Any, attr: str, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
            a = np.empty(int(np.prod(shape)), dtype=dtype)
            source.foreach_get(attr, a)
            return a.reshape(shape)

        vi = grab(me.loop_triangles, "vertices", (n_tri, 3), np.int32)
        li = grab(me.loop_triangles, "loops", (n_tri, 3), np.int32)
        co = grab(me.vertices, "co", (len(me.vertices), 3), np.float32).astype(np.float64)
        cn = grab(me.corner_normals, "vector", (len(me.loops), 3), np.float32).astype(np.float64)
        mi = np.clip(grab(me.loop_triangles, "material_index", (n_tri,), np.int32), 0, len(slots) - 1)
        layer = me.uv_layers.active
        uv = grab(layer.uv, "vector", (len(me.loops), 2), np.float32) if layer else np.zeros((len(me.loops), 2), np.float32)
        mw = np.array(ev.matrix_world, dtype=np.float64)
        rot = mw[:3, :3]
        co = co @ rot.T + mw[:3, 3]
        cn = cn @ np.linalg.pinv(rot)
        cn /= np.maximum(np.linalg.norm(cn, axis=1), 1e-20)[:, None]
        if np.linalg.det(rot) < 0.0:  # a mirrored object keeps its outside on the outside in glTF and in Unreal
            vi, li = vi[:, ::-1], li[:, ::-1]
        parts.append((co[vi], cn[li], uv[li], np.array(slots)[mi], np.full(n_tri, oi), np.full(n_tri, layer is not None)))
        ev.to_mesh_clear()
    if not parts:
        parts = [(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), np.zeros(0, int), np.zeros(0, int), np.zeros(0, bool))]
    tri, nrm, uv, mat, obj_i, has_uv = (np.concatenate(p) for p in zip(*parts))
    ok = np.isfinite(tri).all(axis=(1, 2))
    return Surface(tri[ok], nrm[ok], uv[ok], mat[ok], obj_i[ok], materials, list(mesh_objs), has_uv[ok] & np.isfinite(uv[ok]).all(axis=(1, 2)))


def _texel(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest texel of a bottom-up image, UVs repeating."""
    h, w = img.shape[:2]
    return img[np.minimum((uv[:, 1] % 1.0 * h).astype(int), h - 1), np.minimum((uv[:, 0] % 1.0 * w).astype(int), w - 1)]


def _bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x, y = uv[:, 0] % 1.0 * w - 0.5, uv[:, 1] % 1.0 * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((img[y0 % h, x0 % w] * (1 - fx) + img[y0 % h, (x0 + 1) % w] * fx) * (1 - fy)
            + (img[(y0 + 1) % h, x0 % w] * (1 - fx) + img[(y0 + 1) % h, (x0 + 1) % w] * fx) * fy)


def _sample_points(s: Surface, faces: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One random point on each listed face: position, barycentric weights and UV."""
    r1, r2 = np.sqrt(rng.random(len(faces))), rng.random(len(faces))
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
    return np.einsum("ij,ijk->ik", w, s.tri[faces]), w, np.einsum("ij,ijk->ik", w, s.uv[faces])


def _shading_normals(s: Surface, faces: np.ndarray, w: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Interpolated vertex normals with the normal map applied, as a renderer would see them."""
    n = np.einsum("ij,ijk->ik", w, s.nrm[faces])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    for mi, info in enumerate(s.materials):
        sel = np.flatnonzero((s.mat[faces] == mi) & s.has_uv[faces])
        if info.normal is None or len(sel) == 0:
            continue
        f = faces[sel]
        e1, e2 = s.tri[f, 1] - s.tri[f, 0], s.tri[f, 2] - s.tri[f, 0]
        d1, d2 = s.uv[f, 1] - s.uv[f, 0], s.uv[f, 2] - s.uv[f, 0]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        good = np.abs(det) > 1e-14
        t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * np.sign(det)[:, None]
        nn = n[sel]
        t -= nn * np.einsum("ij,ij->i", t, nn)[:, None]
        tl = np.linalg.norm(t, axis=1)
        good &= tl > 1e-14
        t /= np.maximum(tl, 1e-20)[:, None]
        b = np.cross(nn, t) * np.sign(det)[:, None]
        m = _bilinear(info.normal, uv[sel])[:, :3].astype(np.float64) * 2.0 - 1.0
        m[:, :2] *= info.normal_strength
        out = t * m[:, 0:1] + b * m[:, 1:2] + nn * m[:, 2:3]
        out /= np.maximum(np.linalg.norm(out, axis=1), 1e-20)[:, None]
        n[sel] = np.where(good[:, None], out, nn)
    return n


def _barycentric(tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    a, b, q = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], p - tri[:, 0]
    aa, ab, bb, qa, qb = (np.einsum("ij,ij->i", x, y) for x, y in ((a, a), (a, b), (b, b), (q, a), (q, b)))
    det = np.maximum(aa * bb - ab * ab, 1e-30)
    w1, w2 = np.clip((bb * qa - ab * qb) / det, 0, 1), np.clip((aa * qb - ab * qa) / det, 0, 1)
    return np.column_stack([1 - w1 - w2, w1, w2])


def build_bvh(tri: np.ndarray) -> BVHTree:
    return BVHTree.FromPolygons(tri.reshape(-1, 3).tolist(), np.arange(len(tri) * 3).reshape(-1, 3).tolist(), all_triangles=True)


def measure_ripple(s: Surface, bvh: BVHTree, part: np.ndarray, diag_m: float) -> dict[str, Any]:
    """Leftover waviness of the shading normals on glossy smooth panels, in degrees."""
    empty = {"evaluated": False, "glossy_area_pct": 0.0, "panel_probe_count": 0, "ripple_p50_deg": 0.0,
             "by_material": []}
    total = float(s.area.sum())
    if total <= 0:
        return empty
    rng = np.random.default_rng(7)
    radius = diag_m * RIPPLE_RADIUS
    faces = rng.choice(len(s.area), size=RIPPLE_PROBES * 4, p=s.area / total)
    pos, _, uv = _sample_points(s, faces, rng)
    rough = np.array([m.roughness for m in s.materials])[s.mat[faces]]
    for mi, info in enumerate(s.materials):
        if info.rough is not None:
            sel = np.flatnonzero((s.mat[faces] == mi) & s.has_uv[faces])
            rough[sel] = _texel(info.rough, uv[sel])
    glossy = rough < GLOSSY_ROUGHNESS
    empty["glossy_area_pct"] = round(100.0 * float(glossy.mean()), 1)
    faces, pos = faces[glossy][:RIPPLE_PROBES], pos[glossy][:RIPPLE_PROBES]

    # Feel out a small disc round each probe: short rays straight down onto the surface
    k = np.arange(RIPPLE_DISC_POINTS)
    ring, turn = np.sqrt((k + 0.5) / len(k)), k * 2.39996323
    du, dv = ring * np.cos(turn), ring * np.sin(turn)
    probe, hit_face, hit_pos = [], [], []
    for i, (p, f) in enumerate(zip(pos, faces)):
        n0 = s.face_n[f]
        u = np.cross(n0, (0.0, 0.0, 1.0) if abs(n0[2]) < 0.9 else (1.0, 0.0, 0.0))
        u /= max(np.linalg.norm(u), 1e-12)
        starts = p + n0 * (0.5 * radius) + radius * (du[:, None] * u + dv[:, None] * np.cross(n0, u))
        down = Vector(-n0)
        for q in starts:
            loc, _, fi, _ = bvh.ray_cast(q, down, radius)
            if fi is not None and s.mat[fi] == s.mat[f] and part[fi] == part[f] and s.face_n[fi] @ n0 > 0.5:
                probe.append(i)
                hit_face.append(fi)
                hit_pos.append(loc)
    probe_a, hit, at = np.array(probe, dtype=int), np.array(hit_face, dtype=int), np.array(hit_pos).reshape(-1, 3)
    w = _barycentric(s.tri[hit], at)
    nrm = _shading_normals(s, hit, w, np.einsum("ij,ijk->ik", w, s.uv[hit]))
    bounds = np.searchsorted(probe_a, np.arange(len(pos) + 1))
    ripple, mats = [], []
    for i in range(len(pos)):
        lo, hi = bounds[i], bounds[i + 1]
        if hi - lo < RIPPLE_DISC_POINTS * 0.6:
            continue  # too narrow to be a panel
        n, rel = nrm[lo:hi], (at[lo:hi] - pos[i]) / radius
        # Two in-plane axes are enough: on a smooth patch height depends on them only to second order
        _, _, axes = np.linalg.svd(rel - rel.mean(0), full_matrices=False)
        a = np.column_stack([np.ones(hi - lo), rel @ axes[0], rel @ axes[1]])
        keep = np.ones(hi - lo, dtype=bool)
        for _ in range(4):  # refit without the points past a crease, so a panel's own edge does not count as ripple
            fit, *_ = np.linalg.lstsq(a[keep], n[keep], rcond=None)
            left = np.degrees(np.linalg.norm(n - a @ fit, axis=1))
            new = left <= max(2.5 * float(np.median(left)), 0.05)
            if np.array_equal(new, keep):
                break
            keep = new
        ripple.append(math.sqrt(float(np.mean(left[keep] ** 2))))
        mats.append(s.mat[faces[i]])
    if len(ripple) < 60:
        return empty | {"panel_probe_count": len(ripple)}
    r, mats_a = np.array(ripple), np.array(mats)
    by_mat = [{"material": s.materials[m].name, "probes": int((mats_a == m).sum()),
               "p50_deg": round(float(np.median(r[mats_a == m])), 2)}
              for m in np.unique(mats_a) if (mats_a == m).sum() >= 20]
    return {
        "evaluated": True,
        "glossy_area_pct": empty["glossy_area_pct"],
        "panel_probe_count": len(r),
        "panel_probe_share_pct": round(100.0 * len(r) / max(1, len(faces)), 1),
        "ripple_p50_deg": round(float(np.median(r)), 2),
        "by_material": sorted(by_mat, key=lambda d: -d["p50_deg"]),
    }


def connected_parts(s: Surface) -> np.ndarray:
    """Part number of each triangle. Triangles join across an edge only when both wind the same way round it."""
    key = np.round(s.tri.reshape(-1, 3) / WELD_M).astype(np.int64)
    _, v = np.unique(key, axis=0, return_inverse=True)
    v = v.reshape(-1, 3).astype(np.int64)
    n = int(v.max()) + 1
    a, b = v.reshape(-1), v[:, [1, 2, 0]].reshape(-1)
    face = np.repeat(np.arange(len(v)), 3)
    fwd, rev = a * n + b, b * n + a
    order = np.argsort(fwd)
    at = np.minimum(np.searchsorted(fwd[order], rev), len(fwd) - 1)
    hit = fwd[order][at] == rev
    f0, f1 = face[hit], face[order][at][hit]
    label = np.arange(len(v))
    while True:  # pointer-jumping union: each pass at least halves the number of trees
        l0, l1 = label[f0], label[f1]
        lo, hi = np.minimum(l0, l1), np.maximum(l0, l1)
        if np.array_equal(lo, hi):
            break
        np.minimum.at(label, hi, lo)
        while not np.array_equal(label, label[label]):
            label = label[label]
    return np.unique(label, return_inverse=True)[1]


def _solid_faces(s: Surface) -> np.ndarray:
    return ~np.array([_is_see_through(m) for m in s.materials])[s.mat]


def _view_directions() -> np.ndarray:
    """Directions towards viewers all round, leaving out those steeply below: props stand on the ground."""
    z = (np.arange(24) + 0.5) / 24 * 1.5 - 0.5
    phi = np.arange(24) * 2.39996323
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _clear_lines(bvh: BVHTree, pos: np.ndarray, dirs: np.ndarray, wanted: np.ndarray, diag_m: float) -> np.ndarray:
    """(points, directions): whether nothing stands between the point and the outside. Only `wanted` lines are tried."""
    clear = np.zeros(wanted.shape, dtype=bool)
    vecs = [Vector(d) for d in dirs]
    for i, j in zip(*np.nonzero(wanted)):
        clear[i, j] = bvh.ray_cast(Vector(pos[i]) + vecs[j] * (diag_m * 2e-5), vecs[j])[0] is None
    return clear


def _is_see_through(m: MaterialInfo) -> bool:
    if m.alpha is not None:
        return bool((m.alpha < 0.95).mean() > 0.01)
    return m.alpha_value < 0.95 or m.transmission > 0.05


def measure_back_faces(s: Surface, bvh: BVHTree, view: BVHTree, part: np.ndarray, diag_m: float, max_rays: int = 400000) -> dict[str, Any]:
    """Parts that show their back to the outside, which Unreal leaves out on one-sided materials.

    `bvh` holds all faces, `view` only those that are not see-through. A solid part behind glass is in view, but a pane's far side
    seen through its near side is how glass should look, so panes are judged against all faces. `exposure_pct` is the share of lines from a part's back that
    get out: about 50 and up for a part in plain sight, a few for one glimpsed through a gap.
    """
    out: dict[str, Any] = {"part_count": 0, "inward_parts": [], "gap_backs": [], "partly_inward_parts": []}
    if len(s.tri) == 0 or s.area.sum() <= 0:
        return out
    n_parts = int(part.max()) + 1
    out["part_count"] = n_parts
    part_area = np.bincount(part, s.area)
    solid = _solid_faces(s)
    two_sided = np.array([m.two_sided for m in s.materials])[s.mat]
    dirs = _view_directions()
    rng = np.random.default_rng(11)
    worth = np.flatnonzero(part_area > (diag_m * 0.002) ** 2)
    worth = worth[np.argsort(-part_area[worth])]
    budget = max_rays // len(dirs)
    per_part = np.maximum(12, np.minimum(600, budget * part_area[worth] / part_area.sum())).astype(int)
    worth = worth[np.cumsum(per_part) <= max(budget, per_part[0] if len(per_part) else 0)]
    order = np.argsort(part, kind="stable")
    start = np.searchsorted(part[order], np.arange(n_parts + 1))
    for k, pid in enumerate(worth):
        members = order[start[pid]:start[pid + 1]]
        faces = rng.choice(members, size=per_part[k], p=s.area[members] / s.area[members].sum())
        pos, _, _ = _sample_points(s, faces, rng)
        facing = s.face_n[faces] @ dirs.T
        clear = _clear_lines(view if solid[members].mean() > 0.5 else bvh, pos, dirs, np.abs(facing) >= 0.25, diag_m)
        front, back = int((clear & (facing > 0)).sum()), int((clear & (facing < 0)).sum())
        if front + back < MIN_SEEN_RAYS or back / (front + back) <= 0.1:
            continue
        exposure = back / max(1, int((facing <= -0.25).sum()))
        box = s.tri[members].reshape(-1, 3)
        entry = {"object": s.objects[int(np.bincount(s.obj[members]).argmax())].name,
                 "material": s.materials[int(np.bincount(s.mat[members]).argmax())].name,
                 "two_sided": bool(two_sided[members].mean() > 0.5),
                 "triangles": len(members), "area_cm2": round(float(part_area[pid]) * 1e4, 2),
                 "back_share_pct": round(100.0 * back / (front + back), 1), "exposure_pct": round(100.0 * exposure, 1),
                 "center_m": [round(float(c), 3) for c in (box.min(0) + box.max(0)) / 2],
                 "seen_at_m": [round(float(c), 3) for c in pos[(clear & (facing < 0)).sum(1).argmax()]]}
        if back / (front + back) <= INWARD_SHARE:
            out["partly_inward_parts"].append(entry)
        else:
            out["inward_parts" if exposure >= INWARD_EXPOSURE else "gap_backs"].append(entry)
    return out


def _blank_fill(img: np.ndarray, uv: np.ndarray, uv_area: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Colour code of each texel, and the code of the sheet's blank fill if it has one.

    A fill is one exact colour in large flat fields that the model's UVs hardly use: a big share of the sheet, a small share of the
    UV area. A plain colour that the model really uses takes a similar share of both, so it is not mistaken for a fill.
    """
    u8 = np.round(np.clip(img, 0, 1) * 255).astype(np.uint32)
    code = (u8[..., 0] << 24) | (u8[..., 1] << 16) | (u8[..., 2] << 8) | u8[..., 3]
    values, counts = np.unique(code[::2, ::2], return_counts=True)
    used = _texel(code, uv)
    for i in np.argsort(-counts)[:3]:
        share = counts[i] / counts.sum()
        at = code == values[i]
        step = max(2, img.shape[1] // 256)
        flat = (at[:, step:] & at[:, :-step]).sum() / max(1, at[:, :-step].sum())
        used_share = uv_area[used == values[i]].sum() / max(uv_area.sum(), 1e-20)
        if share >= 0.02 and flat >= 0.8 and used_share < 0.5 * share:
            return code, int(values[i])
    return None


def measure_unpainted_uvs(s: Surface, bvh: BVHTree, diag_m: float) -> dict[str, Any]:
    """Triangles that show the blank fill of their colour sheet, and how much of that can be seen from outside."""
    out: dict[str, Any] = {"triangle_count": 0, "area_cm2": 0.0, "visible_area_cm2": 0.0, "visible_area_pct": 0.0, "by_material": [], "spots": []}
    weights = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 2, 2], [2, 1, 2], [2, 2, 1]], dtype=np.float64)
    weights /= weights.sum(1, keepdims=True)
    dirs = _view_directions()
    visible_total = 0.0
    for mi, info in enumerate(s.materials):
        f = np.flatnonzero((s.mat == mi) & s.has_uv)
        if info.base is None or len(f) == 0:
            continue
        d1, d2 = s.uv[f, 1] - s.uv[f, 0], s.uv[f, 2] - s.uv[f, 0]
        uv_area = np.abs(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1])
        found = _blank_fill(info.base, s.uv[f].mean(1), uv_area)
        if found is None:
            continue
        code, fill = found
        share = np.mean([_texel(code, np.einsum("j,ijk->ik", w, s.uv[f])) == fill for w in weights], axis=0)
        bad = np.flatnonzero(share > 0.4)
        if len(bad) == 0:
            continue
        area = s.area[f[bad]] * share[bad]
        probe = bad if len(bad) <= 2000 else np.random.default_rng(5).choice(bad, 2000, replace=False)
        facing = s.face_n[f[probe]] @ dirs.T
        seen = _clear_lines(bvh, s.tri[f[probe]].mean(1), dirs, facing > 0.1, diag_m).any(1)
        probe_area = s.area[f[probe]] * share[probe]
        visible = float(area.sum()) * float(probe_area[seen].sum()) / max(float(probe_area.sum()), 1e-20)
        visible_total += visible
        out["triangle_count"] += len(bad)
        out["area_cm2"] += float(area.sum()) * 1e4
        out["by_material"].append({"material": info.name, "triangles": len(bad), "visible_area_cm2": round(visible * 1e4, 2),
                                   "fill_rgb": [fill >> 24 & 255, fill >> 16 & 255, fill >> 8 & 255]})
        big = np.argsort(-probe_area * seen)[:4]
        out["spots"] += [{"material": info.name, "xyz_m": [round(float(c), 3) for c in s.tri[f[probe[i]]].mean(0)],
                          "area_cm2": round(float(probe_area[i]) * 1e4, 2)} for i in big if seen[i]]
    out["area_cm2"] = round(out["area_cm2"], 2)
    out["visible_area_cm2"] = round(visible_total * 1e4, 2)
    out["visible_area_pct"] = round(100.0 * visible_total / max(float(s.area.sum()), 1e-20), 3)
    return out


def find_mirrored_glow(s: Surface) -> list[dict[str, Any]]:
    """Materials whose glow picture is shown mirrored on at least a tenth of their area and plain on another tenth.

    One way throughout is fine, even mirrored: a picture can be drawn mirrored to suit, as the scripted car's tyre lettering is.
    """
    out = []
    for mi, info in enumerate(s.materials):
        f = np.flatnonzero((s.mat == mi) & s.has_uv)
        if info.emission is None or info.emission_strength <= 0 or len(f) == 0:
            continue
        pic = info.emission[:: max(1, info.emission.shape[0] // 256), :: max(1, info.emission.shape[1] // 256), :3]
        if np.abs(pic - pic[:, ::-1]).mean() < 0.1 * max(float(pic.mean()), 1e-6):
            continue  # looks the same mirrored
        d1, d2 = s.uv[f, 1] - s.uv[f, 0], s.uv[f, 2] - s.uv[f, 0]
        turn = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        share = float(s.area[f][turn < 0].sum() / max(float(s.area[f][turn != 0].sum()), 1e-20))
        if 0.1 <= share <= 0.9:
            out.append({"material": info.name, "mirrored_area_pct": round(100.0 * share, 1)})
    return out


def find_normal_lookalikes(materials: list[MaterialInfo]) -> list[dict[str, Any]]:
    """Roughness/metal sheets whose colours read as unit vectors pointing out of the surface, as a normal map's do.

    Unreal guesses normal maps from sampled pixels. The limits here are ours: a gold sheet it got wrong has a median length of
    1.10, and sheets it took correctly 1.05 pointing sideways, or 1.36 and up.
    """
    out = {}
    for info in materials:
        if info.rough_metal is None:
            continue
        sheet = info.rough_metal
        rgb = sheet[:: max(1, sheet.shape[0] // 256), :: max(1, sheet.shape[1] // 256), :3].reshape(-1, 3)
        vec = rgb * 2.0 - 1.0
        if vec[:, 2].mean() > 0.5 and 0.8 <= np.median(np.linalg.norm(vec, axis=1)) <= 1.25:
            out[info.rough_metal_name] = {"material": info.name, "image": info.rough_metal_name, "average_rgb": [round(float(c), 2) for c in rgb.mean(0)]}
    return list(out.values())


def measure_features(s: Surface, diag_m: float) -> dict[str, Any]:
    """Glow, see-through surfaces and separate moving parts that the model really has."""
    total = max(float(s.area.sum()), 1e-20)
    glow, glass = {}, {}
    for mi, info in enumerate(s.materials):
        f = np.flatnonzero(s.mat == mi)
        if len(f) == 0:
            continue
        uv = s.uv[f].mean(1)
        lit = np.full(len(f), max(info.emission_color) * info.emission_strength)
        if info.emission is not None:
            lit = np.where(s.has_uv[f], _texel(info.emission, uv)[:, :3].max(1) * info.emission_strength, 0.0)
        clear = np.full(len(f), info.transmission > 0.05 or (info.alpha is None and info.alpha_value < 0.95))
        if info.alpha is not None:
            clear |= s.has_uv[f] & (_texel(info.alpha, uv) < 0.95)
        for found, mask in ((glow, lit > 0.05), (glass, clear)):
            area = float(s.area[f][mask].sum())
            if area > 1e-5 * total:
                found[info.name] = round(area * 1e4, 1)
    parts = []
    pivots = [np.array(o.matrix_world.translation) for o in s.objects]
    for i, o in enumerate(s.objects):
        p = s.tri[s.obj == i].reshape(-1, 3)
        if len(s.objects) < 2 or len(p) == 0:
            continue
        lo, hi = p.min(0), p.max(0)
        own = all(np.linalg.norm(pivots[i] - q) > 1e-4 * diag_m for j, q in enumerate(pivots) if j != i)
        slack = 0.05 * np.linalg.norm(hi - lo)
        if own and (pivots[i] >= lo - slack).all() and (pivots[i] <= hi + slack).all():
            parts.append(o.name)
    return {"glow_area_cm2": glow, "see_through_area_cm2": glass, "moving_parts": parts}


def parse_expected(text: str) -> dict[str, int]:
    """`glow,glass,parts:4` as {"glow": 1, "glass": 1, "parts": 4}."""
    want: dict[str, int] = {}
    for item in filter(None, (w.strip().lower() for w in text.split(","))):
        name, _, count = item.partition(":")
        if name not in ("glow", "glass", "parts") or (count and (name != "parts" or not count.isdigit() or int(count) < 1)):
            raise ValueError(f"'{item}' is not one of glow, glass, parts or parts:<number>")
        want[name] = int(count or 1)
    return want


def missing_features(features: dict[str, Any], want: dict[str, int]) -> list[str]:
    missing = []
    if "glow" in want and not features["glow_area_cm2"]:
        missing.append("EXPECTED_GLOW_MISSING (no material gives off light; lamps and screens are at most painted on)")
    if "glass" in want and not features["see_through_area_cm2"]:
        missing.append("EXPECTED_GLASS_MISSING (no material is see-through; windows are at most painted on)")
    have = len(features["moving_parts"])
    if have < want.get("parts", 0):
        missing.append(f"EXPECTED_MOVING_PARTS_MISSING ({have} of {want['parts']}; a moving part is its own object with its pivot inside it)")
    return missing


def sample_surface(s: Surface, count: int) -> np.ndarray:
    rng = np.random.default_rng(3)
    return _sample_points(s, rng.choice(len(s.area), size=count, p=s.area / s.area.sum()), rng)[0]


def run_surface_optics(s: Surface, diag_m: float, expect: dict[str, int]) -> dict[str, Any]:
    if len(s.tri) == 0 or s.area.sum() <= 0:
        return {}
    part = connected_parts(s)
    bvh = build_bvh(s.tri)
    solid = _solid_faces(s)
    # Glass does not hide what is behind it, so only solid faces block a view
    view = bvh if solid.all() or not solid.any() else build_bvh(s.tri[solid])
    features = measure_features(s, diag_m)
    return {"ripple": measure_ripple(s, bvh, part, diag_m), "back_faces": measure_back_faces(s, bvh, view, part, diag_m),
            "unpainted_uvs": measure_unpainted_uvs(s, view, diag_m), "features": features,
            "mirrored_glow": find_mirrored_glow(s), "normal_map_lookalikes": find_normal_lookalikes(s.materials),
            "missing_features": missing_features(features, expect)}
