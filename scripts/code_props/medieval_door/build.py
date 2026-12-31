"""Build the medieval door: geometry, 4K textures and a GLB, all from code.

    python build.py --out out/door                       # as designed
    python build.py --out out/wide --set width=1.4 --set planks=6 --set arch_rise=0
"""
import argparse, math, os, sys, time
import numpy as np, bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import *; import surfaces as tex
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--out', required=True); ap.add_argument('--res', type=int, default=4096, help='texture size')
ap.add_argument('--mask-res', type=int, default=2048, help='size of the occlusion and edge bake (the slow part)')
ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help='change a dimension from geometry.P')
ap.add_argument('--wood-tile', nargs='+', help='one or more folders, each with a seamless *_baseColor, *_height and *_roughness set (grain vertical); each board takes its fine grain from one of them')
ap.add_argument('--tile-width', type=float, default=.6, help='real width of that tile in metres')
ap.add_argument('--tile-tint', type=float, default=.5, help='0 keeps the tile colour, 1 pulls its average to the oak of the script')
args = ap.parse_args(); RES, OUT, BR = args.res, os.path.abspath(args.out), args.mask_res; os.makedirs(OUT, exist_ok=True)
for kv in args.set:
    k, v = kv.split('=', 1)
    if k not in P: ap.error(f'unknown setting {k}; choose from {", ".join(P)}')
    P[k] = tuple(float(x) for x in v.split(',')) if isinstance(P[k], tuple) else type(P[k])(float(v))
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.1f}s]', *a, flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
parts, flat, x_off = build(); log('parts', len(parts))

# ---- islands: gather, un-mirror, pack -------------------------------------------------
isl = {}
for pi, p in enumerate(parts):
    for fi, k in enumerate(p.isl): isl.setdefault((pi, k), []).append(fi)
def sarea(q): q = np.asarray(q); return .5*np.sum(q[:,0]*np.roll(q[:,1],-1)-np.roll(q[:,0],-1)*q[:,1])
boxes = []
for (pi, k), fs in isl.items():
    p = parts[pi]; uv = np.concatenate([np.array(p.uv[f], float) for f in fs])*p.scale
    if sum(sarea(p.uv[f]) for f in fs) < 0: uv[:,0] *= -1
    best = None
    for a in np.linspace(0, math.pi/2, 1 if p.kind == WOOD else 31):
        c, s = math.cos(a), math.sin(a); q = uv@np.array([[c, s], [-s, c]]); e = np.ptp(q, 0)
        if best is None or e[0]*e[1] < best[0]*.999: best = (e[0]*e[1], q, e)
    q = best[1]; e = best[2]
    if e[0] > e[1]: q = np.stack([-q[:,1], q[:,0]], 1); e = e[::-1]
    boxes.append([(pi, k), fs, q-q.min(0), e])
boxes.sort(key=lambda b: (-b[3][1], -b[3][0]))
def pack(W, m):
    sky = [(0., 0., W)]; pos = []; top = 0        # skyline: x, y, width
    for b in boxes:
        best = None
        for rot in (0, 1):
            w, h = (b[3][0]+m, b[3][1]+m) if not rot else (b[3][1]+m, b[3][0]+m)
            for i in range(len(sky)):
                x = sky[i][0]
                if x+w > W+1e-9: break
                y = 0; j = i
                while j < len(sky) and sky[j][0] < x+w-1e-9: y = max(y, sky[j][1]); j += 1
                if y+h > W: continue
                if best is None or (y+h, x) < best[0]: best = ((y+h, x), x, y, w, h, rot)
        if best is None: return None
        _, x, y, w, h, rot = best; new = []
        for sx, sy, sw in sky:
            if sx < x: new.append((sx, sy, min(sw, x-sx)))
            if sx+sw > x+w: a = max(sx, x+w); new.append((a, sy, sx+sw-a))
        new = [n for n in new if n[2] > 1e-9]+[(x, y+h, w)]; sky = sorted(new); pos.append((x, y, rot))
    return pos
lo, hi = .5, 3.
while (pos := pack(hi, hi*7/2048)) is None: lo, hi = hi, hi*1.5      # grow until everything fits
for _ in range(18):
    mid = (lo+hi)/2; r = pack(mid, mid*7/2048)
    if r: hi, pos = mid, r
    else: lo = mid
W = hi; area = sum(sum(abs(sarea(parts[b[0][0]].uv[f])) for f in b[1])*parts[b[0][0]].scale**2 for b in boxes)
log(f'atlas {W:.2f} m, use {area/W/W:.0%}, {4096/W/1000:.2f} px/mm at 4K')

# ---- one mesh ------------------------------------------------------------------------
V, Fc, UV, PI, LOC = [], [], [], [], []; off = []
for p in parts: off.append(len(V)); V += p.v; LOC += p.loc
fuv = {}
for (key, fs, q, e), (x, y, rot) in zip(boxes, pos):
    m = W*3.5/2048; i = 0
    if rot: q = np.stack([e[1]-q[:,1], q[:,0]], 1)
    for f in fs:
        n = len(parts[key[0]].f[f]); fuv[key[0], f] = (q[i:i+n]+[x+m, y+m])/W; i += n
for pi, p in enumerate(parts):
    for f, idx in enumerate(p.f): Fc.append([off[pi]+i for i in idx]); UV.append(fuv[pi, f]); PI.append(pi)
me = bpy.data.meshes.new('SM_MedievalDoor'); me.from_pydata(V, [], Fc); ul = me.uv_layers.new(name='UVMap')
ul.data.foreach_set('uv', np.concatenate(UV).ravel()); me.update()
ob = bpy.data.objects.new('SM_MedievalDoor', me); sc = bpy.context.scene; sc.collection.objects.link(ob)
me.calc_loop_triangles(); T = len(me.loop_triangles)
# outward check for every part
Vn = np.array(V); PIa = np.array(PI)
tri = np.empty(T*3, int); me.loop_triangles.foreach_get('vertices', tri); tri = tri.reshape(-1, 3)
tl = np.empty(T*3, int); me.loop_triangles.foreach_get('loops', tl); tl = tl.reshape(-1, 3)
tp = np.empty(T, int); me.loop_triangles.foreach_get('polygon_index', tp); tpart = PIa[tp]
flip = set()
for pi in range(len(parts)):
    t = Vn[tri[tpart == pi]]; c = t.reshape(-1, 3).mean(0) if parts[pi].kind != VOID else np.array([0, 1, 0])
    if parts[pi].kind == IRON: c = c+[0, -.004 if hasattr(parts[pi], 'faces_back') else .004, 0]
    vol = np.sum(np.einsum('ij,ij->i', t[:,0]-c, np.cross(t[:,1]-c, t[:,2]-c)))
    if vol < 0: flip.add(pi)
log('tris', T, 'inside-out parts', len(flip), {k: int(sum(1 for t in tpart if parts[t].kind == k)) for k in (0, 1, 2)})
if flip:
    import bmesh
    # turning faces mirrors their UVs too, so mirror those islands back in place
    arr = np.empty(len(me.loops)*2); ul.data.foreach_get('uv', arr); arr = arr.reshape(-1, 2)
    fstart = np.cumsum([0]+[len(f) for f in Fc])
    keyof = {}; n = 0
    for pi, p in enumerate(parts):
        for f in range(len(p.f)): keyof[n] = (pi, p.isl[f]); n += 1
    groups = {}
    for n, k in keyof.items():
        if k[0] in flip: groups.setdefault(k, []).extend(range(fstart[n], fstart[n+1]))
    for g in groups.values(): u = arr[g, 0]; arr[g, 0] = u.min()+u.max()-u
    ul.data.foreach_set('uv', arr.ravel())
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if PI[f.index] in flip]); bm.to_mesh(me); bm.free()
    me.calc_loop_triangles()
    me.loop_triangles.foreach_get('vertices', (x := np.empty(T*3, int))); tri = x.reshape(-1, 3)
    me.loop_triangles.foreach_get('loops', (x := np.empty(T*3, int))); tl = x.reshape(-1, 3)
    me.loop_triangles.foreach_get('polygon_index', (x := np.empty(T, int))); tpart = PIa[x]
me.shade_smooth_by_angle(angle=math.radians(27)) if hasattr(me, 'shade_smooth_by_angle') else me.shade_smooth()
bpy.context.view_layer.objects.active = ob; ob.select_set(True)
md = ob.modifiers.new('wn', 'WEIGHTED_NORMAL'); md.keep_sharp = True; md.weight = 60; bpy.ops.object.modifier_apply(modifier='wn')
uv = np.empty(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
tuv = uv[tl]; ar = (tuv[:,1,0]-tuv[:,0,0])*(tuv[:,2,1]-tuv[:,0,1])-(tuv[:,2,0]-tuv[:,0,0])*(tuv[:,1,1]-tuv[:,0,1])
a3 = .5*np.linalg.norm(np.cross(Vn[tri[:,1]]-Vn[tri[:,0]], Vn[tri[:,2]]-Vn[tri[:,0]]), axis=1)
log('mirrored UV tris', int((ar < -1e-12).sum()), 'of area', float(a3[ar < -1e-12].sum()), 'degenerate tris', int((a3 < 1e-10).sum()))
bb = Vn; log('size m', np.ptp(bb, 0).round(3), 'min', bb.min(0).round(3))

# ---- bake occlusion and edge masks -----------------------------------------------------
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
mat = bpy.data.materials.new('M_MedievalDoor'); mat.use_nodes = True; me.materials.append(mat); nt = mat.node_tree
def bake(kind, res, spp):
    nt.nodes.clear(); o = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission')
    a = nt.nodes.new('ShaderNodeAmbientOcclusion'); a.samples = 8
    a.inside = kind == 'edge'; a.inputs['Distance'].default_value = .006 if kind == 'edge' else .10; a.only_local = False
    nt.links.new(a.outputs['AO'], em.inputs['Color']); nt.links.new(em.outputs[0], o.inputs[0])
    im = bpy.data.images.new(kind, res, res, float_buffer=True, is_data=True); n = nt.nodes.new('ShaderNodeTexImage'); n.image = im; nt.nodes.active = n
    sc.cycles.samples = spp; bpy.ops.object.bake(type='EMIT', margin=6)
    b = np.empty(res*res*4, np.float32); im.pixels.foreach_get(b); return b.reshape(res, res, 4)[..., 0]
SP = 12 if BR < 2048 else 24
cache = f'{OUT}/masks_{BR}.npz'; sig = float(Vn.sum()+uv.sum())
if os.path.exists(cache) and abs(np.load(cache)['sig']-sig) < 1e-6: ao, edge = np.load(cache)['ao'], np.load(cache)['edge']
else:
    ao = bake('ao', BR, SP)
    # the edge mask is baked with the parts pulled apart, so only a part's own corners count
    vp = np.zeros(len(V), int)
    for pi, p in enumerate(parts): vp[off[pi]:off[pi]+len(p.v)] = pi
    co = np.empty(len(V)*3, np.float32); me.vertices.foreach_get('co', co); ex = co.reshape(-1, 3).copy(); ex[:, 1] += vp*.5
    me.vertices.foreach_set('co', ex.ravel()); me.update(); edge = 1-bake('edge', BR, SP)
    me.vertices.foreach_set('co', co); me.update(); np.savez(cache, ao=ao, edge=edge, sig=sig)
ao = ndi.gaussian_filter(ao, .7); edge = np.clip((ndi.gaussian_filter(edge, .6)-.5)*2.2, 0, 1)
if BR != RES: ao = ndi.zoom(ao, RES/BR, order=1); edge = ndi.zoom(edge, RES/BR, order=1)
log('masks', ao.mean(), np.percentile(edge, [50, 90, 99]))

# ---- textures --------------------------------------------------------------------------
tid = np.full((RES, RES), -1, np.int32); P3 = np.zeros((RES, RES, 3), np.float32); L3 = np.zeros_like(P3)
tex.raster(RES, (tuv*RES).reshape(-1, 6), Vn[tri], np.array(LOC, float)[tri], tpart.astype(np.int32), tid, P3, L3, 0)
px = .001; iw, ih = int((P['width']+.1)/px), int(P['height']/px)+20
im = Image.new('L', (iw, ih), 0); dr = ImageDraw.Draw(im)
for g in flat: dr.polygon([((x+.05)/px, z/px) for x, z in g.exterior.coords], fill=255)
m = np.asarray(im, np.float32)/255
near = np.clip(ndi.gaussian_filter(m, 5)*1.6, 0, 1)
rng = np.random.default_rng(P['seed']+1)
col = ndi.gaussian_filter(rng.random((ih, iw)), (60, 1.6)); col = (col-col.mean())/col.std(); col = np.clip(.45+.42*col, 0, 1.4)
st = np.zeros_like(m); run = np.zeros(iw, np.float32)
for r in range(ih-1, -1, -1):              # rust runs downwards from every bit of iron
    run = np.maximum(run*.9915, m[r]); run = ndi.gaussian_filter1d(run, .22); st[r] = run*col[r]
stain = np.clip(ndi.gaussian_filter(st, 1.)*.62, 0, 1)
outl, oidx = [], []
for p in parts:
    if hasattr(p, 'outline'):
        i2 = Image.new('L', (2400, 1000), 0); ImageDraw.Draw(i2).polygon([((x+.15)/.0005, (y+.25)/.0005) for x, y in p.outline.exterior.coords], fill=1)
        oidx.append(len(outl)); outl.append(ndi.distance_transform_edt(np.asarray(i2)).astype(np.float32)*.0005)
    else: oidx.append(-1)
rk = np.random.default_rng(P['seed']+5); knots = np.full((len(parts), 3, 3), 50.); knots[..., 2] = .001; tone = np.ones(len(parts))
for i, p in enumerate(parts):
    if p.kind == WOOD:
        tone[i] = rk.uniform(.62, 1.22) if p.scale == 1 else .35
        for q in range(rk.integers(1, 4) if p.scale == 1 else 0): knots[i, q] = rk.uniform(-.8, .8)*p.hw, rk.uniform(.08, .92)*p.L, rk.uniform(.007, .015)
tile, tw = np.zeros((1, 5, 2, 2), np.float32), 0.
if args.wood_tile:
    n = max(64, int(round(args.tile_width*RES/W)))      # shrink to the texture's own density first, so nothing aliases
    def load(folder, kind):
        f = sorted(x for x in os.listdir(folder) if x.endswith(f'_{kind}.png'))
        if not f: ap.error(f'no *_{kind}.png in {folder}')
        a = np.asarray(Image.open(os.path.join(folder, f[0]))); a = a.astype(np.float32)/(255 if a.dtype == np.uint8 else 65535)
        return a[..., None] if a.ndim == 2 else a[..., :3]
    def shrink(a):       # wrap the edges first so the tile stays seamless
        pad = a.shape[0]//16; m = round(pad*n/a.shape[0]); big = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), 'wrap')
        return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(big[..., k])).resize((n+2*m, n+2*m), Image.LANCZOS))[m:m+n, m:m+n] for k in range(a.shape[-1])])
    tiles = []
    for folder in args.wood_tile:
        lin = load(folder, 'baseColor'); lin = shrink(np.where(lin <= .04045, lin/12.92, ((lin+.055)/1.055)**2.4).astype(np.float32))
        blur = np.stack([ndi.gaussian_filter(k, n*.09, mode='wrap') for k in lin]); mean = lin.mean((1, 2))[:, None, None]
        lin = lin*(mean/blur)**.6*(1+args.tile_tint*(np.array((.125, .085, .054))[:, None, None]/mean-1))     # even out blotches that would show the repeat
        hh = shrink(load(folder, 'height'))[0]; hh = hh-ndi.gaussian_filter(hh, n*.03, mode='wrap'); hh /= hh.std()+1e-6
        rr = shrink(load(folder, 'roughness'))[0]; rr = .5+(rr-rr.mean())/(rr.std()+1e-6)*.12
        tiles.append(np.concatenate([np.clip(lin, .002, 1), np.clip(hh, -4, 4)[None], np.clip(rr, 0, 1)[None]]).astype(np.float32)[:, ::-1])
        log('wood tile', folder, n, 'px, mean colour', mean.ravel().round(3))
    tile = np.stack(tiles); tw = args.tile_width
out = np.zeros((RES, RES, 6), np.float32)
tex.shade(tid, P3, L3, ao.astype(np.float32), edge.astype(np.float32), np.array([p.kind for p in parts]), np.array([p.seed for p in parts], float), np.array([p.hw for p in parts], float),
    np.array([p.L for p in parts], float), tone, knots, near.astype(np.float32), stain.astype(np.float32), x_off, px, np.array(oidx), np.array(outl), .38*RES/W*np.array([p.scale for p in parts]), tile,
    np.array([tw if p.scale == 1 else 0. for p in parts]), out)   # fq: finest grain the texture can hold without rippling; the coarser strips in the gaps skip the tile, which is too fine for them
log('shaded')
mask = tid >= 0; _, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)
# height is in metres and a texel's real size is known, so the slopes are physical
scl = np.array([p.scale for p in parts])[np.where(mask, tid, 0)]; tx = W/RES/scl; h = out[..., 5]
def grad(ax):
    a = np.roll(h, -1, ax); b = np.roll(h, 1, ax); ma = (np.roll(tid, -1, ax) == tid); mb = (np.roll(tid, 1, ax) == tid)
    a = np.where(ma, a, h); b = np.where(mb, b, h); return (a-b)/np.maximum(ma.astype(int)+mb, 1)/tx
gx, gy = np.clip(grad(1), -2.2, 2.2), np.clip(grad(0), -2.2, 2.2)
nz = 1/np.sqrt(gx*gx+gy*gy+1); N = np.stack([-gx*nz, -gy*nz, nz], -1)
def save(a, name):
    a = a[iy, ix]; Image.fromarray((np.clip(a, 0, 1)*255+.5).astype(np.uint8)[::-1]).save(f'{OUT}/{name}.png', compress_level=4)
srgb = lambda c: np.where(c <= .0031308, c*12.92, 1.055*np.clip(c, 1e-6, 1)**(1/2.4)-.055)
save(srgb(out[..., :3]), 'T_MedievalDoor_BaseColor'); save(N*.5+.5, 'T_MedievalDoor_Normal')
save(np.stack([np.clip(ao*1.05, 0, 1), out[..., 3], out[..., 4]], -1), 'T_MedievalDoor_ORM'); log('textures')

# ---- final material, GLB ----------------------------------------------------------------
# put the origin on the centre of the hinge pin, so the knuckles turn in place
pin = P['thickness']/2+P['strap_t']-KNUCKLE_R+.004; Vn[:, 1] += pin; me.vertices.foreach_set('co', Vn.astype(np.float32).ravel()); me.update()
mat.use_backface_culling = True      # a solid door does not need a two-sided material
nt.nodes.clear(); o = nt.nodes.new('ShaderNodeOutputMaterial'); b = nt.nodes.new('ShaderNodeBsdfPrincipled'); nt.links.new(b.outputs[0], o.inputs[0])
def img(n, data):
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f'{OUT}/{n}.png')
    if data: t.image.colorspace_settings.name = 'Non-Color'
    return t
nt.links.new(img('T_MedievalDoor_BaseColor', 0).outputs[0], b.inputs['Base Color'])
nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(img('T_MedievalDoor_Normal', 1).outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], b.inputs['Normal'])
orm = img('T_MedievalDoor_ORM', 1); sp = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(orm.outputs[0], sp.inputs[0])
nt.links.new(sp.outputs[1], b.inputs['Roughness']); nt.links.new(sp.outputs[2], b.inputs['Metallic'])
grp = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree'); grp.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
gn = nt.nodes.new('ShaderNodeGroup'); gn.node_tree = grp; nt.links.new(sp.outputs[0], gn.inputs[0])
bpy.ops.export_scene.gltf(filepath=f'{OUT}/SM_MedievalDoor.glb', export_format='GLB', use_selection=True, export_tangents=False, export_apply=False)
bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/door.blend')
log('glb MB', os.path.getsize(f'{OUT}/SM_MedievalDoor.glb')/1e6)
