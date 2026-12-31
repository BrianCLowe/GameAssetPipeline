"""Medieval plank door, built entirely from code. Metres, Z up, front faces -Y,
origin on the hinge axis at floor level so the door swings correctly in-game."""
import math, numpy as np
from shapely.geometry import Point, Polygon, LineString, box
from shapely.ops import unary_union
from shapely import affinity
import bmesh, bpy

P = dict(
    width=1.10, height=2.20, arch_rise=0.24, thickness=0.048,
    planks=5, gap=0.0045, seed=7,
    batten_z=(0.36, 1.03, 1.66), batten_w=0.15, batten_t=0.036,
    strap_z=(0.36, 1.66), strap_w=0.078, strap_t=0.007, strap_len=0.97,
    handle_z=1.10, ring_r=0.068, nail_r=0.0155,
)
WOOD, IRON, VOID = 0, 1, 2
KNUCKLE_R = .0175

class Part:
    def __init__(s, kind, seed, grain_len=1.0, scale=1.0, half_w=.1):
        s.kind, s.seed, s.L, s.scale, s.hw = kind, seed, grain_len, scale, half_w
        s.v, s.loc, s.f, s.uv, s.isl = [], [], [], [], []   # uv per face corner, metres
    def quad(s, idx, uv, isl): s.f.append(idx); s.uv.append(uv); s.isl.append(isl)

def door_top(x):
    W, H, r = P['width'], P['height'], P['arch_rise']
    if r <= 1e-4: return H
    R = (W*W/4 + r*r)/(2*r)
    return H - R + math.sqrt(max(R*R - (x - W/2)**2, 0))

def sweep(part, rings, locs, to_world, closed=False, caps=True):
    """rings[k] = list of local (across, depth, along). UV: perimeter by length."""
    m, n = len(rings), len(rings[0])
    base = len(part.v)
    for r in rings:
        for p in r: part.v.append(to_world(p))
    for r in locs:
        for p in r: part.loc.append(p)
    A = np.array([[to_world(p) for p in r] for r in rings])
    seg = np.linalg.norm(np.roll(A, -1, 1) - A, axis=2).mean(0)
    u = np.concatenate([[0], np.cumsum(seg)])
    C = A.mean(1); steps = np.linalg.norm(np.roll(C, -1, 0) - C, axis=1)
    vv = np.concatenate([[0], np.cumsum(steps)])
    for k in range(m if closed else m-1):
        for i in range(n):
            j, k2 = (i+1) % n, (k+1) % m
            if closed: v = [vv[k], vv[k], vv[k+1], vv[k+1]]
            else: v = [rings[k][i][2], rings[k][j][2], rings[k2][j][2], rings[k2][i][2]]
            part.quad([base+k*n+i, base+k*n+j, base+k2*n+j, base+k2*n+i],
                      list(zip([u[i], u[i+1], u[i+1], u[i]], v)), 0)
    if caps and not closed:
        for isl, k, order in ((1, 0, range(n-1, -1, -1)), (2, m-1, range(n))):
            part.quad([base+k*n+i for i in order], [rings[k][i][:2] for i in order], isl)

def board(rng, w, t, zlo, zhi, seed, to_world, seg=0.055, chips=0.16, wander=0.0012, rad=0.004):
    """A worn board. zlo/zhi are functions of the across coordinate."""
    pt = Part(WOOD, seed, zhi(0)-zlo(0), half_w=w/2)
    n = max(4, int((zhi(0)-zlo(0))/seg))
    ts = np.linspace(0, 1, n+1); ts[1:-1] += rng.uniform(-.3, .3, n-1)/n
    eb = .009/(zhi(0)-zlo(0)); ts = np.concatenate([[0, eb], ts[1:-1], [1-eb, 1]]); n = len(ts)-1
    rings = []
    cup = rng.uniform(-.0012, .0012)
    for q, tt in enumerate(ts):
        e = [rng.normal(0, wander) for _ in range(2)]
        c = [rad*rng.uniform(.75, 1.4) + (rng.uniform(.003, .011) if rng.random() < chips else 0) for _ in range(2)]
        if q in (0, n): c = [k+.003 for k in c]
        hl, hr, b = -w/2+e[0], w/2+e[1], rad*.9
        s = [(hl, 0.)]
        # front (depth +) is d=+t/2, back is -t/2; go round: left -> back -> right -> front
        s += [(hl, -t/2+b), (hl+b, -t/2), (0, -t/2), (hr-b, -t/2), (hr, -t/2+b), (hr, 0.)]
        cl, cr = c
        s += [(hr, t/2-cr*.8), (hr-cr*.35, t/2-cr*.28), (hr-cr, t/2)]
        s += [(w*.22, t/2+cup*.8), (0, t/2+cup), (-w*.22, t/2+cup*.8)]
        s += [(hl+cl, t/2), (hl+cl*.35, t/2-cl*.28), (hl, t/2-cl*.8)]
        r = []
        for a, d in s:
            z = zlo(a) + tt*(zhi(a)-zlo(a))
            if q in (0, n):   # rounded end grain
                pull = .004 if abs(d) > t*.3 else 0
                z += pull if q == 0 else -pull
            r.append((a, d, z))
        rings.append(r)
    sweep(pt, rings, rings, to_world)
    return pt

def plate(poly, depth, bevel, to_world, seed, segs=2, kind=IRON, scale=1.15):
    """Flat forged plate: outline polygon, extruded towards the viewer with a rounded rim."""
    pt = Part(kind, seed, scale=scale)
    bm = bmesh.new(); edges = []
    for ring in [poly.exterior, *poly.interiors]:
        c = list(ring.coords)[:-1]
        vs = [bm.verts.new((x, y, 0)) for x, y in c]
        edges += [bm.edges.new((vs[i], vs[(i+1) % len(vs)])) for i in range(len(vs))]
    r = bmesh.ops.triangle_fill(bm, edges=edges, use_beauty=True, normal=(0, 0, 1))
    faces = [g for g in r['geom'] if isinstance(g, bmesh.types.BMFace)]
    ext = bmesh.ops.extrude_face_region(bm, geom=faces)
    tops = [g for g in ext['geom'] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=tops, vec=(0, 0, depth))
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(abs(v.co.z) < 1e-9 for v in f.verts)], context='FACES')
    bm.edges.ensure_lookup_table()
    rim = [e for e in bm.edges if all(abs(v.co.z-depth) < 1e-9 for v in e.verts)
           and len(e.link_faces) == 2 and any(any(v.co.z < 1e-9 for v in f.verts) for f in e.link_faces)]
    bmesh.ops.bevel(bm, geom=rim, offset=bevel, offset_type='OFFSET', segments=segs, profile=.5, affect='EDGES', clamp_overlap=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    up = sum(f.normal.z*f.calc_area() for f in bm.faces)
    if up < 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.verts.index_update(); bm.normal_update()
    # UVs: straight-on projection, with the rim laid out flat around it (no stretch, even detail)
    bm.verts.ensure_lookup_table(); UVv = []
    for v in bm.verts:
        n = v.normal.copy() if v.co.z > 1e-6 else sum((f.normal for f in v.link_faces), v.normal*0)
        n = np.array((n.x, n.y)); l = np.linalg.norm(n); drop = max(0, depth-v.co.z)
        UVv.append(np.array((v.co.x, v.co.y))+(n/l*drop if l > 1e-6 and drop > 1e-6 else 0))
        x, y, z = v.co; pt.v.append(to_world((x, y, z))); pt.loc.append((x, z, y))
    for f in bm.faces:
        ix = [v.index for v in f.verts]; pt.quad(ix, [tuple(UVv[i]) for i in ix], 0)
    bm.free()
    return pt

def taper(pts, w0, w1, tip=None):
    pts = np.asarray(pts); n = len(pts); out = []
    ws = np.linspace(w0, w1, n)/2
    if tip: ws[-tip:] = np.linspace(ws[-tip], w1*.95, tip)
    cs = [Point(*p).buffer(w, 12) for p, w in zip(pts, ws)]
    return unary_union([cs[i].union(cs[i+1]).convex_hull for i in range(n-1)])

def scroll(x, y, ang, side, length, turn, w0, w1):
    """Forged curl: heading starts at ang and tightens as it goes, ending in a small eye."""
    n = 44; pts = [(x, y)]; h = ang; ds = length/n
    for i in range(n):
        s = i/n; h += side*turn*(0.35+1.9*s**1.6)/n
        x += math.cos(h)*ds; y += math.sin(h)*ds; pts.append((x, y))
    return taper(pts, w0, w1).union(Point(*pts[-1]).buffer(w1*.95, 12))

def strap_outline():
    L, w = P['strap_len'], P['strap_w']
    x1 = L*.80; e = w*.30
    body = Polygon([(-.012, -w/2), (x1, -e), (x1, e), (-.012, w/2)])
    parts = [body]
    tip = [(x1-.01, -e), (x1+.03, -e*.62), (L-.09, -.012), (L-.062, -.028), (L, 0),
           (L-.062, .028), (L-.09, .012), (x1+.03, e*.62), (x1-.01, e)]
    parts.append(Polygon(tip).buffer(.003).buffer(-.003))
    for sd in (1, -1):
        parts.append(scroll(x1-.045, sd*e*.45, sd*.55, sd, .30, 4.9, .030, .013))
        parts.append(scroll(L*.40, sd*w*.22, sd*.62, sd, .33, 5.0, .032, .013))
    g = unary_union(parts).buffer(.0035).buffer(-.007).buffer(.0035)   # soften crotches
    if g.geom_type != 'Polygon': g = max(g.geoms, key=lambda k: k.area)
    return g.simplify(.00035)

def nail(rng, r, seed, to_world):
    pt = Part(IRON, seed, scale=2.0); n = 9; ph = rng.uniform(0, 6)
    hs = r*rng.uniform(.52, .66)
    prof = [(r*.42, hs*.86), (r*.84, hs*.42), (r, hs*.12), (r*1.0, -.002)]
    pt.v.append(None); ap = (rng.normal(0, r*.05), rng.normal(0, r*.05), hs)
    pt.v[0] = to_world(ap); pt.loc.append((ap[0], ap[2], ap[1])); arc = [0]; a = 0; pr = (0, hs)
    U = [(0, 0)]
    jit = [1+rng.normal(0, .035) for _ in range(n)]
    for q, (rr, h) in enumerate(prof):
        a += math.hypot(rr-pr[0], h-pr[1]); pr = (rr, h)
        for i in range(n):
            t = ph+2*math.pi*i/n; k = jit[i]*(1+(rng.normal(0, .05) if q < 2 else 0))
            p = (rr*k*math.cos(t), rr*k*math.sin(t), h*(1+(rng.normal(0, .06) if q < 2 else 0)))
            pt.v.append(to_world(p)); pt.loc.append((p[0], p[2], p[1])); U.append((a*math.cos(t), a*math.sin(t)))
    for i in range(n):
        j = (i+1) % n; f = [0, 1+i, 1+j]; pt.quad(f, [U[k] for k in f], 0)
        for q in range(len(prof)-1):
            f = [1+q*n+i, 1+(q+1)*n+i, 1+(q+1)*n+j, 1+q*n+j]; pt.quad(f, [U[k] for k in f], 0)
    return pt

def build():
    rng = np.random.default_rng(P['seed']); parts = []
    W, T, g = P['width'], P['thickness'], P['gap']
    x_off = 0.022        # door edge sits this far from the hinge axis
    front = T/2
    def W3(x, d, z): return (x+x_off, -d, z)
    # planks
    ws = 1+rng.uniform(-.17, .17, P['planks']); ws = ws/ws.sum()*(W-g*(P['planks']-1))
    x = 0; seams = []; cent = []
    for i, w in enumerate(ws):
        cx = x+w/2; cent.append((cx, w)); dy = rng.uniform(-.0012, .0012); sd = rng.uniform(0, 100)
        jag = rng.uniform(-.004, .004); s2 = rng.uniform(0, 6)
        parts.append(board(rng, w, T, lambda a, s2=s2, jag=jag: .006+jag*.5+.0035*math.sin(a*38+s2)+.002*math.sin(a*90+s2),
                           lambda a, cx=cx: door_top(min(max(cx+a, 0), W)), sd,
                           lambda p, cx=cx, dy=dy: W3(cx+p[0], p[1]+dy, p[2])))
        x += w+g
        if i < len(ws)-1: seams.append(x-g/2)
    # loose tongues that close the gaps
    for sx in seams:
        pt = Part(WOOD, rng.uniform(0, 100), 2, scale=.45, half_w=1)
        top = min(door_top(sx-.01), door_top(sx+.01))-.006
        for k, d in enumerate((.009, -.009)):
            b = len(pt.v); q = [(-.008, d, .014), (.008, d, .014), (.008, d, top), (-.008, d, top)]
            for p in q: pt.v.append(W3(sx+p[0], p[1], p[2])); pt.loc.append(p)
            o = [0, 1, 2, 3] if k == 0 else [3, 2, 1, 0]
            pt.quad([b+i for i in o], [(q[i][0], q[i][2]) for i in o], k)
        parts.append(pt)
    # ledges and braces on the back
    bt, bw = P['batten_t'], P['batten_w']; bz = P['batten_z']; bd = -(T/2+bt/2-.001)
    for z in bz:
        parts.append(board(rng, bw, bt, lambda a: .05, lambda a: W-.05, rng.uniform(0, 100),
            lambda p, z=z: W3(p[2], bd-p[1], z+p[0]), chips=.1))
    for z0, z1 in zip(bz[:-1], bz[1:]):
        a0, a1 = (.17, z0+bw/2+.002), (W-.17, z1-bw/2-.002)     # rises from the hinge side
        dx, dz = a1[0]-a0[0], a1[1]-a0[1]; L = math.hypot(dx, dz); ux, uz = dx/L, dz/L
        cut = ux/uz; hw = .06
        # ends are cut level so they seat against the ledges
        parts.append(board(rng, 2*hw, bt*.92, lambda a, c=cut: -a*c, lambda a, c=cut, L=L: L-a*c,
            rng.uniform(0, 100), lambda p, a0=a0, ux=ux, uz=uz: W3(a0[0]+ux*p[2]-uz*p[0], bd-p[1], a0[1]+uz*p[2]+ux*p[0]), chips=.1))
    # iron -----------------------------------------------------------------
    flat = []     # (polygon in door space, kind) for stains on the wood
    st = strap_outline().segmentize(.04); t = P['strap_t']
    nails = []
    for zi, z in enumerate(P['strap_z']):
        warp = rng.uniform(0, 6)
        def tw(p, z=z, warp=warp):
            return W3(p[0], front+p[2]-.0005+.0009*math.sin(p[0]*17+warp), z+p[1]+.0012*math.sin(p[0]*9+warp))
        q = plate(st, t, .0022, tw, rng.uniform(0, 100)); q.outline = st; parts.append(q)
        flat.append(affinity.translate(st, 0, z))
        # back of the strap where it leaves the door edge; the rest of its back is hidden by the planks
        # (cut from the strap's own outline and bent the same way, so the edges meet)
        bk = Part(IRON, rng.uniform(0, 100)); bk.faces_back = True
        c = list(st.intersection(box(-.1, -1, .016, 1)).exterior.coords)[:-1]
        for a, h in c: bk.v.append(tw((a, h, 0))); bk.loc.append((a, 0, h))
        bk.quad(list(range(len(c))), c, 0); parts.append(bk)
        # knuckle round the hinge pin
        kn = Part(IRON, rng.uniform(0, 100)); R = KNUCKLE_R; hh = P['strap_w']/2
        prof = [(-hh-.017, .004), (-hh-.016, .0085), (-hh-.012, .0105), (-hh-.004, .0105), (-hh-.0035, .012), (-hh, R-.0025), (-hh+.0025, R), (0, R),
                (hh-.0025, R), (hh, R-.0025), (hh+.0035, .012), (hh+.004, .0105), (hh+.012, .0105), (hh+.016, .0085), (hh+.017, .004)]
        rings = [[(r*math.cos(2*math.pi*i/18), r*math.sin(2*math.pi*i/18), h) for i in range(18)] for h, r in prof]
        sweep(kn, rings, rings, lambda p, z=z: (p[0], -(front+t-R+.004)+p[1], z+p[2])); parts.append(kn)
        for cx, w in cent:
            for s in ((-1, 1) if w > .16 else (0,)):
                nx = min(max(cx+s*w*.27, .085), W-.085)      # keep the bent tip on the ledge
                if nx < P['strap_len']*.93:
                    yy = (.4 if nx < .35 else 0)*(s)*P['strap_w']*.38
                    if st.buffer(-P['nail_r']*.9).contains(Point(nx, yy)): nails.append((nx, z+yy, front+t-.0008, 1.0))
    for cx, w in cent:                                  # middle ledge is held by nails only
        for s in (-1, 1): nails.append((min(max(cx+s*w*.25, .085), W-.085), bz[1]+s*.034+rng.normal(0, .003), front-.0004, 1.12))
    hx, hz = W-cent[-1][1]*.5, P['handle_z']
    # leave out nails that would sit under or behind the ring; the handle's own bolts hold that plank
    nails = [n for n in nails if math.hypot(n[0]-hx, n[1]-hz) > .16]
    sh = 0
    for nx, nz, d, k in nails:
        r = P['nail_r']*k*rng.uniform(.93, 1.07)
        parts.append(nail(rng, r, sh % 10*7.3, lambda p, nx=nx, nz=nz, d=d: W3(nx+p[0], d+p[2], nz+p[1])))
        flat.append(Point(nx, nz).buffer(r)); sh += 1
        # clenched point on the back
        cl = Part(IRON, sh*3.1, scale=1.3); a = rng.uniform(-.5, .5)+math.pi/2*rng.integers(0, 2)
        rr = []
        for l, wd, h in ((0, .0045, .0035), (.012, .004, .0045), (.024, .0028, .003), (.031, .001, .0008)):
            rr.append([(-wd, -.002, l), (-wd*.6, h, l), (wd*.6, h, l), (wd, -.002, l)])
        bk = T/2+(bt-.001)
        sweep(cl, rr, rr, lambda p, a=a, nx=nx, nz=nz: (nx+math.cos(a)*p[2]-math.sin(a)*p[0]+x_off, bk+p[1], nz+math.sin(a)*p[2]+math.cos(a)*p[0]))
        parts.append(cl)
    # handle: cusped plate, boss, eye, twisted ring
    cusp = unary_union([Point(.044*math.cos(a), .044*math.sin(a)).buffer(.0195, 10) for a in np.arange(8)*math.pi/4]+[Point(0, 0).buffer(.05, 20)])
    cusp = cusp.buffer(.002).buffer(-.004).buffer(.002).simplify(.0003)
    q = plate(cusp, .0045, .0016, lambda p: W3(hx+p[0], front+p[2]-.0004, hz+p[1]), 11.3); q.outline = cusp; parts.append(q)
    flat.append(affinity.translate(cusp, hx, hz))
    for a in np.arange(4)*math.pi/2+math.pi/4:
        nx, nz = hx+.045*math.cos(a), hz+.045*math.sin(a)
        parts.append(nail(rng, .0085, 5+a, lambda p, nx=nx, nz=nz: W3(nx+p[0], front+.0037+p[2], nz+p[1])))
    bo = Part(IRON, 21., scale=1.4); f0 = front+.0035
    pr = [(0, .0245), (.0025, .0245), (.0045, .0225), (.006, .021), (.0105, .0185), (.0145, .013), (.0165, .006)]
    rings = [[(r*math.cos(2*math.pi*i/24), r*math.sin(2*math.pi*i/24), h) for i in range(24)] for h, r in pr]
    sweep(bo, rings, rings, lambda p: W3(hx+p[0], f0+p[2], hz+p[1])); parts.append(bo)
    ey = Part(IRON, 23., scale=1.4); er = .0105; rings = []
    for k in range(15):
        t0 = math.pi*(-.08+1.16*k/14)
        rings.append([(.0042*math.cos(2*math.pi*i/10), er+.0042*math.sin(2*math.pi*i/10), t0) for i in range(10)])
    ed = f0+.0135
    ll = [[(p[0], p[1], p[2]*er) for p in r] for r in rings]
    def eye(p): return W3(hx+p[0], ed+p[1]*math.sin(p[2]/er), hz+p[1]*math.cos(p[2]/er))
    sweep(ey, ll, ll, eye); parts.append(ey)
    rg = Part(IRON, 25., scale=1.4); RR = P['ring_r']; N, M = 88, 12; rings = []
    for k in range(N):
        t0 = 2*math.pi*k/N; low = (1-math.cos(t0))/2      # t0=0 at the top, inside the eye
        r0 = .0056+.0030*low**.7; tws = min(1, max(0, (low-.28)*5))
        col = 1.28 if abs(abs(math.pi-t0)-(math.pi-1.02)) < .05 else 1
        rings.append([(r0*col*(1+.17*tws*math.cos(4*(2*math.pi*i/M)))*math.cos(2*math.pi*i/M+(t0-math.pi)*6),
                       r0*col*(1+.17*tws*math.cos(4*(2*math.pi*i/M)))*math.sin(2*math.pi*i/M+(t0-math.pi)*6), t0) for i in range(M)])
    td = ed+er-.0095; tilt = math.asin((td-(front+.0095))/(2*RR))
    def ring(p):
        rad = RR+p[0]; y = rad*math.cos(p[2])-RR; dx = rad*math.sin(p[2])
        d = p[1]+0; yy = y*math.cos(tilt)-d*math.sin(tilt); dd = y*math.sin(tilt)+d*math.cos(tilt)
        return W3(hx+dx, td+dd, hz+yy+.0005)
    sweep(rg, rings, [[(p[0], p[1], p[2]*RR) for p in r] for r in rings], ring, closed=True); parts.append(rg)
    # keyhole plate
    kz = hz-.235
    sh_ = Polygon([(-.027, .045), (0, .052), (.027, .045), (.031, .012), (.022, -.028), (0, -.060), (-.022, -.028), (-.031, .012)]).buffer(.004, 6).buffer(-.002)
    hole = Point(0, .010).buffer(.0072, 10).union(Polygon([(-.0032, .01), (.0032, .01), (.0052, -.021), (-.0052, -.021)]))
    q = plate(sh_.difference(hole).simplify(.0002), .004, .0013, lambda p: W3(hx+p[0], front+p[2]-.0004, kz+p[1]), 31.); q.outline = sh_; parts.append(q)
    flat.append(affinity.translate(sh_, hx, kz))
    v = Part(VOID, 0, scale=.4); 
    for p in ((-.013, -.026), (.013, -.026), (.013, .022), (-.013, .022)): v.v.append(W3(hx+p[0], front+.0012, kz+p[1])); v.loc.append((p[0], 0, p[1]))
    v.quad([0, 1, 2, 3], [(-.013, -.026), (.013, -.026), (.013, .022), (-.013, .022)], 0); parts.append(v)
    for nx, nz in ((-.019, .038), (.019, .038), (0, -.043)):
        parts.append(nail(rng, .0062, 3+nx*50, lambda p, nx=nx, nz=nz: W3(hx+nx+p[0], front+.0032+p[2], kz+nz+p[1])))
    return parts, flat, x_off
