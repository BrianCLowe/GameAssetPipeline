"""Everything on the car: body panels, glass, lamps, grille, scoop, spoiler, wheels, cabin and the gold."""
import numpy as np, shapely, shapely.geometry as sg, shapely.ops as so
from shapely.affinity import scale as sscale
from mesh import *; from shape import *; from shape import L as LEN; from ornament import *
ease = lambda t: (t := np.clip(t, 0, 1))*t*(3-2*t)

def unrolled(s, A, D, vr, step):
    m = (s.v >= vr[0]) & (s.v <= vr[1]); U, W = np.meshgrid(s.u[::step], s.v[m][::step], indexing='ij'); return LinearNDInterpolator(np.stack([A[::step][:, m][:, ::step].ravel(), D[::step][:, m][:, ::step].ravel()], 1), np.stack([U.ravel(), W.ravel()], 1))
class Car:
    def __init__(c):
        c.S = Scene(); b = body(); c.half = b                       # half y<0, v from the centre line down
        G = np.concatenate([b.G[:, :0:-1]*[1, -1, 1], b.G], 1); v = np.r_[-b.v[:0:-1], b.v]; c.B = Surface(b.u, v, G, True); c.vm = v[-1]
        iR = [int(np.argmin(np.abs(b.G[k, :, 1]+yR(b.u[k])))) for k in range(0, len(b.u), 20)]; c.vR = lambda u: np.interp(u, b.u[::20], b.v[iR])
        c._side = b.invert((0, 2), (.48, 9), 4); c._top = c.B.invert((0, 1), (-.92, .92), 5)
        # the same views unrolled: where the body turns away from the viewer, distance along the skin takes over, so nothing smears
        g = b.G; dz = -np.diff(g[..., 2], axis=1); dv = np.diff(b.v)[None]; k0 = int(np.searchsorted(b.v, 1.0)); st = np.where(np.arange(len(b.v)-1) < k0, np.maximum(dz, .8*dv), dz); zz = np.zeros(g.shape[:2]); zz[:, :-1] = np.cumsum(st[:, ::-1], 1)[:, ::-1]; zz += g[:, k0, 2][:, None]-zz[:, k0][:, None]
        c._gside = unrolled(b, g[..., 0], zz, (.25, 9), 4); g = c.B.G; m0 = len(b.v)-1; dy = -np.diff(g[..., 1], axis=1); yy = np.zeros(g.shape[:2]); yy[:, 1:] = np.cumsum(np.maximum(dy, .8*np.diff(c.B.v)[None]), 1); yy -= yy[:, m0][:, None]; c._gtop = unrolled(c.B, g[..., 0], -yy, (-1.0, 1.0), 5)
        c.sill = lambda x: np.interp(x, b.G[:, -1, 0], b.G[:, -1, 2])
    # ---- flat views to surface coordinates
    def side(c, p):
        p = np.array(p, float); p[:, 1] = np.maximum(p[:, 1], c.sill(p[:, 0])+.0008); r = c._side(p); bad = np.isnan(r[:, 0])
        if bad.any(): g = c._side.points; r[bad] = c._side.values[np.argmin(((p[bad][:, None]-g[None, ::3])**2).sum(-1), 1)*3]
        return r
    def top(c, p):
        p = np.array(p, float); r = c._top(p); bad = np.isnan(r[:, 0])
        if bad.any(): g = c._top.points; r[bad] = c._top.values[np.argmin(((p[bad][:, None]-g[None, ::3])**2).sum(-1), 1)*3]
        return r
    def _look(c, f, p):
        r = f(p); bad = np.isnan(r[:, 0])
        if bad.any(): g = f.points; r[bad] = f.values[np.argmin(((p[bad][:, None]-g[None, ::3])**2).sum(-1), 1)*3]
        return r
    def gside(c, p): return c._look(c._gside, np.array(p, float))
    def gtop(c, p): return c._look(c._gtop, np.array(p, float))
    def gold(c, flat, view, lift=0., mirror=True, k=1., mat='gold', obj='Ornament'):
        """Lay flat ornament on the body. view: side or top, or a function from flat points to (position, normal)."""
        P, F, C = flat.get()
        if callable(view): X, N = view(P[:, :2])
        else: uv = getattr(c, view)(P[:, :2]); X, N = c.B.at(uv), c.B.at(uv, 'N')
        V = X+N*(P[:, 2:]*k+lift); n = vertex_normals(V, F); f = np.sum(n*N, 1).mean()
        if f < 0: F = F[:, ::-1]; n = -n
        c.S.add(obj, mat, V, F, n, np.stack([(P[:, 0]+P[:, 1]*.37)*3, .04+.92*C], 1), mirror)
    def plate(c, obj, mat, V, F, deg=32, mirror=False, uvs=None, cav=.72):
        V, F, N = split_hard(V, F, deg); c.S.add(obj, mat, V, F, N, np.stack([(V[:, 0]+V[:, 1]*.6+V[:, 2]*.3)*3, np.full(len(V), cav)], 1) if uvs is None else uvs(V), mirror)
    def rail(c, P, r, mat='gold', obj='Trim', closed=False, mirror=True, n=8):
        V, F = tube(P, r, n, closed); c.S.add(obj, mat, V, F, None, np.stack([V[:, 0]*3+V[:, 1]*2, np.full(len(V), .8)], 1), mirror)

def panels(c):
    B, S = c.B, c.S; Poly = sg.Polygon; vm = c.vm; side, top = c.side, c.top; flip = lambda a: a*[1, -1]
    dense = lambda p, closed=False: resample(np.vstack([p, p[:1]]) if closed else np.asarray(p, float), 120)
    both = lambda uv: [Poly(uv), Poly(flip(uv))]
    # glass, drawn in the side and top views
    px = lambda q: np.array([((a-25)*.002917, (478-b)*.002917) for a, b in q])
    door_w = rounded(px([(612, 168), (722, 62), (742, 54), (957, 62), (967, 168)]), [.012, .10, .05, .012, .012]); quart = rounded(px([(979, 165), (970, 62), (1030, 72), (1118, 128), (1062, 152)]), [.012, .012, .10, .045, .06])
    wind = rounded([(1.50, 0), (1.515, .30), (1.66, .665), (2.045, .535), (2.02, .25), (2.01, 0)], [0, .3, .035, .05, .3, 0], 8); wind = np.vstack([wind[8:-8], flip(wind[8:-8])[::-1]])
    rear = rounded([(3.42, -.47), (3.42, .47), (4.02, .515), (4.02, -.515)], [.06, .06, .06, .06])
    W = dict(door=c.gside(dense(door_w, 1)), quart=c.gside(dense(quart, 1)), wind=top(dense(wind, 1)), rear=top(dense(rear, 1))); c.W = W
    holes = []
    for k, uv in W.items():
        P = Poly(uv).buffer(0); ps = [P, Poly(flip(uv)).buffer(0)] if k in ('door', 'quart') else [P]; holes += ps
        for i, p in enumerate(ps):
            V, F, N, q = B.panel(p.buffer(.004), (.04, .04), 0, .007); X = V
            g = np.stack([X[:, 0], X[:, 2]], 1) if k in ('door', 'quart') else np.stack([X[:, 0], X[:, 1]], 1); lo = g.min(0); S.add('Glass', 'glass_'+('side' if k in ('door', 'quart') else k), V, F, N, (g-lo)/(g.max(0)-lo) if k in ('wind', 'rear') else (g-[1.7, .85])/[1.55, .4])
            e = np.array(p.buffer(.004).exterior.coords)[:-1]; e = resample(np.vstack([e, e[:1]]), 150)[:-1]; c.rail(B.at(e)+B.at(e, 'N')*.001, .0055, closed=True, mirror=False)
    arches = []
    for cx, cz, r in ARCH:
        t = np.linspace(-.9, np.pi+.9, 90); a = np.stack([cx+r*np.cos(t), cz+r*np.sin(t)], 1); a = a[a[:, 1] > c.sill(a[:, 0])-.0]; uv = side(a); uv = np.vstack([[uv[0, 0], vm+.02], uv, [uv[-1, 0], vm+.02]]); arches += both(uv)
        # wheel well
        e = B.at(uv[1:-1]); q = np.stack([e+B.at(uv[1:-1], 'N')*.0015*[0, 1, 0], e*[1, 0, 1]+[0, -.42, 0]], 1); n = len(e); V = q.reshape(-1, 3); F = grid_faces(n, 2); N = vertex_normals(V, F); ctr = np.array([cx, 0, cz])
        if np.sum((ctr-V)*N) < 0: F, N = F[:, ::-1], -N
        S.add('Body', 'black', V, F, N, None, True); m = len(e); S.add('Body', 'black', np.vstack([e*[1, 0, 1]+[0, -.42, 0], [[cx, -.42, .2]]]), np.array([[i, i+1, m] for i in range(m-1)]), np.tile([0, -1., 0], (m+1, 1)), None, True)
    # shut lines
    g = .0021; ln = lambda p: sg.LineString(p).buffer(g, cap_style=2); hoodh = [(.035, .0), (.045, .35), (.10, .615), (.8, .635), (1.38, .655), (1.455, .60), (1.40, .3), (1.385, 0)]
    hp = rounded(hoodh, [0, .3, .05, .5, .03, .05, .3, 0]); hp = hp[8:-8]; hood = top(dense(np.vstack([hp, flip(hp)[::-1]]), 1)); trunk = top(dense(rounded([(4.10, -.53), (4.10, .53), (4.9, .56), (4.9, -.56)], .05)[:], 1))
    trunk = Poly(top(dense(rounded([(4.10, -.53), (4.10, .53), (4.56, .56), (4.56, -.56)], .05), 1))).buffer(0)
    dfront = px([(596, 172), (574, 200), (569, 260), (569, 385), (580, 399)]); dr = px([(974, 170), (987, 190), (995, 245), (985, 345), (962, 385), (940, 399)])
    dline = np.vstack([spline(dfront, 50), spline(dr[::-1], 50)]); V1 = [dline, px([(600, 171), (976, 169)]), px([(1566, 168), (1566, 352)]), px([(83, 225), (78, 300), (86, 372)])]
    bands = [Poly(hood).buffer(g).difference(Poly(hood).buffer(-g)), trunk.buffer(g).difference(trunk.buffer(-g))]
    for l in V1: u = side(resample(l, 90)); bands += [ln(u), ln(flip(u))]
    # the dark intake in front of the rear wheel
    vent = Poly(side(dense(rounded(px([(1000, 250), (1030, 248), (1006, 354), (984, 352)]), .008), 1))); vents = [vent, Poly(flip(np.array(vent.exterior.coords)))]
    D = sg.box(0.0005, -vm, LEN-.0005, vm).difference(so.unary_union([h.buffer(.0) for h in holes+arches+bands+vents])); pcs = [p for p in D.geoms if p.area > 2e-3]
    for p in pcs:
        V, F, N, uv = B.panel(p.simplify(.0002), (.034, .034), .016); c.paint(V, F, N, uv)
    for p in vents:
        V, F, N, uv = B.panel(p, (.02, .02), 0, .045); S.add('Body', 'black', V, F, N)
    # dark shell behind the shut lines
    dk = D.buffer(.01).difference(so.unary_union(holes+arches)); 
    for p in getattr(dk, 'geoms', [dk]):
        if p.area > 1e-2: V, F, N, uv = B.panel(p.simplify(.003), (.08, .08), 0, .0165); S.add('Body', 'black', V, F, N); k = np.all((uv[F][:, :, 0] > 1.45) & (uv[F][:, :, 0] < 4.2), 1); S.add('Cabin', 'black', V-N*.004, F[k][:, ::-1], -N)      # the second copy faces inwards: headliner and door backs
    for s in (1, -1):    # louvres of the intake
        for z in np.linspace(.40, .64, 7): v, f = box((2.80+(z-.4)*.13, s*.86, z), (.07, .05, .006)); c.plate('Body', 'gold', v, f)
def paint(c, V, F, N, uv, obj='Body', view=None, mirror=False):
    """Give painted triangles their place on the paint sheet: side view or top view."""
    if view: S = [(np.ones(len(F), bool), view)]
    else: tp = np.abs(uv[F][:, :, 1]).mean(1) < c.vR(uv[F][:, :, 0].mean(1))+.015; tp |= V[F][:, :, 2].max(1) > 1.03; S = [(tp, 'top'), (~tp, 'side')]      # the side row of the sheet ends just above 1.03 m
    for m, k in S:
        if m.any(): idx, inv = np.unique(F[m], return_inverse=True); X = V[idx]; c.S.add(obj, 'paint', X, inv.reshape(-1, 3), N[idx], sheet(X, k), mirror)
SHEET = 4.76; ROW = dict(side=(.0, 1.05), top=(1.06, 2.00), front=(3.07, .96), rear=(3.07, .96))       # where each view starts on the sheet (metres) and its height
def sheet(X, k):
    if k == 'side': a, b = X[:, 0]+.07, X[:, 2]-.0+ROW[k][0]
    elif k == 'top': a, b = X[:, 0]+.07, X[:, 1]+1.0+ROW[k][0]
    else: a, b = X[:, 1]+(1.02 if k == 'front' else 3.2), X[:, 2]+ROW[k][0]
    if k in ('side', 'top'): e = SHEET-.004; a = np.where(a > e, 2*e-a, a)      # a car longer than the sheet: fold back at its end instead of starting over at the nose
    return np.stack([a/SHEET, b/SHEET], 1)
Car.paint = paint

def ends(c):
    """Nose and tail faces, with the lamp openings, the grille opening and the lower skirts."""
    S = c.S; Poly = sg.Polygon; yg, zg = np.linspace(-.9, .9, 361), np.linspace(.1, 1., 241); Y, Z = np.meshgrid(yg, zg, indexing='ij')
    def face(iu, zbot, fx, flip):
        e = c.B.G[iu]; e = e[np.r_[0:len(e):4, len(e)-1]]; P = np.vstack([e[:, 1:], [[e[-1, 1], zbot], [e[0, 1], zbot]]]); ye = np.interp(Z, e[len(e)//2:, 2][::-1], np.abs(e[len(e)//2:, 1])[::-1]); k = 1-np.clip(np.abs(Y)/ye, 0, 1)**10
        X = fx(Y, Z, k); return Surface(yg, zg, np.stack([X, Y, Z], -1), flip), Poly(P).buffer(0)
    fN = lambda y, z, k: bow0(y)+.020-k*(.050*ease((.475-z)/.035)-.10*ease((.40-z)/.22)**1.5*1.0)+.02*ease((z-.47)/.2)*k
    nose, Pn = face(0, .235, fN, True); tail, Pt = face(-1, .31, lambda y, z, k: LEN+bow1(y)-.015+k*(.055*ease((.625-z)/.03)-.10*ease((.53-z)/.22)**1.4), False); c.nose, c.tail = nose, tail
    sym = lambda p: [Poly(p), Poly(np.asarray(p)*[-1, 1])]
    lamp = rounded([(.455, .655), (.800, .645), (.815, .60), (.790, .485), (.475, .478), (.445, .56)], [.03, .03, .03, .035, .03, .03]); grille = rounded([(-.40, .662), (.40, .662), (.475, .52), (.37, .335), (-.37, .335), (-.475, .52)], .025)
    fog = .057*np.stack([np.cos(t := np.linspace(0, 2*np.pi, 40, endpoint=False)), np.sin(t)], 1)+[.655, .375]
    O = so.unary_union(sym(lamp)+[Poly(grille)]+sym(fog))
    for p in [Pn.buffer(.005).difference(O)]: V, F, N, uv = nose.panel(p, (.03, .03), .05, edge=.004); c.paint(V, F, N, uv, view='front')
    V, F, N, uv = nose.panel(Pn.buffer(-.012), (.08, .08), 0, .075); S.add('Body', 'black', V, F, N)
    on = lambda sf: (lambda p: (sf.at(p), sf.at(p, 'N')))
    for p, r in ((lamp, .005), (lamp*[-1, 1], .005), (grille, .010), (fog, .006), (fog*[-1, 1], .006)): q = resample(np.vstack([p, p[:1]]), 160)[:-1]; X, N = on(nose)(q); c.rail(X+N*.001, r, closed=True, mirror=False)
    # round lamps
    def round_lamp(x, y, z, r, mat, d=(-1, 0, 0), ring='gold', obj='Lights', dep=.03):
        sx = d[0]; V, F = lathe([(r*1.14, .05), (r*1.14, -.010), (r*1.09, -.016), (r*1.01, -.010), (r*.99, .004), (r*.99, .05)], 48, (0, 0, 0), 'x'); V = V*[-sx, 1, 1]; i = F[48*2]; F = F if np.cross(V[i[2]]-V[i[0]], V[i[3]]-V[i[1]])[0]*sx > 0 else F[:, ::-1]; V, F, N = split_hard(V+[x, y, z], F, 40); S.add(obj, ring, V, F, N, np.stack([V[:, 1]*3, np.full(len(V), .8)], 1))
        q = np.linspace(0, 1, 12); V, F = lathe(np.stack([np.maximum(q, .001)*r, -.016*np.sqrt(1-.93*q**2)+.004], 1), 48, (0, 0, 0), 'x'); uv = .5+.5*V[:, [1, 2]]/r; V = V*[-sx, 1, 1]+[x, y, z]; N = vertex_normals(V, F); F = F if (N[:, 0]*sx).mean() > 0 else F[:, ::-1]; S.add(obj, mat, V, F, None, uv)
    for s in (1, -1):
        for y in (.548, .706): X, _ = on(nose)(np.array([[s*y, .562]])); round_lamp(X[0, 0]+.022, s*y, .562, .070, 'lamp_head', ring='chrome')
        X, _ = on(nose)(np.array([[s*.655, .375]])); round_lamp(X[0, 0]+.010, s*.655, .375, .044, 'lamp_fog', ring='chrome')
    # grille: gold filigree over a dark mesh, with a lit fleur-de-lis
    fl = Flat(); G = sg.Polygon(grille).buffer(-.012)
    w, h = .0062, .010
    half = Flat(); rng = np.random.default_rng(11); HG = sg.Polygon(grille).buffer(-.008).intersection(sg.box(.0, 0, 1, 1)).difference(sg.Point(0, .535).buffer(.082)); cs = []
    for r, tries in ((.072, 900), (.058, 900), (.046, 1200), (.036, 1500), (.027, 2000), (.019, 2500), (.013, 2500)):      # pack volutes, big ones first
        rm = HG.buffer(-r); 
        if rm.is_empty: continue
        q = np.column_stack([rng.uniform(0, .48, tries), rng.uniform(.33, .67, tries)]); q = q[shapely.contains_xy(rm, q[:, 0], q[:, 1])]
        if r > .05: q = q[np.argsort(q[:, 0]*.2+rng.uniform(0, .1, len(q)))]
        for p in q:
            if all(np.hypot(*(p-o[0])) > (r+o[1])*.96 for o in cs): cs.append((p, r))
    for i, (p, r) in enumerate(cs):
        near = min((o for o in cs if o[1] > r or o is cs[0]), key=lambda o: np.hypot(*(p-o[0]))-o[1], default=None); d = p-np.array([0, .33]) if near is None or near[0] is p else p-near[0]; a0 = np.arctan2(-d[1], -d[0]); sg_ = 1 if i % 2 else -1
        tt = np.linspace(0, 1, max(26, int(r*1100))); tu = 1.9 if r > .03 else 1.3; rr_ = r*(1-.80*tt**.85); aa = a0+sg_*2*np.pi*tu*tt; Q = p+np.stack([rr_*np.cos(aa), rr_*np.sin(aa)], 1); ww = w*(.62+.5*r/.07)
        T0 = unit(Q[0]-Q[1]); e = Q[0]+np.stack([T0*x*r*.9+unit(Q[0]-p)*x*x*r*.5 for x in np.linspace(1, .1, 8)]); Q = np.vstack([e, Q]); stem(half, Q, ww, ww*.62, h, m=7); dome(half, Q[-1], ww*1.7, h*1.1, 10, 5)
        if r > .03:
            for f_ in (.16, .34, .55): j = int(f_*len(Q)); T = unit(Q[j+1]-Q[j]); aa = np.arctan2(T[1], T[0]); leaf(half, clothoid(Q[j], aa-sg_*.5, r*.95, sg_*3, sg_*14, 1, 20), r*.17, h*.95, 4, m=7)
    P, F, C = half.get(); ctr = P[F].mean(1); F = F[shapely.contains_xy(G, ctr[:, 0], ctr[:, 1]) & ~shapely.contains_xy(sg.Point(0, .535).buffer(.088), ctr[:, 0], ctr[:, 1]) & (ctr[:, 0] > .001)]; H = Flat(); H.add(P, F, C); H.add(P*[-1, 1, 1], F[:, ::-1], C)
    face_ = Surface(yg, zg, np.stack([bow0(Y)*.6+.030, Y, Z], -1), True); c.gold(H, on(face_), 0, False)   # the grille is flat; the bumper below it is not
    t = np.linspace(0, 1, 30)
    X, N = on(face_)(np.array([[0, .335], [0, .43]])); c.rail(X, .007, mirror=False)
    # fleur-de-lis as a lit outline
    k = .135; cen = np.array([0, .535]); mid = np.array([(0, .62), (.07, .40), (.115, .24), (.085, .06), (.045, -.10), (.0, -.10)]); mid = np.vstack([mid, mid[::-1][1:]*[-1, 1]])
    wing = np.array([(.06, -.10), (.11, .05), (.19, .21), (.32, .27), (.43, .18), (.44, .02), (.36, -.07), (.31, -.01), (.33, .07), (.27, .10), (.20, .0), (.15, -.10)]); foot = np.array([(0, -.20), (.055, -.20), (.10, -.33), (.045, -.40), (0, -.56)]); foot = np.vstack([foot, foot[::-1][1:]*[-1, 1]]); bar = rounded([(-.24, -.11), (.24, -.11), (.24, -.19), (-.24, -.19)], .03)
    for sh in (spline(mid[:-1], 70, True), spline(wing, 70, True), spline(wing*[-1, 1], 70, True), spline(foot[:-1], 60, True), bar):
        X, N = on(face_)(sh*k*1.25+cen); c.rail(X+N*.024, .0042, 'glow_ice', 'Lights', True, False, 8); p = Poly(sh*k*1.25+cen).buffer(0)
        for pp in getattr(p, 'geoms', [p]): V, F, N, uv = face_.panel(pp, (.01, .01), 0, -.020); S.add('Lights', 'glow_deep', V, F, N)
    p = sg.Point(0, .53).buffer(.11); V, F, N, uv = face_.panel(sscale(p, .82, 1.0), (.02, .02), 0, -.008); S.add('Lights', 'black', V, F, N)
    # lower skirt: swept round the nose
    half = spline([(.40, -.895), (.20, -.905), (.07, -.885), (.005, -.80), (-.035, -.55), (-.055, -.25), (-.06, 0)], 70); path = np.vstack([half, half[-2::-1]*[1, -1]]); n = len(path); T = unit(np.gradient(path, axis=0)); O = np.stack([T[:, 1], -T[:, 0]], 1)*-1
    O = O if O[n//2, 0] < 0 else -O; fr = ease((.9-np.abs(path[:, 1]))/.12); prof = np.array([(-.075, .300), (-.055, .285), (-.045, .25), (-.035, .21), (-.018, .165), (.004, .130), (.014, .118), (.014, .104), (.004, .098), (-.20, .098)]); tt = np.linspace(0, 1, len(prof))
    pr = np.repeat(prof[None], n, 0); pr[:, 1:7, 0] *= .25+.75*fr[:, None]; pr[:, 0, 0] = -.085; pr[:, 0, 1] += .05*(1-fr); pr[:, 1, 1] += .03*(1-fr)
    V = np.concatenate([path[:, None]+O[:, None]*pr[:, :, :1], pr[:, :, 1:]], -1).reshape(-1, 3); F = grid_faces(n, len(prof)); N = vertex_normals(V, F)
    if (N[len(prof)*(n//2)+3, 0]) > 0: F = F[:, ::-1]
    V, F, N = split_hard(V, F, 38); c.S.add('Body', 'paint', V, np.vstack([F[:, :3], F[:, [0, 2, 3]]]), N, sheet(V, 'front')); c.skirt = (path, O, fr)
    def sk(p):   # ornament space on the skirt: a = y, b = z
        i = np.interp(p[:, 0], path[:, 1], np.arange(n)) if path[-1, 1] > path[0, 1] else np.interp(-p[:, 0], -path[:, 1], np.arange(n)); ip = lambda A: np.stack([np.interp(i, np.arange(n), A[:, q]) for q in range(A.shape[1])], 1)
        q, o = ip(path), ip(O); d = np.interp(p[:, 1], prof[:7, 1][::-1], prof[:7, 0][::-1]); sl = .75; return np.stack([q[:, 0]+o[:, 0]*d, q[:, 1]+o[:, 1]*d, p[:, 1]], 1), unit(np.stack([o[:, 0]*.85, o[:, 1]*.85, np.full(len(p), .5)], 1))
    f = Flat(); f.merge(palmette(.062, .012, 9), (0, .175), np.pi/2); f.merge(palmette(.05, .010, 7), (0, .175), -np.pi/2)
    for s in (1, -1): g = Flat(); rinceau(g, [(.07, .165), (.14, .195), (.24, .165)], .0065, .008, end=1, curl=.030, leaves=5, size=.032, seed=5); rinceau(g, [(.66, .19), (.56, .175), (.46, .20), (.38, .185)], .0075, .009, end=1, curl=.030, leaves=6, size=.034, seed=7); P, F, C = g.get(); f.add(P*[s, 1, 1], F if s > 0 else F[:, ::-1], C)
    c.gold(f, sk, 0, False)
    low = np.stack([path[:, 0]+O[:, 0]*.014, path[:, 1]+O[:, 1]*.014, np.full(n, .111)], 1); c.rail(np.vstack([[[.42, -.90, .36]], [[.40, -.905, .22]], low, [[.40, .905, .22]], [[.42, .90, .36]]]), .0095, mirror=False)
    # engraved gold side plates in front of the front wheels and behind the rear ones
    for pts, seed in (([(.02, .125), (.455, .125), (.455, .375), (.30, .335), (.16, .20)], 1),):
        sp = rounded(pts, .012); sp = Poly(sp); ps = np.array(sp.exterior.coords)[:-1]; ya = lambda x: -np.interp(x, [0, .07, .2, .46], [.86, .893, .912, .925]); X = np.column_stack([ps[:, 0], ya(ps[:, 0]), ps[:, 1]])
        tri = so.triangulate(sp.buffer(0)); 
        sf = Surface(np.linspace(-.02, .5, 60), np.linspace(.08, .42, 40), np.stack([(a := np.meshgrid(np.linspace(-.02, .5, 60), np.linspace(.08, .42, 40), indexing='ij'))[0], ya(a[0]), a[1]], -1), False); V, F, N, uv = sf.panel(sp, (.03, .03), .03, edge=.003); N2 = N if N[:, 1].mean() < 0 else -N
        S.add('Trim', 'plate', V, F if N[:, 1].mean() < 0 else F[:, ::-1], N2, V[:, [0, 2]]*4, True); vw = lambda p: (sf.at(p), np.tile([0, -1., 0], (len(p), 1)))
        f = Flat(); rinceau(f, [(.10, .165), (.19, .180), (.29, .21), (.35, .26)], .010, .010, end=1, curl=.045, leaves=5, size=.046, seed=3); leaf(f, clothoid((.43, .15), 2.6, .2, -3, -12), .03, .009, 6); leaf(f, clothoid((.44, .17), 1.7, .16, 2, 6), .022, .009, 6); c.gold(f, vw, .0); c.rail(np.column_stack([resample(np.vstack([ps, ps[:1]]), 90)[:-1, 0], ya(resample(np.vstack([ps, ps[:1]]), 90)[:-1, 0])-.001, resample(np.vstack([ps, ps[:1]]), 90)[:-1, 1]]), .0055, closed=True)
    # ---- tail
    t3 = rounded([(.325, .792), (.752, .785), (.768, .70), (.745, .638), (.325, .638), (.300, .715)], [.055, .03, .03, .055, .055, .03]); pan = rounded([(-.275, .775), (.275, .775), (.275, .655), (-.275, .655)], .012); plate = rounded([(-.165, .565), (.165, .565), (.15, .415), (-.15, .415)], .012)
    Ot = so.unary_union(sym(t3)+[Poly(pan), Poly(plate)]); V, F, N, uv = tail.panel(Pt.buffer(.005).difference(Ot), (.03, .03), .04, edge=.004); c.paint(V, F, N, uv, view='rear')
    V, F, N, uv = tail.panel(Pt.buffer(-.01), (.08, .08), 0, .05); S.add('Body', 'black', V, F, N)
    V, F, N, uv = tail.panel(Poly(pan), (.03, .03), 0, .012); S.add('Body', 'tailpanel', V, F, N, np.column_stack([(V[:, 1]+.275)/.55, (V[:, 2]-.655)/.12])); V, F, N, uv = tail.panel(Poly(plate), (.03, .03), 0, .02); S.add('Lights', 'screen', V, F, N, np.column_stack([(V[:, 1]+.165)/.33, (V[:, 2]-.415)/.15]))
    for p, r in ((t3, .0055), (t3*[-1, 1], .0055), (plate, .006), (pan, .003)): q = resample(np.vstack([p, p[:1]]), 140)[:-1]; X, N = on(tail)(q); c.rail(X+N*.001, r, 'gold' if r != .006 else 'darkmetal', closed=True, mirror=False)
    for s in (1, -1):
        for y in (.388, .530, .672): X, _ = on(tail)(np.array([[s*y, .714]])); round_lamp(X[0, 0]-.002, s*y, .714, .0625, 'lamp_tail', (1, 0, 0), 'darkmetal')
    f = Flat(); f.merge(palmette(.045, .010, 9, curls=True), (0, .715), np.pi/2); f.merge(palmette(.038, .009, 7, curls=False), (0, .712), -np.pi/2); c.gold(f, on(tail), -.010, False)
    # lower tail: dark diffuser, gold frame, four pipes
    z0, z1 = .165, .345; ys = np.array([0, .24, .30, .42, .76, .84]); pth = [(0, .315), (.20, .315), (.275, .225), (.345, .225), (.415, .345), (.745, .345), (.80, .235), (.83, .225)]
    xb = lambda y: LEN+bow1(y)-.035
    bd = np.array([(y, z) for y, z in pth]); full = np.vstack([bd[::-1]*[-1, 1], bd[1:]]); dens = resample(full, 170); c.rail(np.column_stack([xb(dens[:, 0])+.025, dens]), .0095, mirror=False)
    V = np.stack([np.column_stack([xb(dens[:, 0])+.02, dens]), np.column_stack([xb(dens[:, 0])+.02, dens[:, 0], np.full(len(dens), .42)])], 1); U = np.linspace(0, 1, 5)[:, None, None]; W2 = (V[:, 0][None]*(1-U)+V[:, 1][None]*U).transpose(1, 0, 2); F = grid_faces(len(dens), 5); W2 = W2.reshape(-1, 3); N = vertex_normals(W2, F); s_ = N[:, 0].mean() > 0
    c.S.add('Body', 'paint', W2, np.vstack([(F if s_ else F[:, ::-1])[:, :3], (F if s_ else F[:, ::-1])[:, [0, 2, 3]]]), None, sheet(W2, 'rear'))
    v, f_ = box((LEN-.20, 0, .27), (.20, 1.5, .20)); c.plate('Body', 'black', v, f_); v, f_ = box((LEN-.25, 0, .175), (.34, 1.46, .012)); c.plate('Body', 'black', v, f_)
    for y in np.array([-.18, -.06, .06, .18]): v, f_ = box((LEN-.14, y, .215), (.24, .008, .09)); c.plate('Trim', 'darkmetal', v, f_)
    for y in (.305, ): 
        for s in (1, -1): v, f_ = box((LEN-.055, s*y, .30), (.06, .05, .15)); c.plate('Trim', 'plate', v, f_, uvs=lambda V: V[:, [1, 2]]*4)
    v, f_ = box((LEN-.03, 0, .355), (.03, .40, .055)); c.plate('Trim', 'plate', v, f_, uvs=lambda V: V[:, [1, 2]]*4); f = Flat(); band(f, -.19, .19, .333, .377, .005); c.gold(f, lambda p: (np.column_stack([np.full(len(p), LEN-.0155), p]), np.tile([1., 0, 0], (len(p), 1))), 0, False)
    for s in (1, -1):
        for y in (.505, .645):
            V, F = lathe([(.052, -.30), (.056, -.02), (.061, .0), (.061, .014), (.056, .020), (.050, .014), (.048, -.005), (.048, -.20), (.001, -.20)], 40, (0, 0, 0), 'x'); N = vertex_normals(V, F); F = F if N[40:80, 1:]@np.array([1, 0]) @ V[40:80, 1] > 0 else F[:, ::-1]; V = V+[LEN+bow1(y)+.045, s*y, .262]; V, F, N = split_hard(V, F, 35); inn = np.hypot(V[F][:, :, 1].mean(1)-s*y, V[F][:, :, 2].mean(1)-.262) < .0485; c.S.add('Trim', 'chrome', V, F[~inn], N); c.S.add('Trim', 'black', V, F[inn], N)
    # gold strip behind the rear wheel
    sx = np.linspace(0, 1, 50); P0 = lambda u: np.stack([4.035+.555*u, .222+.085*u**1.5], -1); uq = Surface(np.linspace(0, 1, 50), np.linspace(-.5, .5, 20), np.zeros((50, 20, 3))); q = P0(uq.u)
    hh = .07+.055*uq.u; sidey = np.interp(q[:, 0], [4.03, 4.3, 4.5, 4.62], [.875, .838, .79, .735]); G = np.stack([np.broadcast_to(q[:, :1], (50, 20)), np.broadcast_to(-sidey[:, None], (50, 20)), q[:, 1:]+hh[:, None]*uq.v[None]], -1); uq = Surface(uq.u*.56, uq.v*.1, G, False)
    sb = sg.box(.004, -.0495, .556, .0495); V, F, N, uv = uq.panel(sb, (.03, .03), .03, edge=.02*.1); g_ = N[:, 1].mean() < 0; S.add('Trim', 'plate', V, F if g_ else F[:, ::-1], N if g_ else -N, V[:, [0, 2]]*4, True); vw = lambda p: (uq.at(p), np.tile([.1, -1., 0], (len(p), 1)))
    f = Flat(); band(f, .02, .54, -.040, .040, .007); c.gold(f, vw, 0); e = np.array(sb.exterior.segmentize(.02).coords)[:-1]; c.rail(uq.at(e)+[0, -.001, 0], .005, closed=True)

def details(c):
    """Scoop, cowl vents, wipers, mirrors, handles, spoiler, sills, side badge and marker lamps."""
    S, B = c.S, c.B
    def quad(V, F): return np.vstack([F[:, :3], F[:, [0, 2, 3]]])
    # scoop
    xs = np.array([.60, .615, .66, .80, 1.05, 1.24, 1.315, 1.335]); hh = np.array([.97, 1, 1.0, 1.0, 1, 1, .97, .9]); w = np.array([.212, .220, .224, .222, .215, .208, .200, .19]); xx = np.linspace(xs[0], xs[-1], 40); H = PchipInterpolator(xs, hh)(xx); W = PchipInterpolator(xs, w)(xx)
    zt = .925+.050*ease((xx-.6)/.7); hz = lambda x: zC(x)+.006; t = np.linspace(0, np.pi, 41); cs, sn = np.cos(t), np.sin(t); pr = np.stack([np.sign(cs)*np.abs(cs)**.38, sn**.45], 1); V = []
    for x, h_, w_, z_ in zip(xx, H, W, zt): z0 = hz(x)-.015; V.append(np.column_stack([np.full(41, x), pr[:, 0]*w_, z0+(z_*h_+(1-h_)*z0-z0)*pr[:, 1]]))
    V = np.array(V); inner = V[0].copy(); mz = V[0][:, 2].min(); inn = lambda k, dx: np.column_stack([np.full(41, xx[0]+dx), V[0][:, 1]*k, mz+.012+(V[0][:, 2]-mz)*(k-.10)]); allv = np.concatenate([inn(.85, .10)[None], inn(.86, .012)[None], inn(.90, -.003)[None], inn(.96, -.005)[None], V, (V[-1]*[1, .9, 1]-[-.0, 0, .0])[None], (V[-1]*[1, .88, 1]+[-.08, 0, -.012])[None]]); m = len(allv)
    F = grid_faces(m, 41); P = allv.reshape(-1, 3); N = vertex_normals(P, F); F = F if N[20*41+20, 2] > 0 else F[:, ::-1]; Vs, Fs, N = split_hard(P, F, 40); c.S.add('Body', 'paint', Vs, quad(Vs, Fs), N, sheet(Vs, 'top'))
    zm = (.925+hz(.6))/2; v, f = box((.70, 0, zm), (.01, .37, .09)); c.plate('Body', 'black', v, f)
    c.S.add('Lights', 'scoopgrid', np.array([[.655, -.150, zm-.024], [.655, .150, zm-.024], [.655, .150, zm+.024], [.655, -.150, zm+.024]]), np.array([[0, 3, 2, 1]]), np.tile([-1., 0, 0], (4, 1)), np.array([[1, 0], [0, 0], [0, 1], [1, 1]])); v, f = box((1.28, 0, .945), (.02, .34, .05)); c.plate('Body', 'black', v, f)
    e = inn(.93, -.006); c.rail(np.vstack([e, e[:1]+[0, 0, 0]])[:-1], .004, closed=True, mirror=False)
    # cowl louvres
    for y in np.linspace(-.56, .56, 57):
        x = 1.435+.085*(y/.56)**2; u = B.at(c.top([[x, y]]))[0]; u2 = B.at(c.top([[x+.05, y]]))[0]; v, f = tube(np.array([u+[0, 0, .002], (u+u2)/2+[0, 0, .004], u2+[0, 0, .002]]), .0032, 5); S.add('Trim', 'black', v, f)
    for s in (1, -1): # wipers
        p = [(1.50, s*.30-.1), (1.56, s*.30+.10), (1.60, s*.30+.30)]; q = spline(p, 30); X = B.at(c.top(q)); N = B.at(c.top(q), 'N'); c.rail(X+N*.012, .005, 'black', mirror=False, n=6)
    # mirrors
    a, b = np.meshgrid(np.linspace(0, np.pi, 24), np.linspace(0, 2*np.pi, 36, endpoint=False), indexing='ij'); se = lambda q, e: np.sign(q)*np.abs(q)**e; n_ = np.stack([-np.cos(a), np.sin(a)*se(np.cos(b), .75), np.sin(a)*se(np.sin(b), .75)], -1); P = n_*[.078, .092, .046]; back = P[..., 0] > .035; P[..., 0] = np.where(back, .035-.0*(P[..., 0]), P[..., 0]); P[..., 1:] *= np.where(n_[..., :1] > .45, 1, 1)
    sh = P*1.; sh[..., 2] += .006*(sh[..., 0] < 0)-.10*sh[..., 0]; C0 = np.array([1.93, -.955, .965]); V = (sh+C0).reshape(-1, 3); F = grid_faces(24, 36, False, True); N = vertex_normals(V, F); F = F if np.sum(N*(V-C0)) > 0 else F[:, ::-1]; Vs, Fs, N = split_hard(V, F, 45); c.S.add('Body', 'paint', Vs, quad(Vs, Fs), N, sheet(Vs, 'side'), True)
    g = (P[17]*[0, .86, .86]+[.0375, 0, 0]+C0); V = np.vstack([g, g.mean(0)]); k = np.arange(36); S.add('Trim', 'chrome', V, np.stack([k, (k+1) % 36, np.full(36, 36)], 1), np.tile([1., 0, 0], (37, 1)), None, True)
    v, f = sweep(np.array([(1.90, -.845, .885), (1.905, -.87, .905), (1.92, -.91, .935)]), rounded([(-.022, -.009), (.022, -.009), (.022, .009), (-.022, .009)], .008, 4), (1, 0, 0)); c.plate('Body', 'black', v, orient(v, f), mirror=True)
    # handles, marker lamps
    def pad(pts, r, mat, h, obj='Trim', view='side', uvf=None):
        p = sg.Polygon(c.side(resample(np.vstack([q := rounded(pts, r, 5), q[:1]]), 60)[:-1])); V, F, N, uv = B.panel(p, (.02, .02), h, -h, edge=.002); S.add(obj, mat, V, F, N, np.column_stack([V[:, 0]*3, np.full(len(V), .8)]) if uvf is None else uvf(V), True)
    X = lambda a, b: ((a-25)*.002917, (478-b)*.002917)
    pad([X(908, 198), X(968, 198), X(966, 212), X(912, 212)], .010, 'gold', .014); pad([X(950, 219), X(960, 219), X(960, 230), X(950, 230)], .014, 'gold', .004)
    for a, b in (((98, 282), (142, 298)), ((1504, 253), (1552, 270))): pad([X(a[0]-4, a[1]-4), X(b[0]+4, a[1]-4), X(b[0]+4, b[1]+4), X(a[0]-4, b[1]+4)], .010, 'darkmetal', .005); pad([X(*a), X(b[0], a[1]), X(*b), X(a[0], b[1])], .007, 'lamp_amber', .009, 'Lights')
    # spoiler: section swept across the tail
    ys = np.linspace(-.775, .775, 81); q = np.abs(ys)/.775; ed = np.sqrt(np.clip(1-q**14, 0, 1)); sec = np.array([(-.30, .0), (-.22, .008), (-.12, .030), (-.03, .068), (.035, .100), (.050, .102), (.054, .093), (.046, .072), (.000, .012), (-.022, -.045)]); V = []
    for y, e in zip(ys, ed): x0 = LEN+bow1(y)-.012; zb = np.interp(abs(y), [0, .5, .66, .775], [.918, .915, .895, .850]); V.append(np.column_stack([x0+sec[:, 0], np.full(len(sec), y), zb+sec[:, 1]*np.where(sec[:, 1] > 0, .25+.75*e, 1)]))
    V = np.array(V); cap0, cap1 = V[0].copy(), V[-1].copy(); F = grid_faces(81, len(sec)); P = V.reshape(-1, 3); N = vertex_normals(P, F); F = F if N[40*len(sec)+3, 2] > 0 else F[:, ::-1]; Vs, Fs, N = split_hard(P, F, 30); c.S.add('Body', 'paint', Vs, quad(Vs, Fs), N, sheet(Vs, 'top'))
    for cp, s in ((cap0, -1), (cap1, 1)): V = np.vstack([cp, cp.mean(0)]); k = np.arange(len(cp)); S.add('Body', 'paint', V, np.stack([k, (k+1) % len(cp), np.full(len(cp), len(cp))], 1)[:, ::(1 if s > 0 else -1)], np.tile([0., s, 0], (len(V), 1)), sheet(V, 'side'))
    top_ = np.array([(LEN+bow1(y)-.012+.052, y, np.interp(abs(y), [0, .5, .66, .775], [.918, .915, .895, .850])+.101*(.25+.75*e)) for y, e in zip(ys, ed)]); c.rail(top_, .0038, mirror=False)
    f = Flat(); f.merge(palmette(.095, .014, 11, 2.2), (0, .925), np.pi/2); f.merge(palmette(.055, .011, 7, 2.0), (0, .915), -np.pi/2)
    for s in (1, -1): g = Flat(); rinceau(g, [(.03, .925), (.09, .945), (.15, .925)], .0075, .009, end=1, curl=.024, leaves=5, size=.042, seed=2); P, F, C = g.get(); f.add(P*[s, 1, 1], F if s > 0 else F[:, ::-1], C)
    c.gold(f, lambda p: (np.column_stack([LEN+bow1(p[:, 0])-.022+np.clip((p[:, 1]-.905)*.62, 0, .066), p]), np.tile([1., 0, .0], (len(p), 1))), 0, False)
    # sills: an engraved gold strip, kicked up at both ends, with a small lit window
    pl = [X(452, 439), X(1122, 439), X(1122, 374), X(1085, 366), X(965, 372), X(935, 405), X(580, 407), X(545, 372), X(520, 335), X(452, 322)]; p = sg.Polygon(c.side(resample(np.vstack([q := rounded(pl, .018, 6), q[:1]]), 260)[:-1])).buffer(0)
    V, F, N, uv = B.panel(p, (.03, .03), .022, -.014, edge=.004); S.add('Trim', 'plate', V, F, N, V[:, [0, 2]]*4, True); q = resample(np.vstack([q, q[:1]]), 300)[:-1]; uvs = c.side(q); c.rail(B.at(uvs)+B.at(uvs, 'N')*.014, .0052, closed=True)
    f = Flat(); xa, xb = X(560, 0)[0], X(655, 0)[0]; z0, z1 = X(0, 432)[1], X(0, 413)[1]; band(f, xa, xb, z0, z1, .006); band(f, X(850, 0)[0], X(962, 0)[0], z0, z1, .006); c.gold(f, 'side', .013)
    f = Flat(); r_ = lambda *q: [X(*i) for i in q]; spray(f, X(478, 425), 1.15, .17, .013); spray(f, X(520, 428), 2.0, .12, .011, seed=4); spray(f, X(1085, 428), 1.7, .13, .012, seed=8); rinceau(f, r_((545, 430), (520, 400), (500, 372), (480, 350)), .008, .010, end=-1, curl=.032, leaves=5, size=.05, seed=11); c.gold(f, 'side', .013)
    win = [X(668, 430), X(842, 430), X(842, 415), X(668, 415)]; lo = np.min(win, 0); sz = np.ptp(win, 0); p = sg.Polygon(c.side(resample(np.vstack([q := rounded(win, .004, 4), q[:1]]), 100)[:-1])); V, F, N, uv = B.panel(p, (.03, .03), .004, -.018); S.add('Lights', 'sillscreen', V, F, N, (V[:, [0, 2]]-lo)/sz, True, text=True)
    # round badge
    a, b = X(1008, 405); o = B.at(c.side([[a, b]]))[0]; y = o[1]-.012; pr = [(.001, -.028), (.060, -.026), (.066, -.030), (.072, -.034), (.088, -.034), (.100, -.026), (.104, -.010), (.104, .03)]; V, F = lathe(pr, 72, (a, y, b)); N = vertex_normals(V, F); F = F if N[-20, [0, 2]]@(V[-20, [0, 2]]-[a, b]) > 0 else F[:, ::-1]; V, F, N = split_hard(V, F, 30); r = np.hypot(V[F][:, :, 0].mean(1)-a, V[F][:, :, 2].mean(1)-b); S.add('Trim', 'gold', V, F[r > .061], N, np.column_stack([V[:, 0]*3, np.full(len(V), .8)]), True); S.add('Lights', 'badge', V, F[r <= .061], N, .5+.5*(V[:, [0, 2]]-[a, b])/.061, True)
    for k in range(40): t = k*np.pi/20; v, f = box((a+.080*np.cos(t), y-.035, b+.080*np.sin(t)), (.006, .004, .006)); S.add('Trim', 'gold', v, f, None, np.full((8, 2), .9), True)

def wheels(c):
    for nm, (cx, R), tw, yo in (('Front', WF, .265, .925), ('Rear', WR, .315, .945)):
        for s, sd in ((-1, 'Left'), (1, 'Right')): wheel(c, f'Wheel_{nm}{sd}', cx, R, tw, yo, s)
def wheel(c, obj, cx, R, tw, yo, s):
    """Built facing -y at the origin, then moved. Tyre, stepped rim with bolts, 14 slim spokes, cap, disc and caliper."""
    T = Scene(); rr = R*.765; w = tw
    sh = .012; tp = [(rr*.985, .020), (rr*1.01, .004), (rr*1.06, -.004), (rr+(R-rr)*.45, -.010), (rr+(R-rr)*.78, -.005), (R-.014, .006), (R-.004, .020), (R, .038)]
    prof = tp+[(R+.001, w*.35), (R+.001, w*.65), (R, w-.038), (R-.004, w-.020), (R-.014, w-.006), (rr*1.06, w), (rr*.98, w-.02)]; pp = np.array(prof); pf = np.vstack([spline(pp[:8], 26), [pp[8]], [pp[9]], spline(pp[10:], 16)])
    V, F = lathe(pf, 96); N = vertex_normals(V, F); rad = np.hypot(V[:, 0], V[:, 2]); ang = np.arctan2(V[:, 2], V[:, 0]); g = np.sum(N[:, [0, 2]]*V[:, [0, 2]], 1); F = F if g[30*96//2: 30*96//2+96].mean() > 0 else F[:, ::-1]
    # seam-free UVs: u around, v across the section
    Vq = V.reshape(len(pf), 96, 3); Vq = np.concatenate([Vq, Vq[:, :1]], 1); sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pf, axis=0), axis=1))]; sl = np.interp(sl, [0, sl[24], sl[28], sl[-1]], [0, .32, .70, 1]); uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, 97)[None], sl[:, None]), -1).reshape(-1, 2); V = Vq.reshape(-1, 3); F2 = grid_faces(len(pf), 97); N = vertex_normals(V, F2); N = N.reshape(len(pf), 97, 3); N[:, 0] = N[:, -1] = unit(N[:, 0]+N[:, -1]); N = N.reshape(-1, 3); mid = (len(pf)//2-4)*97+10; f = N[mid, [0, 2]]@V[mid, [0, 2]] > 0; T.add('t', 'tyre', V, F2 if f else F2[:, ::-1], N if f else -N, uv); c.tyre_v = sl
    # rim
    pr = [(rr*1.0, .016), (rr*1.02, .002), (rr*1.01, -.003), (rr*.985, -.003), (rr*.965, .006), (rr*.955, .009), (rr*.875, .012), (rr*.865, .018), (rr*.855, .05), (rr*.84, .15), (rr*.86, w-.02), (rr*.98, w-.008)]; V, F = lathe(pr, 96); gx = lambda V, k=.8: np.column_stack([(V[:, 0]+V[:, 2])*3, np.full(len(V), k)])
    V, F, N = split_hard(V, F, 28); n = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); m = np.abs(pr[3][1]-V[F][:, :, 1].mean(1)) < .002; f = n[m, 1].mean() < 0; 
    if not f: F = F[:, ::-1]; 
    V, F, N = split_hard(V, F, 28); T.add('t', 'gold', V, F, N, gx(V, .85))
    ns = 14; r0, r1 = rr*.20, rr*.90
    for k in range(ns):
        a = 2*np.pi*(k+.5)/ns; d = np.array([np.cos(a), np.sin(a)]); q = np.array([-d[1], d[0]])
        for tw_ in (1, ) :
            t = np.linspace(0, 1, 12); r = r0+(r1-r0)*t; off = .010*np.sin(np.pi*t)*0+.012*t**2*(1 if k % 2 else -1)*0; y = .030-.026*t**1.6+.014*np.sin(np.pi*t); P = np.column_stack([d[0]*r+q[0]*off, y, d[1]*r+q[1]*off]); wd = rr*(.050-.020*np.sin(np.pi*np.minimum(t*1.1, 1))+.012*t**4)
            sec = np.array([(-1, .9), (-.85, .05), (-.45, -.22), (0, -.05), (.45, -.22), (.85, .05), (1, .9)]); V = P[:, None]+np.stack([q[0]*sec[:, 0], np.zeros(7), q[1]*sec[:, 0]], 1)[None]*wd[:, None, None]; V[..., 1] += sec[None, :, 1]*.022; V = V.reshape(-1, 3); F = grid_faces(12, 7, False, True); Vs, Fs, N = split_hard(V, F, 35)
            nn = np.cross(Vs[Fs[:, 1]]-Vs[Fs[:, 0]], Vs[Fs[:, 2]]-Vs[Fs[:, 0]]); fm = np.abs(V.reshape(12, 7, 3)[5, 3, 1]-Vs[Fs][:, :, 1].mean(1)) < .006; 
            if nn[fm, 1].mean() > 0: Vs, Fs, N = split_hard(V, F[:, ::-1], 35)
            T.add('t', 'gold', Vs, Fs, N, gx(Vs, .85))
    bolt = lambda r, n, rad, y, h: [T.add('t', 'gold', *(lambda V, F: (V, orient(V, F)))(*lathe([(.0002, y-h), (rad*.8, y-h), (rad, y-h*.6), (rad, y+.004)], 6, (r*np.cos(a), 0, r*np.sin(a)))), None, None) for a in 2*np.pi*(np.arange(n)+.25)/n]
    def parts(p, mat, n=48, k=.85):
        V, F = lathe(p, n); V, F, N = split_hard(V, F, 30); nn = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); 
        if nn[np.argmin(V[F][:, :, 1].mean(1)), 1] > 0: V, F, N = split_hard(V, F[:, ::-1], 30)
        T.add('t', mat, V, F, N, gx(V, k))
    for i in range(36):
        a = 2*np.pi*i/36; V, F = lathe([(.0002, .003), (.0032, .003), (.0042, .006), (.0042, .013)], 6, (rr*.915*np.cos(a), 0, rr*.915*np.sin(a))); F = F if np.cross(V[F[6, 1]]-V[F[6, 0]], V[F[6, 2]]-V[F[6, 0]])[1] < 0 else F[:, ::-1]; V, F, N = split_hard(V, F, 30); T.add('t', 'gold', V, F, N, gx(V, .95))
    parts([(.0003, .012), (rr*.16, .012), (rr*.23, .018), (rr*.25, .026), (rr*.25, .07)], 'gold'); parts([(.0003, -.010), (rr*.07, -.009), (rr*.105, -.004), (rr*.118, .004), (rr*.118, .02)], 'redmetal')
    for i in range(5):
        a = 2*np.pi*(i+.25)/5; V, F = lathe([(.0002, .004), (.007, .004), (.009, .008), (.009, .02)], 6, (rr*.185*np.cos(a), 0, rr*.185*np.sin(a))); F = F if np.cross(V[F[6, 1]]-V[F[6, 0]], V[F[6, 2]]-V[F[6, 0]])[1] < 0 else F[:, ::-1]; V, F, N = split_hard(V, F, 30); T.add('t', 'chrome', V, F, N)
    parts([(rr*.28, .085), (rr*.74, .085), (rr*.745, .088), (rr*.745, .112), (rr*.28, .112)], 'disc', 72); parts([(.0003, .075), (rr*.30, .075), (rr*.31, .09), (rr*.31, .15)], 'black')
    parts([(.001, .155), (rr*.84, .155), (rr*.845, .17)], 'black')
    # caliper
    a = np.linspace(-.5, .5, 14)+(0 if cx < 2 else np.pi); rc = rr*.66; V = np.array([[(rc+dr*rr)*np.cos(t), y, (rc+dr*rr)*np.sin(t)] for t in a for dr, y in ((-.10, .068), (-.08, .060), (.10, .060), (.125, .068), (.125, .12), (-.10, .12))]); F = grid_faces(14, 6, False, True); F = np.vstack([F, [[0, 1, 2, 3], [0, 3, 4, 5]], np.array([[3, 2, 1, 0], [5, 4, 3, 0]])+13*6]); V, F = V, orient(V, F); V, F, N = split_hard(V, F, 30); T.add('still', 'redmetal', V, F, N)
    o = np.array([cx, -yo, R])
    for t, mat, V, F, N, uv in T.parts:
        V = V+o
        if s > 0: V, N, F = V*[1, -1, 1], N*[1, -1, 1], F[:, ::-1]; uv = uv*[-1, 1]+[1, 0] if mat == 'tyre' else uv      # sidewall lettering reads forwards on both sides
        c.S.parts.append(('Calipers' if t == 'still' else obj, mat, V, F, N, uv))      # the calipers must not turn with the wheels

def cabin(c):
    """A plain dark cabin, enough to read through tinted glass."""
    def rb(ctr, size, r=.04, tilt=0, mat='leather'):
        q = rounded([(-size[0]/2, -size[2]/2), (size[0]/2, -size[2]/2), (size[0]/2, size[2]/2), (-size[0]/2, size[2]/2)], r, 5); ys = np.array([-.5, -.46, -.3, .3, .46, .5])*size[1]; k = np.array([.86, .97, 1, 1, .97, .86]); R = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]]); V = np.array([[*(a@R.T*kk), y] for y, kk in zip(ys, k) for a in q])[:, [0, 2, 1]]; m = len(q); F = grid_faces(6, m, False, True); V = np.vstack([V, [[0, ys[0], 0], [0, ys[-1], 0]]]); i = np.arange(m); j = (i+1) % m; F = np.vstack([F, np.stack([np.full(m, 6*m), i, j, j], 1), np.stack([np.full(m, 6*m+1), 5*m+j, 5*m+i, 5*m+i], 1)]); F = orient(V, F); V = V+np.asarray(ctr); c.S.add('Cabin', mat, V, F)
    for q, z in (((2.3, 0, .20), (4.3, .84, .02)), ((2.22, 0, .19), (1.95, 1.54, .02))): v, f = box(q, z); c.plate('Body', 'black', v, f)     # floor pan
    v, f = box((2.6, 0, .30), (2.3, 1.45, .02)); c.plate('Cabin', 'black', v, f); rb((1.72, 0, .80), (.42, 1.42, .20), .07); rb((1.78, 0, .55), (.3, .3, .4))
    for s in (1, -1): rb((2.36, s*.36, .50), (.52, .50, .18), .07, .1); rb((2.66, s*.36, .78), (.16, .48, .62), .07, .28); rb((2.76, s*.36, 1.08), (.09, .26, .16), .04, .2); rb((2.3, s*.78, .55), (1.1, .05, .5), .03)
    rb((3.22, 0, .52), (.45, .80, .18), .07); rb((3.48, 0, .75), (.15, .80, .45), .06, .4); rb((3.85, 0, .86), (.6, 1.1, .03), .012); rb((2.35, 0, .48), (.9, .20, .22), .05)
    a = np.linspace(0, 2*np.pi, 48, endpoint=False); C = np.array([1.98, -.36, .86]); V, F = tube(C+np.stack([.065*np.sin(a)*1, .175*np.cos(a), .165*np.sin(a)], 1), .014, 8, True); c.S.add('Cabin', 'leather', V, F); c.rail(np.array([C+[-.14, 0, -.06], C+[-.02, 0, 0]]), .03, 'black', 'Cabin', mirror=False); c.rail(np.array([C+[0, -.17, 0], C+[-.03, 0, 0], C+[0, .17, 0]]), .010, 'gold', 'Cabin', mirror=False)

def gilding(c):
    """The large scrollwork, placed from the pixel positions in the side and top views of the picture."""
    X = lambda *q: [((a-25)*.002917, (478-b)*.002917) for a, b in q]; M = lambda *q: [((a-40)*.003696, (290-b)*.00365) for a, b in q]
    f = Flat(); up = np.pi/2
    # front wing
    f.merge(palmette(.088, .020, 11, 2.7), X((309, 212))[0], up)
    rinceau(f, X((296, 214), (262, 222), (215, 246), (165, 254), (128, 246)), .0135, .015, end=-1, curl=.050, leaves=7, size=.066, seed=1)
    rinceau(f, X((322, 212), (352, 222), (398, 238), (450, 245), (500, 238)), .0135, .015, end=1, curl=.050, leaves=7, size=.066, seed=2)
    rinceau(f, X((235, 240), (205, 255), (186, 278)), .009, .012, end=0, leaves=3, size=.045, seed=3); spray(f, X((118, 345))[0], 1.9, .075, .010, seed=5)
    # behind the front wheel
    spray(f, X((500, 290))[0], -.3, .10, .012, seed=6); rinceau(f, X((545, 268), (510, 275), (480, 300), (510, 318)), .008, .011, end=1, curl=.030, leaves=5, size=.05, seed=7)
    # rear haunch
    f.merge(palmette(.105, .022, 11, 2.7), X((1243, 183))[0], up)
    rinceau(f, X((1228, 184), (1190, 190), (1150, 212), (1105, 235), (1062, 236), (1040, 222)), .0150, .017, end=-1, curl=.055, leaves=8, size=.072, seed=8)
    rinceau(f, X((1258, 182), (1300, 190), (1350, 212), (1400, 230), (1440, 226)), .0150, .017, end=1, curl=.055, leaves=8, size=.072, seed=9)
    rinceau(f, X((1385, 228), (1408, 262), (1425, 300), (1455, 334), (1500, 342)), .0115, .014, end=1, curl=.046, leaves=7, size=.060, seed=10)
    rinceau(f, X((1150, 212), (1125, 245), (1105, 275)), .0095, .013, end=-1, curl=.032, leaves=4, size=.05, seed=12)
    # ahead of the rear wheel
    spray(f, X((1068, 290))[0], up, .12, .014, seed=13); rinceau(f, X((1050, 372), (1062, 335), (1050, 300), (1062, 268)), .0105, .013, end=-1, curl=.036, leaves=7, size=.058, seed=14); rinceau(f, X((1068, 365), (1090, 335), (1100, 312)), .008, .012, end=1, curl=.028, leaves=4, size=.045, seed=15)
    # roof pillar
    spray(f, X((1180, 105))[0], .9, .11, .015, seed=16); spray(f, X((1180, 100))[0], -2.5, .09, .014, seed=17); rinceau(f, X((1190, 104), (1225, 112), (1262, 128), (1292, 136)), .0095, .013, end=1, curl=.030, leaves=6, size=.055, seed=18); rinceau(f, X((1172, 98), (1150, 92), (1135, 100)), .009, .012, end=1, curl=.030, leaves=3, size=.05, seed=19)
    c.gold(f, 'gside', .0)
    # ---- top: hood, roof frame, deck
    f = Flat(); m = Flat(); h0 = M((108, 290))[0]
    f.merge(crest(.20, .022), h0, np.pi)
    for s in (1, ):
        rinceau(m, M((92, 268), (112, 225), (150, 205), (195, 195), (240, 178), (290, 184), (330, 170)), .0150, .018, end=1, curl=.052, leaves=9, size=.078, seed=21); rinceau(m, M((90, 262), (100, 230), (128, 205)), .012, .016, end=-1, curl=.045, leaves=5, size=.065, seed=22)
        spray(m, M((300, 226))[0], 0, .05, .008, seed=23); spray(m, M((122, 140))[0], .2, .065, .010, seed=24); spray(m, M((392, 195))[0], up, .065, .010, seed=25); rinceau(m, M((232, 224), (262, 228), (300, 224)), .006, .009, end=0, leaves=5, size=.036, seed=33)
        rinceau(m, M((640, 262), (632, 225), (655, 188), (700, 180), (745, 190), (790, 208), (835, 210), (875, 195), (905, 178)), .0145, .016, end=1, curl=.055, leaves=11, size=.076, seed=26); rinceau(m, M((938, 262), (945, 225), (930, 192), (905, 175)), .0135, .016, end=-1, curl=.048, leaves=6, size=.072, seed=27); rinceau(m, M((650, 195), (640, 172), (650, 155)), .009, .013, end=-1, curl=.030, leaves=3, size=.05, seed=28); rinceau(m, M((770, 200), (785, 180), (775, 170)), .008, .012, end=1, curl=.028, leaves=3, size=.045, seed=34)
        rinceau(m, M((1215, 262), (1215, 232), (1205, 205), (1210, 190)), .0125, .015, end=1, curl=.040, leaves=7, size=.064, seed=29)
    for a, b, z in ((628, .125, 1), (938, .115, 1), (1212, .100, 1)): q = M((a, 290))[0]; f.merge(crest(b*1.25, .019), q, 0 if a < 700 else np.pi)
    P, F, C = m.get(); f.add(P, F, C); f.add(P*[1, -1, 1], F[:, ::-1], C); c.gold(f, 'gtop', 0, False)
    # scoop
    f = Flat(); zt = lambda x: .925+.050*ease((x-.6)/.7)
    for s in (1, -1): g = Flat(); rinceau(g, [(1.27, .10), (1.16, .12), (1.05, .09), (.96, .11)], .0075, .010, end=1, curl=.024, leaves=6, size=.044, seed=31); P, F, C = g.get(); f.add(P*[1, s, 1], F if s > 0 else F[:, ::-1], C)
    c.gold(f, lambda p: (np.column_stack([p, zt(p[:, 0])-.001]), np.tile([0, 0, 1.], (len(p), 1))), 0, False)

def build(log=print):
    c = Car()
    for fn in (panels, ends, details, wheels, cabin, gilding): fn(c); log(fn.__name__, sum(len(p[3])*(p[3].shape[1]-2) for p in c.S.parts), 'tris so far')
    return c
