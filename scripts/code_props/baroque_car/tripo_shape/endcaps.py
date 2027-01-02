"""Nose and tail drawn on the fair end surfaces: clean skins, lamp bays with real round lamps, a recessed tail panel."""
import numpy as np, shapely, shapely.geometry as sg, shapely.ops as so
from parts import *
from mesh import *; from ornament import *
Poly = sg.Polygon; mir = lambda a: np.asarray(a)*[-1, 1]; loop = lambda p, n: resample(np.vstack([p, p[:1]]), n)[:-1]
def hybrid_work(): import hybrid; return hybrid.WORK
class End:
    """u = angle round an upright axis inside the car (about metres), v = height."""
    def __init__(e, nm):
        from scipy.interpolate import RectBivariateSpline
        d = np.load(f'{hybrid_work()}endfair_{nm}.npz'); ph, zs, r = d['ph'], d['zs'], d['r']; r = np.vstack([r[:0:-1], r]); ph = np.r_[-ph[:0:-1], ph]; sp = RectBivariateSpline(ph, zs, r); e.cx, e.sg = float(d['cx']), float(d['sg'])
        e.u = np.linspace(ph[0], ph[-1], 1001); e.v = np.linspace(zs[0], zs[-1], 401); e.r = sp(e.u, e.v); G = np.stack([e.cx+e.sg*np.cos(e.u)[:, None]*e.r, np.sin(e.u)[:, None]*e.r, np.broadcast_to(e.v, e.r.shape)], -1); e.G = G; S = Surface(e.u, e.v, G)
        e.S = S if S.N[500, 150, 0]*e.sg > 0 else Surface(e.u, e.v, G, True); e.at = e.S.at; e.sp = sp
    def q(e, p):       # (y, z) to (u, v)
        p = np.asarray(p, float); j = np.clip(np.interp(p[:, 1], e.v, np.arange(len(e.v))).round().astype(int), 0, len(e.v)-1); m = slice(40, -40); return np.stack([[np.interp(y, np.maximum.accumulate(e.G[m, k, 1]), e.u[m]) for y, k in zip(p[:, 0], j)], p[:, 1]], 1)
    def polar(e, V): x, y = (V[:, 0]-e.cx)*e.sg, V[:, 1]; u = np.arctan2(y, x); return np.stack([u, V[:, 2]], 1), np.hypot(x, y)-e.sp(np.clip(u, e.u[0], e.u[-1]), np.clip(V[:, 2], e.v[0], e.v[-1]), grid=False)
def paint3(c, V, F, N, view):
    sd = np.abs(N[F][:, :, 1]).mean(1) > .80; tp = (N[F][:, :, 2].mean(1) > .80)
    for m, k in ((sd, 'side'), (tp & ~sd, 'top'), (~sd & ~tp, view)):
        if m.any(): i, inv = np.unique(F[m], return_inverse=True); X = V[i]; c.S.add('Body', 'paint', X, inv.reshape(-1, 3), N[i], sheet(X, k))
def strip(c, A, B, mat, ctr, rows=4, obj='Body'):
    """A wall from loop A to loop B, seen from the point ctr."""
    t = np.linspace(0, 1, rows)[:, None, None]; W = (A[None]*(1-t)+B[None]*t).transpose(1, 0, 2); n = len(A); P = W.reshape(-1, 3); F = grid_faces(n, rows, True, False); F = np.vstack([F[:, :3], F[:, [0, 2, 3]]]); N = vertex_normals(P, F)
    if np.sum((np.asarray(ctr)-P)*N, 1).mean() < 0: F, N = F[:, ::-1], -N
    c.S.add(obj, mat, P, F, N, None if mat != 'paint' else sheet(P, 'rear'))
def flatcap(c, L, mat, sx, obj='Body'):
    F = np.array([list(t) for t in shapely_tri(L[:, 1:])]); a = np.cross(L[F[:, 1]]-L[F[:, 0]], L[F[:, 2]]-L[F[:, 0]])[:, 0]*sx; F = np.where(a[:, None] < 0, F[:, ::-1], F); c.S.add(obj, mat, L, F, np.tile([float(sx), 0, 0], (len(L), 1)))
def shapely_tri(p):
    from mathutils.geometry import delaunay_2d_cdt
    from mathutils import Vector
    n = len(p); r = delaunay_2d_cdt([Vector(x) for x in p], [(i, (i+1) % n) for i in range(n)], [], 1, 1e-9); return [tuple(r[3][v][0] for v in f) for f in r[2]]
def lamp(c, x, y, z, r, mat, sx, ring='chrome', rim=1.14):
    V, F = lathe([(r*rim, .05), (r*rim, -.010), (r*(rim*.6+.4), -.016), (r*1.01, -.010), (r*.99, .004), (r*.99, .05)], 64, (0, 0, 0), 'x'); V = V*[-sx, 1, 1]; i = F[64*2]; F = F if np.cross(V[i[2]]-V[i[0]], V[i[3]]-V[i[1]])[0]*sx > 0 else F[:, ::-1]; V, F, N = split_hard(V+[x, y, z], F, 40); c.S.add('Lights', ring, V, F, N, np.stack([V[:, 1]*3, np.full(len(V), .8)], 1))
    q = np.linspace(0, 1, 14); V, F = lathe(np.stack([np.maximum(q, .001)*r, -.018*np.sqrt(1-.93*q**2)+.004], 1), 64, (0, 0, 0), 'x'); uv = .5+.5*V[:, [1, 2]]/r; V = V*[-sx, 1, 1]+[x, y, z]; N = vertex_normals(V, F); F = F if (N[:, 0]*sx).mean() > 0 else F[:, ::-1]; c.S.add('Lights', mat, V, F, None, uv)
# ---- where the end skins stop, in their own coordinates; the body skin is cut along the same lines
def arcs(pts, r, n=10): return rounded(pts, r, n)
def nose_line(): h = [(0, .846), (.66, .846), (.945, .790), (.945, .284)]; return h
def tail_line(): return [(.0, .866), (.615, .866), (.640, .930), (.818, .930), (.818, .2)]
def full(h, lo):      # right half to a closed outline
    h = np.array(h, float); return np.vstack([h, [[h[-1, 0], lo], [0, lo]]])
LAMP = [(.462, .712), (.80, .710), (.893, .690), (.893, .530), (.845, .497), (.476, .497), (.462, .56)]
RAIL = [(0, .380), (.190, .380), (.245, .458), (.690, .458), (.885, .215)]
def nose(c):
    e = c.EN; S = c.S; half = full([(0, .846), (.66, .846), (.90, .815), (.945, .74), (.945, .284)], .284); P = Poly(half).union(Poly(mir(half))).buffer(0); c.noseP = P
    lo = rounded(LAMP, [.022, .05, .05, .045, .03, .022, .04]); O = [Poly(e.q(s(lo))) for s in (np.asarray, mir)]; fog = lambda r, s: loop(np.stack([s*.655+r*np.cos(t := np.linspace(0, 2*np.pi, 60)), .332+r*np.sin(t)], 1), 48); O += [Poly(e.q(fog(.050, s))) for s in (1, -1)]
    O.append(Poly(e.q(loop(np.array(c.grille.buffer(.006).exterior.coords)[:-1], 300)))); D = P.difference(so.unary_union([o.buffer(0) for o in O]))
    shut = sg.LineString([(-1.3, .735)]).buffer(0) if 0 else None
    V, F, N, uv = e.S.panel(D, (.022, .018), .016); paint3(c, V, F, N, 'front')
    V, F, N, uv = e.S.panel(P.buffer(-.01).difference(so.unary_union([o.buffer(.004) for o in O])), (.05, .05), 0, .0165); S.add('Body', 'black', V, F, N)
    for s in (1, -1):
        L = loop(lo*[s, 1], 260); A, n = e.at(e.q(L)), e.at(e.q(L), 'N'); ctr = np.array([0., s*.67, .605]); c.rail(A+n*.0006, .0036, 'darkmetal', closed=True, mirror=False); k = np.array([1, .965, .93]); B = np.column_stack([np.maximum(A[:, 0]+.03, .222+.05*np.clip((np.abs(L[:, 0])-.72)/.17, 0, 1)), ctr[1:]+(L-ctr[1:])*[.965, .93]])
        A2 = A-n*.004; A2[:, 1:] = ctr[1:]+(A2[:, 1:]-ctr[1:])*.996; strip(c, A2, B, 'bay', ctr-[.3, 0, 0], 5, 'Lights'); flatcap(c, B, 'bay', -1, 'Lights')
        for y, x, r in ((.578, .196, .0745), (.755, .212, .0745)): lamp(c, x, s*y, .607, r, 'lamp_head', -1)
        L = fog(.050, s); A, n = e.at(e.q(L)), e.at(e.q(L), 'N'); c.rail(A+n*.0006, .0032, 'darkmetal', closed=True, mirror=False); m = A.mean(0); B = np.column_stack([np.full(len(L), m[0]+.045), m[1:]+(L-m[1:])*.9]); strip(c, A-n*.004, B, 'bay', m-[.2, 0, 0], 4, 'Lights'); flatcap(c, B, 'bay', -1, 'Lights'); lamp(c, m[0]+.014, s*.655, .332, .0375, 'lamp_fog', -1)
def tail(c):
    e = c.ET; S = c.S; h = np.array(RAIL[::-1]); lowu = e.q(resample(h, 120)); half = np.vstack([[(0, .866), (.60, .866), (.628, .905), (.66, .930), (.818, .930), (.818, .20)], [(lowu[0, 0], .20)] if 0 else [], lowu]) if 0 else np.vstack([[(0, .866), (.60, .866), (.628, .905), (.66, .930), (.818, .930), (.818, .214)], lowu]); P = Poly(half).buffer(0).union(Poly(mir(half)).buffer(0)).buffer(0); c.tailP = P
    band = rounded([(-.868, .834), (.868, .834), (.868, .640), (-.868, .640)], .045, 10); pl = rounded([(-.206, .564), (.206, .564), (.206, .400), (-.206, .400)], .012); Ob, Op = Poly(e.q(loop(band, 420))).buffer(0), Poly(e.q(loop(pl, 160))).buffer(0)
    V, F, N, uv = e.S.panel(P.difference(Ob.union(Op)), (.022, .018), .016); paint3(c, V, F, N, 'rear'); V, F, N, uv = e.S.panel(P.buffer(-.01).difference(Ob.union(Op).buffer(.004)), (.05, .05), 0, .0165); S.add('Body', 'black', V, F, N)
    # the recessed band: painted in the middle, a dark pod with three lamps at each end
    bx = lambda y: 4.684-.030*np.clip((np.abs(y)-.70)/.17, 0, 1)**2; L = loop(band, 420); A, n = e.at(e.q(L)), e.at(e.q(L), 'N'); B = np.column_stack([bx(L[:, 0]), L*[.992, 1]+[0, 0]]); B[:, 2] = .737+(L[:, 1]-.737)*.95; strip(c, A-n*.004, B, 'paint', (5.2, 0, .737), 4); c.rail(A+n*.0006, .0036, 'darkmetal', closed=True, mirror=False)
    y, z = np.linspace(-.88, .88, 177), np.linspace(.62, .86, 25); Y, Z = np.meshgrid(y, z, indexing='ij'); fl = Surface(y, z, np.stack([bx(Y), Y, Z], -1)); fl = fl if fl.N[80, 12, 0] > 0 else Surface(y, z, fl.G, True); on = lambda p: (fl.at(p), fl.at(p, 'N'))
    V, F, N, uv = fl.panel(Poly(B[:, 1:]).buffer(.002), (.03, .03), 0); paint3(c, V, F, N, 'rear')
    for s in (1, -1):
        p = rounded(np.array([(.368, .795), (.392, .815), (.830, .815), (.848, .79), (.848, .682), (.830, .657), (.392, .657), (.368, .68)])*[s, 1], .016); V, F, N, uv = fl.panel(Poly(p).buffer(0), (.03, .03), .014, -.010); S.add('Lights', 'bay', V, F, N); X, N = on(loop(p, 200)); c.rail(X+N*.010, .0040, 'darkmetal', closed=True, mirror=False)
        for y_ in (.452, .600, .748): lamp(c, float(bx(y_))+.024, s*y_, .736, .060, 'lamp_tail', 1, 'darkmetal')
        v = rounded(np.array([(.125, .765), (.265, .765), (.265, .712), (.125, .712)])*[s, 1], .006); V, F, N, uv = fl.panel(Poly(v).buffer(0), (.03, .03), 0, -.003); S.add('Body', 'black', V, F, N); X, N = on(loop(v, 80)); c.rail(X+N*.003, .0032, 'darkmetal', closed=True, mirror=False)
        for z_ in (.726, .7385, .751): X, N = on(np.array([(s*.135, z_), (s*.255, z_)])); c.rail(X+N*.005, .0024, 'darkmetal', mirror=False)
    f = Flat()
    for a, R in ((np.pi/2, .046), (-np.pi/2, .034)): f.merge(lotus_(c, R), (0, .738), a)
    for s in (1, -1): f.merge(lotus_(c, .034), (s*.006, .736), 0 if s > 0 else np.pi)
    c.gold(f, lambda p: (on(p)[0]+on(p)[1]*.002, on(p)[1]), 0, False)
    L = loop(pl, 160); A, n = e.at(e.q(L)), e.at(e.q(L), 'N'); B = np.column_stack([np.full(len(L), 4.690), L]); strip(c, A-n*.004, B, 'black', (5.2, 0, .48), 3); flatcap(c, B, 'black', 1); c.rail(A+n*.0006, .0036, 'darkmetal', closed=True, mirror=False)
    r = np.vstack([h*[-1, 1], h[::-1][1:]]); r = resample(rounded_open(r, .02), 300); X, N = e.at(e.q(r)), e.at(e.q(r), 'N'); c.rail(X+N*.003, .0105, mirror=False, n=12)
def rounded_open(p, r):
    o = [p[:1]]; t = np.linspace(0, 1, 8)[:, None]
    for a, b, c_ in zip(p, p[1:], p[2:]): d0, d1 = min(r, np.linalg.norm(a-b)*.45), min(r, np.linalg.norm(c_-b)*.45); A, B = b+unit(a-b)*d0, b+unit(c_-b)*d1; o.append((1-t)**2*A+2*t*(1-t)*b+t*t*B)
    return np.vstack(o+[p[-1:]])
def lotus_(c, R): import hybrid; return hybrid.lotus(R, .014)
def cut(c):
    """The same two outlines on the body skin, so that both sheets end on one line with a narrow shut gap."""
    K = .9; out = []
    for e, half, far in ((c.EN, [(0, .846), (.66, .846), (.90, .815), (.945, .74), (.945, .15)], -.5), (c.ET, [(0, .866), (.60, .866), (.628, .905), (.66, .930), (.818, .930), (.818, .15)], 5.5)):
        h = resample(np.array(half)[1 if e is c.ET else 0:], 400); h[:, 1] = np.maximum(h[:, 1], e.v[0]); c.ET_h = h; X = e.at(h); th = np.arctan2(X[:, 2]-.55, X[:, 1]); q = np.stack([X[:, 0], (np.pi/2-th)*K*-1], 1); q = np.stack([X[:, 0], np.abs((np.pi/2-th)*K)], 1); out.append((q, far))
    return out

FP = [(.145, .106), (.572, .106), (.572, .356), (.492, .358), (.37, .247), (.24, .152), (.145, .128)]; RP = [(4.122, .205), (4.56, .254), (4.655, .305), (4.742, .452), (4.716, .468), (4.625, .372), (4.50, .338), (4.122, .280)]
YF = lambda x: np.interp(x, [.10, .145, .19, .24, .29, .38, .48, .58], [.81, .838, .858, .872, .884, .903, .916, .922]); YR = lambda x: np.interp(x, [4.10, 4.30, 4.45, 4.55, 4.62, 4.68, 4.75], [.893, .880, .868, .850, .820, .782, .735])
def plates(c):
    """Engraved gold plates on the four lower corners."""
    S = c.S
    for pts, Y, r, seed in ((FP, YF, .012, 1), (RP, YR, .010, 2)):
        q = np.array(pts); x = np.linspace(q[:, 0].min()-.03, q[:, 0].max()+.03, 90); z = np.linspace(q[:, 1].min()-.03, q[:, 1].max()+.03, 50); y_ = np.convolve(np.pad(Y(x), 6, mode='edge'), np.ones(13)/13, 'valid'); X, Z = np.meshgrid(x, z, indexing='ij'); G = np.stack([X, np.broadcast_to(-y_[:, None]-.006, X.shape), Z], -1); sf = Surface(x, z, G); sf = sf if sf.N[40, 20, 1] < 0 else Surface(x, z, G, True)
        o = rounded(pts, r); V, F, N, uv = sf.panel(Poly(o), (.02, .02), .045, edge=.003); edge = np.abs(N[F][:, :, 1]).mean(1) < .6; S.add('Trim', 'plate', V, F[~edge], N, V[:, [0, 2]]*4, True); S.add('Trim', 'gold', V, F[edge], N, np.column_stack([V[:, 0]*3, np.full(len(V), .55)]), True); e = loop(o, 220); c.rail(sf.at(e)+sf.at(e, 'N')*.001, .0058, closed=True); f = Flat()
        if seed == 1:
            rinceau(f, [(.19, .125), (.27, .135), (.35, .165), (.42, .215), (.455, .265)], .0085, .010, end=1, curl=.036, leaves=6, size=.042, seed=3); rinceau(f, [(.545, .125), (.545, .20), (.535, .265), (.525, .315)], .0075, .010, end=-1, curl=.020, leaves=5, size=.036, seed=4); spray(f, (.455, .135), .6, .075, .011, seed=5)
        else:
            band_ = spline([(4.15, .244), (4.35, .264), (4.53, .290), (4.62, .325), (4.69, .405)], 120); t = np.linspace(0, 1, 120); nn = np.stack([-np.gradient(band_[:, 1]), np.gradient(band_[:, 0])], 1); nn /= np.linalg.norm(nn, axis=1)[:, None]; w = .015+.008*np.exp(-((t-.72)/.2)**2)
            for s in (1, -1): stem(f, band_+nn*(w*s*np.sin(t*2*np.pi*4.5))[:, None], .0042, .0042, .007)
            for k in range(9): i = int((k+.5)/9*119); dome(f, band_[i], .0062, .009)
        P, F, C = f.get(); F = F[shapely.contains_xy(Poly(o).buffer(-.004), P[F][:, :, 0], P[F][:, :, 1]).all(1)]; f = Flat(); f.add(P, F, C)
        c.gold(f, lambda p: (sf.at(p)+sf.at(p, 'N')*.0005, sf.at(p, 'N')), 0)
def under_plate(V):
    a = np.zeros(len(V), bool)
    for pts, Y in ((FP, YF), (RP, YR)): a |= shapely.contains_xy(Poly(pts).buffer(.016), V[:, 0], V[:, 2]) & (np.abs(np.abs(V[:, 1])-Y(V[:, 0])) < .055)
    return a
