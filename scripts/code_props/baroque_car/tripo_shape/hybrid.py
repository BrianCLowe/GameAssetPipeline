"""Tripo's shape, rebuilt crisp: a clean body surface fitted to the Tripo car, with real windows and drawn gold on it."""
import os, sys, numpy as np, shapely, shapely.geometry as sg, shapely.ops as so
_d = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_d, os.path.dirname(_d)]
WORK = os.environ.get('TRIPO_SHAPE_WORK', '.')+'/'      # the folder measure.py wrote
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter
import shape
shape.WF = (.9685, .367); shape.WR = (3.708, .3757); shape.L = 4.62
import parts as P_
P_.WF, P_.WR = shape.WF, shape.WR
from parts import *
from mesh import *; from ornament import *
import endcaps
# materials this car adds to, or sets differently from, the scripted one
MATERIALS = dict(bay=dict(c=(.006, .010, .022), m=.4, r=.18, ec=(.004, .05, .30), e=.07), glow_mid=dict(c=(.02, .07, .16), ec=(.015, .11, .55), e=1.9, r=.12), tripo=dict(t=1, e=3.), paintplain=dict(c=(.035, .004, .006), m=.5, r=.35, coat=.55), lamp_head=dict(c=(.10, .22, .42), r=.05, e=11.), lamp_tail=dict(c=(.01, .05, .16), r=.06, e=9.))
K = .9                                     # metres per radian, so that v reads roughly as metres
PX = lambda a: .02+np.asarray(a, float)*.008*597/1790; TH = lambda b: -.52+np.asarray(b, float)*(np.pi+1.04)/1122
X0, X1 = .135, 4.40
ARCHES = ((.9685, .3697, .395), (3.708, .3733, .402))
class Hybrid(P_.Car):
    def __init__(c, f=WORK+'fair.npz'):
        c.S = Scene(); c.EN, c.ET = endcaps.End('nose'), endcaps.End('tail'); d = np.load(f); xs, th = d['xs'], d['th']; sp = RectBivariateSpline(xs, th, d['r'], kx=3, ky=3)
        u = np.arange(xs[0], xs[-1], .004); t = np.linspace(th[0], th[-1], 1121); r = sp(u, t); G = np.stack([np.broadcast_to(u[:, None], r.shape), -np.cos(t)*r, .55+np.sin(t)*r], -1)
        c.B = Surface(u, (t-np.pi/2)*K, G, False); c.t = t
        if c.B.N[500, 560, 2] < 0: c.B = Surface(u, (t-np.pi/2)*K, G, True)
        g = np.linalg.norm(np.diff(G, axis=1), axis=2); s = np.concatenate([np.zeros((len(u), 1)), np.cumsum(g, 1)], 1); h = 560
        c.sT = s-s[:, [h]]; j0 = int(np.argmin(abs(t-0))); c.sS = s-s[:, [j0]]      # skin distance from the centre line, and from the middle of the side (y < 0)
        c.vR = lambda u_: np.full(np.shape(u_), .55)
    # drawing coordinates are pixels of the unrolled view, lower (right) half, upright; they are laid on the left side and mirrored
    def _row(c, x): return np.clip(np.interp(x, c.B.u, np.arange(len(c.B.u))), 0, len(c.B.u)-1).round().astype(int)
    def flat(c, q, top=False):
        q = np.asarray(q, float); x = PX(q[:, 0]); th = TH(1122-q[:, 1]); i = c._row(x); A = c.sT if top else c.sS; return np.stack([x, [np.interp(b, c.t, A[k]) for k, b in zip(i, th)]], 1)
    def unflat(c, p, top=False):
        A = c.sT if top else c.sS; i = c._row(p[:, 0]); o = np.empty(len(p))
        for k in np.unique(i): m = i == k; o[m] = np.interp(p[m, 1], A[k], c.B.v)
        return np.stack([p[:, 0], o], 1)
    def uv(c, q): q = np.asarray(q, float); return np.stack([PX(q[:, 0]), (TH(1122-q[:, 1])-np.pi/2)*K], 1)
    def side(c, p):        # (x, z) on the left side to (u, v)
        p = np.asarray(p, float); i = c._row(p[:, 0]); J = (c.t > -.5) & (c.t < 1.15); z = c.B.G[:, J, 2]; v = c.B.v[J]; return np.stack([p[:, 0], [np.interp(b, np.maximum.accumulate(z[k]), v) for k, b in zip(i, p[:, 1])]], 1)
    def lay(c, f, top=False, lift=0., mirror=True, mat='gold', obj='Ornament'):
        P, F, C = f.get(); uv = c.unflat(P[:, :2], top); X, N = c.B.at(uv), c.B.at(uv, 'N'); V = X+N*(P[:, 2:]+lift); n = vertex_normals(V, F)
        if np.sum(n*N, 1).mean() < 0: F = F[:, ::-1]; n = -n
        c.S.add(obj, mat, V, F, n, np.stack([(P[:, 0]+P[:, 1]*.37)*3, .04+.92*C], 1), mirror)
Poly = sg.Polygon; mir = lambda a: np.asarray(a)*[1, -1]
def dense(p, n=200): return resample(np.vstack([p, p[:1]]), n)[:-1]
def outline(c, q, r): return dense(rounded(c.uv(q), r))
def body(c):
    B, S = c.B, c.S
    door = outline(c, [(686, 852), (804, 768), (838, 760), (1060, 763), (1070, 850)], [.02, .05, .05, .012, .015]); quart = outline(c, [(1084, 850), (1076, 765), (1122, 772), (1208, 826), (1196, 836)], [.015, .012, .06, .03, .02])
    wr = [(596, 561), (600, 700), (612, 790), (646, 838), (783, 748), (776, 690), (773, 561)]; half = c.uv(wr); w = np.vstack([half[1:-1], mir(half[1:-1])[::-1]]); wind = dense(rounded(w, [.3, .15, .05, .04, .25, .25, .04, .05, .15, .3]))
    rr = c.uv([(1320, 735), (1562, 795)]); rear = dense(rounded(np.vstack([rr, mir(rr)[::-1]]), .05)); c.W = dict(door=door, quart=quart, wind=wind, rear=rear); holes = []
    for k, e in c.W.items():
        ps = [Poly(e).buffer(0)]; ps += [Poly(mir(e)).buffer(0)] if k in ('door', 'quart') else []; holes += ps
        for p in ps:
            V, F, N, q = B.panel(p.buffer(.004), (.04, .04), 0, .006); g = V[:, [0, 2]] if k in ('door', 'quart') else V[:, :2]; lo = g.min(0); S.add('Glass', 'glass_'+('side' if k in ('door', 'quart') else k), V, F, N, (g-lo)/(g.max(0)-lo) if k in ('wind', 'rear') else (g-[1.9, .9])/[1.35, .40])
            e_ = dense(np.array(p.buffer(.005).exterior.coords)[:-1], 220); c.rail(B.at(e_)+B.at(e_, 'N')*.002, .0068, closed=True, mirror=False)
    arches = []
    for cx, cz, r in ARCHES:
        t = np.linspace(-.62, np.pi+.62, 110); a = np.stack([cx+r*np.cos(t), cz+r*np.sin(t)], 1); u = c.side(a); lo = B.v[0]-.05; arches += [Poly(np.vstack([[u[0, 0], lo], u, [u[-1, 0], lo]])).buffer(0)]; arches += [shapely.transform(arches[-1], mir)]
        e, n = B.at(u), B.at(u, 'N'); c.rail(e-n*.004, .0055, 'paintplain', 'Body'); q = np.stack([e-n*.004, e*[1, 0, 1]+[0, -.55, 0]], 1); m = len(e); V = q.reshape(-1, 3); F = grid_faces(m, 2); N = vertex_normals(V, F)
        if np.sum((np.array([cx, 0, cz])-V)*N) < 0: F, N = F[:, ::-1], -N
        S.add('Body', 'black', V, F, N, None, True); S.add('Body', 'black', np.vstack([e*[1, 0, 1]+[0, -.55, 0], [[cx, -.55, .2]]]), np.array([[i, i+1, m] for i in range(m-1)]), np.tile([0, -1., 0], (m+1, 1)), None, True)
    g = .0022; ln = lambda q: sg.LineString(c.uv(q)).buffer(g, cap_style=2); bands = []
    for q in ([(684, 860), (640, 885), (630, 930), (630, 1080)], [(1078, 860), (1106, 895), (1112, 935), (1100, 1040), (1090, 1080)], [(60, 838), (200, 822), (400, 815), (590, 818), (612, 800)]):
        k = spline(q, 60); bands += [ln(k)]; bands += [shapely.transform(bands[-1], mir)]
    bands += [ln([(1622, 310), (1622, 812)]), ln([(1622, 812), (1710, 812)]), ln([(1622, 310), (1710, 310)])]
    sill = c.side(np.stack([np.linspace(0, 4.7, 200), np.full(200, .150)], 1)); D = Poly(np.vstack([sill, mir(sill)[::-1]])).intersection(sg.box(.02, -3, 4.7, 3))
    (qn, _), (qt, _) = endcaps.cut(c); front = np.vstack([[(qn[0, 0], -.02)], qn, [(qn[-1, 0], 3), (-1, 3), (-1, -.02)]]); k = int(np.argmin(np.abs(qt[:, 1]-qt[:, 1].min()))); j0 = int(np.argmax(c.ET.at(c.ET_h)[:, 2] >= .9299)); back = np.vstack([[(4.600, -.02), (4.600, .90), (4.615, .955), (4.655, .992), (4.685, 1.005)], qt[j0:], [(qt[-1, 0], 3), (6, 3), (6, -.02)]])
    for q in (front, back): q = Poly(q).buffer(0); D = D.difference(q).difference(shapely.transform(q, mir))
    D = max(getattr(D, 'geoms', [D]), key=lambda g: g.area)
    c.skin = D; c.skin2 = D
    lowfront = Poly(c.side([(0, .0), (.60, .0), (.60, .335), (.30, .30), (0, .28)])).buffer(0) if 0 else None
    D2 = D.difference(so.unary_union(holes+arches+bands))
    for p in getattr(D2, 'geoms', [D2]):
        if p.area > 2e-3: V, F, N, uv = B.panel(p.simplify(.0002), (.03, .03), .014); paint2(c, V, F, N, uv)
    dk = D.buffer(-.002).difference(so.unary_union(holes+arches))
    for p in getattr(dk, 'geoms', [dk]):
        if p.area > 1e-2: V, F, N, uv = B.panel(p.simplify(.003), (.08, .08), 0, .0165); S.add('Body', 'black', V, F, N); k = np.all((uv[F][:, :, 0] > 1.45) & (uv[F][:, :, 0] < 4.2), 1); S.add('Cabin', 'black', V-N*.004, F[k][:, ::-1], -N)
def paint2(c, V, F, N, uv):
    tp = np.abs(N[F][:, :, 2]).mean(1) > .80; tp |= V[F][:, :, 2].max(1) > 1.04
    for m, k in ((tp, 'top'), (~tp, 'side')):
        if m.any(): idx, inv = np.unique(F[m], return_inverse=True); X = V[idx]; c.S.add('Body', 'paint', X, inv.reshape(-1, 3), N[idx], sheet(X, k))
def lotus(R=.07, h=.02):
    """An open lotus seen from the front, as in the pictures: three rows of pointed petals over a pair of leaves."""
    o = Flat()
    for row, (n, sp, L, W, z) in enumerate(((7, 2.9, 1.0, .30, 0), (6, 2.1, .88, .28, .35), (5, 1.35, .74, .27, .7))):
        r = Flat()
        for a in np.linspace(-sp, sp, n)/2: petal(r, (-.25*R, 0), a, R*1.25*L*(1-.12*abs(a)), R*W, h, 16, 9)
        P, F, C = r.get(); P[:, 2] += h*z; o.add(P, F, C)
    for s in (1, -1): leaf(o, clothoid((-.25*R, s*R*.1), s*1.75, R*1.2, -s*2/R*.3, -s*5/R*.3, 1.2, 36), R*.24, h, 5)
    b = Flat(); dome(b, (-.25*R, 0), R*.16, h*.8); P, F, C = b.get(); o.add(P+[0, 0, h*.7], F, C); return o
def gilding(c):
    up = np.pi/2; f = Flat(); X = lambda *q: c.flat(q); r = lambda q, *a, **k: rinceau(f, X(*q), *a, **k)
    def L(p, R, h): f.merge(lotus(R, h), X(p)[0], up)
    # front wing
    L((347, 903), .082, .020)
    r([(322, 896), (285, 898), (245, 912), (205, 935), (165, 940), (138, 925)], 0.0178, 0.0179, end=-1, curl=0.055, leaves=6, size=.062, seed=1); r([(372, 896), (410, 899), (455, 912), (500, 932), (545, 938), (580, 920)], 0.0178, 0.0179, end=1, curl=0.055, leaves=6, size=.062, seed=2)
    r([(240, 914), (215, 940), (200, 975), (185, 1000)], 0.0125, 0.0134, end=-1, curl=0.034, leaves=4, size=.046, seed=3)
    # behind the front wheel
    r([(606, 955), (580, 978), (545, 985), (515, 965)], 0.0139, 0.0146, end=-1, curl=0.039, leaves=5, size=.050, seed=7); spray(f, X((562, 1062))[0], up, .135, .016, seed=6); spray(f, X((540, 1075))[0], up+.9, .09, .013, seed=8)
    # rear haunch
    L((1365, 882), .088, .022)
    r([(1338, 875), (1300, 878), (1260, 893), (1222, 918), (1178, 930), (1142, 918)], 0.0191, 0.0190, end=-1, curl=0.061, leaves=7, size=.066, seed=9); r([(1392, 875), (1430, 880), (1475, 897), (1520, 916), (1565, 920), (1600, 905)], 0.0191, 0.0190, end=1, curl=0.056, leaves=7, size=.066, seed=10)
    r([(1228, 914), (1210, 945), (1180, 968), (1155, 965)], 0.0125, 0.0146, end=-1, curl=0.034, leaves=4, size=.048, seed=12); r([(1522, 917), (1535, 948), (1560, 980), (1600, 1000), (1640, 1000)], 0.0139, 0.0157, end=1, curl=0.044, leaves=6, size=.054, seed=11); spray(f, X((1612, 1022))[0], -.3, .07, .011, seed=14)
    # ahead of the rear wheel
    r([(1120, 1052), (1142, 1015), (1150, 985), (1140, 955)], 0.0145, 0.0157, end=-1, curl=0.041, leaves=7, size=.056, seed=13); spray(f, X((1168, 1010))[0], up, .085, .013, seed=15); r([(1135, 1060), (1165, 1045), (1195, 1020)], 0.0106, 0.0134, end=1, curl=0.032, leaves=4, size=.042, seed=16)
    # roof pillar
    spray(f, X((1300, 790))[0], 2.6, .10, .015, seed=17); spray(f, X((1305, 788))[0], -.2, .09, .014, seed=18); r([(1310, 790), (1345, 800), (1385, 812), (1425, 818)], 0.0125, 0.0146, end=-1, curl=0.034, leaves=6, size=.050, seed=19); r([(1288, 785), (1265, 775), (1248, 785)], 0.0119, 0.0134, end=1, curl=0.032, leaves=3, size=.045, seed=20)
    c.lay(f)
    # ---- top
    f = Flat(); m = Flat(); T = lambda *q: c.flat(q, True); rt = lambda q, *a, **k: rinceau(m, T(*q), *a, **k); f.merge(cartouche(.155, .026), T((112, 561))[0], np.pi); leaf(f, clothoid(T((165, 561))[0], 0, .30, 0, .01, 1, 40), .030, .022, 8)
    rt([(95, 600), (82, 650), (86, 700), (115, 735), (165, 745), (225, 765), (290, 782), (345, 790)], 0.0185, 0.0202, end=-1, curl=0.054, leaves=10, size=.070, seed=21); rt([(90, 590), (115, 620), (150, 640)], 0.0145, 0.0179, end=1, curl=0.049, leaves=5, size=.058, seed=22)
    leaf(m, clothoid(T((425, 790))[0], .2, .12, -2, -9), .026, .016, 6); leaf(m, clothoid(T((425, 790))[0], .9, .09, -3, -12), .020, .014, 5); rt([(345, 838), (400, 842), (460, 836), (520, 830)], 0.0079, 0.0112, end=0, leaves=6, size=.034, seed=33)
    for a, b, z, s in ((128, 848, .2, .050), (135, 792, 1.2, .038), (822, 712, .4, .042), (1215, 705, 2.6, .042), (1608, 640, up, .042), (1610, 783, up, .036), (1690, 798, .5, .045)): spray(m, T((a, b))[0], z, s, .009, seed=int(a))
    for a, R, an in ((838, .115, 0), (1030, .10, np.pi), (1225, .115, np.pi)): f.merge(crest(R, .019), T((a, 561))[0], an)
    for a, b in ((880, 1000), (1060, 1180)): stem(f, resample(T((a, 561), (b, 561)), 60), .010, .010, .014); [leaf(f, clothoid(T((x, 561))[0], s*.35, .11, -s*1, -s*5), .020, .014, 5) for x in range(a, b-30, 36) for s in (1, -1)]
    rt([(980, 575), (1000, 600), (1040, 604)], 0.0106, 0.0134, end=1, curl=0.029, leaves=3, size=.040, seed=35); rt([(1080, 575), (1060, 600), (1030, 604)], 0.0106, 0.0134, end=-1, curl=0.027, leaves=3, size=.038, seed=36)
    P, F, C = m.get(); f.add(P, F, C); f.add(P*[1, -1, 1], F[:, ::-1], C); c.lay(f, True, mirror=False)
def front(c):
    """A crisp gold grille with a lit fleur-de-lis, in the frame of Tripo's nose."""
    S = c.S; d = np.load(WORK+'end_nose.npz'); yg, zg = np.linspace(-.6, .6, 241), np.linspace(.2, .8, 121); Y, Z = np.meshgrid(yg, zg, indexing='ij')
    grille = rounded([(-.405, .708), (.405, .708), (.452, .50), (.348, .312), (-.348, .312), (-.452, .50)], .025); c.grille = Poly(grille)
    y, z = np.meshgrid(d['ys'], d['zs'], indexing='ij'); m = shapely.contains_xy(c.grille.buffer(-.02), y, z) & np.isfinite(d['D']); q = lambda y, z: np.stack([y*0+1, abs(y), y*y, z, z*z, abs(y)*z], -1); A, b = q(y[m], z[m]), d['D'][m]; w = np.ones(len(b))
    for _ in range(12): k = np.linalg.lstsq(A*w[:, None], b*w, rcond=None)[0]; r = b-A@k; w = np.where(r > 0, 1, .35)*(abs(r) < .04)
    Xf = q(Y, Z)@k; Xf = gaussian_filter1d(Xf, 4, axis=0); print('grille depth spread', np.percentile(r, [5, 50, 95]).round(4)); face_ = Surface(yg, zg, np.stack([Xf-.004, Y, Z], -1), True); on = lambda sf: (lambda p: (sf.at(p), sf.at(p, 'N')))
    if face_.N[120, 60, 0] > 0: face_ = Surface(yg, zg, face_.G, False)
    V, F, N, uv = face_.panel(c.grille, (.03, .03), 0, .006); S.add('Body', 'black', V, F, N); e = resample(np.vstack([grille, grille[:1]]), 200)[:-1]; X, N = on(face_)(e); c.rail(X+N*.004, .0095, closed=True, mirror=False)
    fl = Flat(); G = sg.Polygon(grille).buffer(-.012)
    w, h = .0098, .016
    half = Flat(); rng = np.random.default_rng(11); HG = sg.Polygon(grille).buffer(-.008).intersection(sg.box(.0, 0, 1, 1)).difference(sscale(sg.Point(0, .545).buffer(.10), 1.25, 1.35)); cs = []
    for r, tries in ((.072, 900), (.058, 900), (.046, 1200), (.036, 1500), (.027, 2000), (.019, 2500), (.013, 2500)):      # pack volutes, big ones first
        rm = HG.buffer(-r); 
        if rm.is_empty: continue
        q = np.column_stack([rng.uniform(0, .48, tries), rng.uniform(.31, .72, tries)]); q = q[shapely.contains_xy(rm, q[:, 0], q[:, 1])]
        if r > .05: q = q[np.argsort(q[:, 0]*.2+rng.uniform(0, .1, len(q)))]
        for p in q:
            if all(np.hypot(*(p-o[0])) > (r+o[1])*.96 for o in cs): cs.append((p, r))
    for i, (p, r) in enumerate(cs):
        near = min((o for o in cs if o[1] > r or o is cs[0]), key=lambda o: np.hypot(*(p-o[0]))-o[1], default=None); d = p-np.array([0, .31]) if near is None or near[0] is p else p-near[0]; a0 = np.arctan2(-d[1], -d[0]); sg_ = 1 if i % 2 else -1
        tt = np.linspace(0, 1, max(26, int(r*1100))); tu = 1.9 if r > .03 else 1.3; rr_ = r*(1-.80*tt**.85); aa = a0+sg_*2*np.pi*tu*tt; Q = p+np.stack([rr_*np.cos(aa), rr_*np.sin(aa)], 1); ww = w*(.62+.5*r/.07)
        T0 = unit(Q[0]-Q[1]); e = Q[0]+np.stack([T0*x*r*.9+unit(Q[0]-p)*x*x*r*.5 for x in np.linspace(1, .1, 8)]); Q = np.vstack([e, Q]); stem(half, Q, ww, ww*.62, h, m=7); dome(half, Q[-1], ww*1.7, h*1.1, 10, 5)
        if r > .03:
            for f_ in (.16, .34, .55): j = int(f_*len(Q)); T = unit(Q[j+1]-Q[j]); aa = np.arctan2(T[1], T[0]); leaf(half, clothoid(Q[j], aa-sg_*.5, r*.95, sg_*3, sg_*14, 1, 20), r*.17, h*.95, 4, m=7)
    P, F, C = half.get(); ctr = P[F].mean(1); F = F[shapely.contains_xy(G, ctr[:, 0], ctr[:, 1]) & ~shapely.contains_xy(sscale(sg.Point(0, .545).buffer(.10), 1.2, 1.3), ctr[:, 0], ctr[:, 1]) & (ctr[:, 0] > .001)]; H = Flat(); H.add(P, F, C); H.add(P*[-1, 1, 1], F[:, ::-1], C)
    c.gold(H, on(face_), 0, False)   # the grille is flat; the bumper below it is not
    t = np.linspace(0, 1, 30)
    X, N = on(face_)(np.array([[0, .312], [0, .40]])); c.rail(X, .007, mirror=False)
    # fleur-de-lis as a lit outline
    k = .195; cen = np.array([0, .545]); mid = np.array([(0, .62), (.07, .40), (.115, .24), (.085, .06), (.045, -.10), (.0, -.10)]); mid = np.vstack([mid, mid[::-1][1:]*[-1, 1]])
    wing = np.array([(.06, -.10), (.11, .05), (.19, .21), (.32, .27), (.43, .18), (.44, .02), (.36, -.07), (.31, -.01), (.33, .07), (.27, .10), (.20, .0), (.15, -.10)]); foot = np.array([(0, -.20), (.055, -.20), (.10, -.33), (.045, -.40), (0, -.56)]); foot = np.vstack([foot, foot[::-1][1:]*[-1, 1]]); bar = rounded([(-.24, -.11), (.24, -.11), (.24, -.19), (-.24, -.19)], .03)
    for sh in (spline(mid[:-1], 70, True), spline(wing, 70, True), spline(wing*[-1, 1], 70, True), spline(foot[:-1], 60, True), bar):
        X, N = on(face_)(sh*k*1.22+cen); c.rail(X+N*.024, .0055, 'glow_ice', 'Lights', True, False, 8); p = Poly(sh*k*1.22+cen).buffer(0)
        for pp in getattr(p, 'geoms', [p]): V, F, N, uv = face_.panel(pp, (.01, .01), 0, -.020); S.add('Lights', 'glow_mid', V, F, N)
    p = sg.Point(0, .545).buffer(.145); V, F, N, uv = face_.panel(sscale(p, .82, 1.0), (.02, .02), 0, -.008); S.add('Lights', 'black', V, F, N)
up_ = np.pi/2
def side_parts(c):
    """Engraved gold sills with a lit window, round badge, handles, marker lamps, scoop, wipers."""
    S, B = c.S, c.B
    pl = rounded([(1.405, .158), (3.265, .158), (3.265, .345), (3.12, .335), (3.00, .40), (2.86, .33), (2.80, .238), (1.76, .238), (1.66, .32), (1.60, .42), (1.405, .44)], .025, 6); p = Poly(c.side(resample(np.vstack([pl, pl[:1]]), 300)[:-1])).buffer(0)
    V, F, N, uv = B.panel(p, (.03, .03), .022, -.012, edge=.004); S.add('Trim', 'plate', V, F, N, V[:, [0, 2]]*4, True); q = resample(np.vstack([pl, pl[:1]]), 320)[:-1]; u = c.side(q); c.rail(B.at(u)+B.at(u, 'N')*.012, .0062, closed=True)
    f = Flat(); band(f, 1.78, 2.02, .168, .228, .007); band(f, 2.60, 2.82, .168, .228, .007); spray(f, (1.50, .19), up_, .165, .016); spray(f, (1.60, .19), up_-.5, .12, .013, seed=4); spray(f, (1.45, .30), up_+.1, .10, .013, seed=9); spray(f, (3.17, .19), up_, .11, .013, seed=8); rinceau(f, [(3.25, .19), (3.20, .27), (3.24, .32)], .008, .011, end=1, curl=.024, leaves=3, size=.04, seed=3)
    P, F, C = f.get(); F = F[(P[F][:, :, 1].min(1) > .160)]; u = c.side(P[:, :2]); X, N = B.at(u), B.at(u, 'N'); V = X+N*(P[:, 2:]+.011); n = vertex_normals(V, F); s = np.sum(n*N, 1).mean() > 0; S.add('Ornament', 'gold', V, F if s else F[:, ::-1], n if s else -n, np.stack([(P[:, 0]+P[:, 1]*.37)*3, .04+.92*C], 1), True)
    win = [(2.05, .178), (2.57, .178), (2.57, .218), (2.05, .218)]; lo = np.min(win, 0); sz = np.ptp(win, 0); p = Poly(c.side(dense(rounded(win, .004, 4), 100))); V, F, N, uv = B.panel(p, (.03, .03), .004, -.016)
    for s in (1, -1): a = (V[:, 0]-lo[0])/sz[0]; S.add('Lights', 'sillscreen', V*[1, s, 1], F if s > 0 else F[:, ::-1], N*[1, s, 1], np.stack([a if s > 0 else 1-a, (V[:, 2]-lo[1])/sz[1]], 1))
    a, b = 2.985, .285; o = B.at(c.side([[a, b]]))[0]; y = o[1]-.010; pr = [(.001, -.028), (.060, -.026), (.066, -.030), (.072, -.034), (.088, -.034), (.100, -.026), (.104, -.010), (.104, .03)]
    for lo_, hi, mt in ((0, 2, 'badge'), (1, 8, 'gold')):
        V, F = lathe(pr[lo_:hi], 72, (a, y, b)); N = vertex_normals(V, F); F, N = (F, N) if N[:, 1].mean() < 0 else (F[:, ::-1], -N); S.add('Trim', mt, V, F, N, np.stack([.5+.5*(V[:, 0]-a)/.060, .5+.5*(V[:, 2]-b)/.060], 1) if mt == 'badge' else np.stack([V[:, 0]*3, np.full(len(V), .85)], 1), True)
    def pad(q, r, mat, h, obj='Trim', grow=0): p = Poly(dense(rounded(c.uv(q), r, 5), 60)).buffer(grow); V, F, N, uv = B.panel(p, (.02, .02), h, -h, edge=.002); S.add(obj, mat, V, F, N, np.column_stack([V[:, 0]*3, np.full(len(V), .8)]), True)
    pad([(1002, 888), (1075, 888), (1073, 899), (1005, 899)], .010, 'gold', .016); pad([(1056, 908), (1064, 908), (1064, 916), (1056, 916)], .008, 'gold', .005)
    for a0, a1, b0, b1 in ((118, 172, 964, 979), (1645, 1700, 938, 956)): r = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]; pad(r, .007, 'darkmetal', .005, grow=.009); pad(r, .006, 'lamp_amber', .010, 'Lights')
    for s in (1, -1):
        q = spline([(596, 561-s*100), (604, 561-s*30+20), (612, 561+s*70)], 40); u = c.uv(q); c.rail(B.at(u)+B.at(u, 'N')*.012, .005, 'black', mirror=False, n=6)
    lip_and_plate(c)
    spoiler(c)
    scoop(c, lambda x: np.interp(x, B.u, B.G[:, 560, 2])+.003)
def lip_and_plate(c):
    """Clean scrolls and a shell on Tripo's front lip, and a readable number plate."""
    S = c.S
    def skin(nm, yr, zr, sg_):
        d = np.load(f'{WORK}end_{nm}.npz'); D, M = d['D'], d['M']; iy = (d['ys'] > yr[0]) & (d['ys'] < yr[1]); iz = (d['zs'] > zr[0]) & (d['zs'] < zr[1]); D = D[np.ix_(iy, iz)]; w = np.isfinite(D)*(~M[np.ix_(iy, iz)]+.02); med = np.nanmedian(D, 1, keepdims=True); w = w*(np.abs(np.nan_to_num(D-med, nan=9)) < .10); A = np.nan_to_num(D)*w
        A = A+A[::-1]; w = w+w[::-1]; E = gaussian_filter(A, (9, 5))/np.maximum(gaussian_filter(w, (9, 5)), 1e-6); y, z = d['ys'][iy], d['zs'][iz]; Y, Z = np.meshgrid(y, z, indexing='ij'); s = Surface(y, z, np.stack([E, Y, Z], -1), True); return s if s.N[len(y)//2, len(z)//2, 0]*sg_ > 0 else Surface(y, z, s.G, False)
    lip = skin('nose', (-.86, .86), (.13, .29), -1); on = lambda p: (lip.at(p)+lip.at(p, 'N')*.004, lip.at(p, 'N')); f = Flat(); f.merge(lotus(.060, .016), (0, .195), -np.pi/2); f.merge(lotus(.034, .012), (0, .205), np.pi/2)
    for s in (1, -1):
        g = Flat(); rinceau(g, [(.05, .195), (.10, .175), (.16, .19), (.21, .205)], .0075, .010, end=-1, curl=.022, leaves=4, size=.034, seed=5); rinceau(g, [(.74, .185), (.67, .205), (.60, .185), (.52, .175), (.46, .195)], .0105, .014, end=-1, curl=.032, leaves=6, size=.046, seed=7); rinceau(g, [(.27, .185), (.33, .20), (.38, .19)], .006, .009, end=1, curl=.018, leaves=3, size=.028, seed=6)
        P, F, C = g.get(); f.add(P*[s, 1, 1], F if s > 0 else F[:, ::-1], C)
    c.gold(f, on, 0, False)
    d = np.load(WORK+'end_tail.npz'); y, z = np.meshgrid(d['ys'], d['zs'], indexing='ij'); m = (abs(y) < .15) & (abs(z-.483) < .05) & np.isfinite(d['D']); k = np.polyfit(z[m], d['D'][m], 1); r = np.percentile(d['D'][m]-np.polyval(k, z[m]), 98); X = lambda q: np.polyval(k, q)+max(r, 0)+.003; a, b0, b1 = .176, .417, .549; print('plate', k.round(3), r.round(4))
    q = np.array([[X(z_)+o, y_, z_] for o in (0, -.03) for y_, z_ in ((-a, b0), (a, b0), (a, b1), (-a, b1))]); S.add('Lights', 'screen', q[:4], np.array([[0, 1, 2, 3]]), np.tile(unit(np.array([1., 0, -k[0]])), (4, 1)), np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])); c.plate('Body', 'black', q, np.array([[1, 0, 4, 5], [2, 1, 5, 6], [3, 2, 6, 7], [0, 3, 7, 4]])); e = resample(np.vstack([q[:4], q[:1]]), 80)[:-1]; c.rail(e, .005, 'darkmetal', closed=True, mirror=False)
def spoiler(c):
    """A ducktail with the profile of Tripo's, which was torn: one closed wedge across the tail, with the leaf shield on its back."""
    t = np.linspace(-1, 1, 241); ys = .838*(1.5*t-.5*t**3); e = np.sqrt(np.clip(1-np.abs(ys/.838)**9, 0, 1)); sec = np.array([(4.50, .935), (4.572, .945), (4.60, .955), (4.66, .986), (4.735, 1.029), (4.743, 1.031), (4.749, 1.027), (4.750, 1.019), (4.726, .958), (4.702, .895), (4.699, .872), (4.66, .860), (4.50, .860)])
    sec = np.vstack([resample(sec[a:b], n)[:-1] for a, b, n in ((0, 3, 6), (2, 5, 8), (4, 8, 7), (7, 11, 12), (10, 13, 6))]+[sec[-1:]]); n = len(sec); M_ = len(ys); drop = PchipInterpolator([0, .4, .6, .75, .838], [0, .002, .006, .012, .020])(np.abs(ys)); V = np.stack([np.broadcast_to(sec[:, 0], (M_, n))-np.clip(sec[:, 0]-4.56, 0, 1)*.35*(1-e[:, None]), np.broadcast_to(ys[:, None], (M_, n)), np.where(sec[:, 1] > .935, .935+(sec[:, 1]-.935)*(.08+.92*e[:, None]), .935+(sec[:, 1]-.935)*(.05+.95*e[:, None]))-drop[:, None]], -1)
    P = V.reshape(-1, 3); F = orient(P, grid_faces(M_, n, False, True)); Vs, Fs, N = split_hard(P, F, 30); c.S.add('Body', 'paint', Vs, np.vstack([Fs[:, :3], Fs[:, [0, 2, 3]]]), N, sheet(Vs, 'top')*[1, 1])
    for k, s in ((0, -1), (M_-1, 1)): q = np.vstack([V[k], V[k].mean(0)]); m = np.arange(n); f = np.stack([m, (m+1) % n, np.full(n, n)], 1); nn = np.cross(q[f[0, 1]]-q[f[0, 0]], q[f[0, 2]]-q[f[0, 0]]); c.S.add('Body', 'paint', q, f if nn[1]*s > 0 else f[:, ::-1], np.tile([0., s, 0], (n+1, 1)), sheet(q, 'side'))
    edge = np.stack([4.746-.186*.35*(1-e), ys, .935+(1.030-.935)*(.08+.92*e)-drop], 1)[8:-8]; c.rail(edge, .0035, mirror=False)
    xb = lambda z: np.interp(z, [.80, .872, .895, 1.027, 1.10], [4.722, 4.716, 4.706, 4.752, 4.752]); f = Flat(); f.merge(cartouche(.088, .020), (0, .935), np.pi/2); f.merge(lotus(.050, .014), (0, .885), -np.pi/2)
    for s in (1, -1): g = Flat(); rinceau(g, [(.07, .955), (.13, .985), (.20, .965), (.26, .935), (.30, .935)], .0095, .012, end=1, curl=.022, leaves=6, size=.040, seed=2); P, F, C = g.get(); f.add(P*[s, 1, 1], F if s > 0 else F[:, ::-1], C)
    c.gold(f, lambda p: (np.column_stack([xb(p[:, 1])+.003, p]), np.tile(unit(np.array([1., 0, -.30])), (len(p), 1))), 0, False)
def scoop(c, hz):
    quad = lambda V, F: np.vstack([F[:, :3], F[:, [0, 2, 3]]])
    xs = np.array([.72, .735, .78, .90, 1.12, 1.30, 1.375, 1.395]); hh = np.array([.97, 1, 1.0, 1.0, 1, 1, .97, .9]); w = np.array([.262, .272, .276, .274, .268, .260, .250, .24]); xx = np.linspace(xs[0], xs[-1], 40); H = PchipInterpolator(xs, hh)(xx); W = PchipInterpolator(xs, w)(xx)
    t = np.linspace(0, np.pi, 41); cs, sn = np.cos(t), np.sin(t); pr = np.stack([np.sign(cs)*np.abs(cs)**.38, sn**.45], 1); V = []; zt = 1.035+.018*ease((xx-.72)/.6); print('scoop height', (zt[0]-hz(.72)).round(3))
    for x, h_, w_, z_ in zip(xx, H, W, zt): z0 = hz(x)-.02; V.append(np.column_stack([np.full(41, x), pr[:, 0]*w_, z0+(z_*h_+(1-h_)*z0-z0)*pr[:, 1]]))
    V = np.array(V); mz = V[0][:, 2].min(); inn = lambda k, dx: np.column_stack([np.full(41, xx[0]+dx), V[0][:, 1]*k, mz+.012+(V[0][:, 2]-mz)*(k-.10)]); allv = np.concatenate([inn(.85, .10)[None], inn(.86, .012)[None], inn(.90, -.003)[None], inn(.96, -.005)[None], V, (V[-1]*[1, .9, 1])[None], (V[-1]*[1, .88, 1]+[-.08, 0, -.012])[None]]); m = len(allv)
    F = grid_faces(m, 41); P = allv.reshape(-1, 3); N = vertex_normals(P, F); F = F if N[20*41+20, 2] > 0 else F[:, ::-1]; Vs, Fs, N = split_hard(P, F, 40); c.S.add('Body', 'paint', Vs, quad(Vs, Fs), N, sheet(Vs, 'top'))
    zm = (1.035+hz(.72))/2+.004; v, f = box((.83, 0, zm), (.01, .48, .11)); c.plate('Body', 'black', v, f); a, b, x = .165, .027, .775
    c.S.add('Lights', 'scoopgrid', np.array([[x, -a, zm-b], [x, a, zm-b], [x, a, zm+b], [x, -a, zm+b]]), np.array([[0, 3, 2, 1]]), np.tile([-1., 0, 0], (4, 1)), np.array([[1, 0], [0, 0], [0, 1], [1, 1]])); v, f = box((1.34, 0, 1.0), (.02, .40, .06)); c.plate('Body', 'black', v, f); e = inn(.93, -.006); c.rail(e, .0045, closed=True, mirror=False)
    f = Flat()
    for s in (1, -1): g = Flat(); rinceau(g, [(1.33, .13), (1.21, .16), (1.08, .12), (.96, .14)], .009, .012, end=1, curl=.030, leaves=6, size=.050, seed=31); P, F, C = g.get(); f.add(P*[1, s, 1], F if s > 0 else F[:, ::-1], C)
    c.gold(f, lambda p: (np.column_stack([p, 1.034+.018*ease((p[:, 0]-.72)/.6)]), np.tile([0, 0, 1.], (len(p), 1))), 0, False)
def cartouche(R=.14, h=.024):
    """The broad leaf shield on the hood: a ridge leaf down the middle and folded leaves to each side. Points along +a."""
    o = Flat()
    for s in (1, -1):
        for a, z, w, b, k in ((2.3, .85, .20, -5, .5), (1.75, .95, .22, -4, .6), (1.2, .95, .23, -3, .7), (.72, 1.0, .22, -2.2, .85), (.32, 1.08, .20, -1.2, 1.0)): q = Flat(); leaf(q, clothoid((-.1*R, s*R*.06), s*a, R*z, s*b/R*.12, s*b/R*.45, 1.2, 40), R*w, h*.9, 4, m=13); P, F, C = q.get(); P[:, 2] += h*.35*k; o.add(P, F, C)
        Q = clothoid((-R*.25, s*R*.10), s*2.3, R*2.2, -s*.5/R, -s*6.5/R, 1.5, 70); stem(o, Q, R*.085, R*.045, h*.95); dome(o, Q[-1], R*.08, h*1.1)
    q = Flat(); leaf(q, clothoid((-.55*R, 0), 0, R*1.9, 0, .01, 1, 50), R*.20, h*1.0, 4, tip=.1, m=13); P, F, C = q.get(); P[:, 2] += h*.5; o.add(P, F, C); return o
def flat_ends(c):      # the paint routine wants a nose and a tail surface, even though Tripo's ends carry their own colours
    c.nose, c.tail = c.EN.S, c.ET.S
def run(c):
    flat_ends(c)
    for nm, (cx, R), tw in (('Front', shape.WF, .285), ('Rear', shape.WR, .325)):
        for s, sd in ((-1, 'Left'), (1, 'Right')): P_.wheel(c, f'Wheel_{nm}{sd}', cx, R, tw, .997, s)
    k = len(c.S.parts); P_.cabin(c)
    for i in range(k, len(c.S.parts)): o, m, V, F, N, uv = c.S.parts[i]; V = V+np.stack([np.full(len(V), .10), 0*V[:, 1], .09*ease((V[:, 2]-.25)/.5)], 1); c.S.parts[i] = (o, m, V, F, N, uv)
def graft(c):
    """Tripo's own nose, tail, mirrors and lower corners, where the drawn body does not reach. Its paint is pulled on to the clean surface at the joints."""
    R = WORK; S = np.load(R+'smooth.npz'); d = np.load(R+'mesh.npz'); T = d['T']; UV = d['uv'].reshape(-1, 3, 2); V = S['V']*[-1, -1, 1]+[2.4, .0098, 0]; CN = S['CN'].reshape(-1, 3, 3)*[-1, -1, 1]
    th = np.arctan2(V[:, 2]-.55, -V[:, 1]); th = np.where(th < -np.pi/2, th+2*np.pi, th); r = np.hypot(V[:, 1], V[:, 2]-.55); uv = np.stack([V[:, 0], (th-np.pi/2)*K], 1)
    on = (th > c.t[0]) & (th < c.t[-1]); A, N = c.B.at(uv), c.B.at(uv, 'N'); off = np.sum((V-A)*N, 1)
    sk = c.skin2.buffer(0); inside = shapely.contains_xy(sk, uv[:, 0], uv[:, 1]) & on; near = on & (np.abs(off) < .045); dist = shapely.distance(sk, shapely.points(uv)); k = np.where(near & (np.abs(off) < .03), np.clip(1-dist/.05, 0, 1), 0); k = k*k*(3-2*k)
    V2 = V-N*(off*k+.0025*np.clip(k*8-7, 0, 1)*inside)[:, None]; C = V[T].mean(1); x, z, ay = C[:, 0], C[:, 2], np.abs(C[:, 1])
    zone = (x < .62) & ((x < .30) | (z < .37)) | (x > 4.34) | (x > 4.0) & (z < .37) & (ay > .6) | (x > 1.93) & (x < 2.20) & (ay > .78) & (z > .90)
    gone = inside & (near | (np.abs(off) < .16) & ((V[:, 0] < .62) & (V[:, 2] > .60) | (V[:, 0] > 4.3) & (V[:, 2] > .40)))
    for e, P, nm in ((c.EN, c.noseP, 'nose'), (c.ET, c.tailP, 'tail')):      # everything the drawn nose and tail replace
        q, o = e.polar(V); a = shapely.contains_xy(P.buffer(.006), q[:, 0], q[:, 1]) & ((V[:, 0]-e.cx)*e.sg > .2)
        a &= ~((np.abs(V[:, 1]) > .78) & (V[:, 2] < .40) & (o > -.004)) if nm == 'nose' else ~((np.abs(V[:, 1]) > .80) & (V[:, 2] < .38) & (o > .004)); gone |= a
        if nm == 'tail': h = np.array(endcaps.RAIL); ln = sg.LineString(np.vstack([h[::-1]*[-1, 1], h[1:]])); gone |= (shapely.distance(ln, shapely.points(V[:, 1:])) < .024) & (np.abs(o) < .04) & (V[:, 0] > 4.3)
    gone |= (V[:, 0] < .7) & (V[:, 2] > .44) | (V[:, 0] > 4.2) & (V[:, 2] > .575)      # nothing of Tripo's is left above the lip and the tail pipes
    gone |= endcaps.under_plate(V)
    t_in = gone[T].all(1)
    wheelish = S['wheel'] | S['cut']; keep = zone & ~t_in & ~wheelish & (z > .09)
    keep &= ~((x > 4.3) & (z > .872) & (ay < .815)) & ~((x > 4.5) & (ay < .13) & (z > .80))      # the spoiler is drawn anew
    for cx, cz, rr in ARCHES: keep &= np.hypot(x-cx, z-cz) > rr*1.01
    keep &= ~(shapely.contains_xy(c.grille.buffer(-.004), C[:, 1], z) & (x < .25)); F = T[keep]; P = V2[F].reshape(-1, 3); n = CN[keep].reshape(-1, 3); kk = k[F].reshape(-1)[:, None]; n = unit(n*(1-kk)+N[F].reshape(-1, 3)*kk); u = UV[keep].reshape(-1, 2)
    # calmer reflections on the paint that stays: average the directions of nearby paint that faces roughly the same way
    from PIL import Image; from scipy.spatial import cKDTree; import os
    tx = WORK; lit = np.asarray(Image.open(tx+'tripo_emit.png').convert('L'))[::-1]; met = np.asarray(Image.open(tx+'tripo_orm.png'))[::-1][..., 2]; q = (u*len(lit)).astype(int).clip(0, len(lit)-1); pt = (lit[q[:, 1], q[:, 0]] < 12) & (met[q[:, 1], q[:, 0]] < 140); A = P[pt]; nn = n[pt]; tr = cKDTree(A); D, I = tr.query(A, k=90, distance_upper_bound=.030, workers=-1); ok = I < len(A); I = np.where(ok, I, 0); m0 = nn
    for it in range(4): cs = np.einsum('ij,ikj->ik', m0, m0[I]); wt = ok*np.exp(-(np.where(ok, D, 1)/.016)**2)*np.exp(-np.maximum(0, 1-cs)/.06); m0 = unit(np.einsum('ik,ikj->ij', wt, nn[I] if it == 0 else m0[I]))
    n = n.copy(); n[pt] = m0
    c.S.add('Ends', 'tripo', P, np.arange(len(P)).reshape(-1, 3), n, u); print('ends', keep.sum())

def build2(log=print):
    c = Hybrid(); body(c); log('body'); gilding(c); front(c); endcaps.nose(c); endcaps.tail(c); endcaps.plates(c); side_parts(c); log('gold'); run(c); graft(c); log('wheels, cabin'); return c
