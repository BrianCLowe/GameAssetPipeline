"""Small mesh toolkit: parts with their own normals and UVs, sweeps, lathes and a surface you can cut panels from."""
import bpy,  numpy as np, shapely, shapely.geometry as sg
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
from mathutils.geometry import delaunay_2d_cdt
from mathutils import Vector
unit = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)

class Scene:
    """Collects triangles and quads per (object, material)."""
    def __init__(s): s.parts = []
    def add(s, obj, mat, V, F, N=None, UV=None, mirror=False, text=False):
        """mirror adds the other side of the car; text flips the picture there so that lettering still reads forwards."""
        V = np.asarray(V, float); F = np.asarray(F, int)
        if not len(F): return
        N = vertex_normals(V, F) if N is None else np.asarray(N, float)
        UV = np.zeros((len(V), 2)) if UV is None else np.asarray(UV, float)
        s.parts.append((obj, mat, V, F, N, UV))
        if mirror: s.parts.append((obj, mat, V*[1, -1, 1], F[:, ::-1], N*[1, -1, 1], UV*[-1, 1]+[1, 0] if text else UV))

def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]])
    if F.shape[1] == 4: n = np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, 3]]-V[F[:, 1]])
    N = np.zeros_like(V)
    for k in range(F.shape[1]): np.add.at(N, F[:, k], n)
    return unit(N)

def grid_faces(nu, nv, wu=False, wv=False):
    i, j = np.meshgrid(np.arange(nu if wu else nu-1), np.arange(nv if wv else nv-1), indexing='ij'); a, b = (i+1) % nu, (j+1) % nv
    return np.stack([i*nv+j, a*nv+j, a*nv+b, i*nv+b], -1).reshape(-1, 4)

def split_hard(V, F, deg=32):
    """Flat-and-smooth normals: split vertices where faces meet at more than deg."""
    V, F = np.asarray(V, float), np.asarray(F); n = unit(np.cross(V[F[:, 2]]-V[F[:, 0]], V[F[:, -1]]-V[F[:, 1]]))
    q = {}; key = np.round(V*1e5).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    at = [[] for _ in range(inv.max()+1)]
    for f, fc in enumerate(F):
        for k, a in enumerate(fc): at[inv[a]].append((f, k))
    c = np.cos(np.radians(deg)); Vo, No = [], []; Fo = np.zeros_like(F)
    for lst in at:
        fs = np.array([a for a, _ in lst]); ns = n[fs]; M = ns@ns.T > c; seen = {}
        for r, (f, k) in enumerate(lst):
            nn = unit(ns[M[r]].sum(0)); kk = tuple(np.round(nn, 3))
            if kk not in seen: seen[kk] = len(Vo); Vo.append(V[F[f, k]]); No.append(nn)
            Fo[f, k] = seen[kk]
    return np.array(Vo), Fo, np.array(No)

def frames(P, up=None, closed=False):
    """Tangent, side and up vectors along a curve; up may be one vector or one per point."""
    T = unit(np.roll(P, -1, 0)-np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0))
    if up is None:
        a = np.array([0, 0, 1.]) if abs(T[0][2]) < .9 else np.array([1., 0, 0]); U = np.zeros_like(P); u = a
        for i in range(len(P)): u = unit(u-T[i]*(u@T[i])); U[i] = u
    else: U = np.broadcast_to(np.asarray(up, float), P.shape); U = unit(U-T*np.sum(U*T, 1, keepdims=True))
    return T, np.cross(T, U), U

def sweep(P, prof, up=None, scale=1., closed=False, cap=True):
    """Sweep a closed profile (side, up) along P. Returns V, F."""
    P = np.asarray(P, float); T, S, U = frames(P, up, closed); prof = np.asarray(prof, float); sc = np.broadcast_to(np.asarray(scale, float), (len(P),))
    V = P[:, None]+(prof[None, :, :1]*S[:, None]+prof[None, :, 1:]*U[:, None])*sc[:, None, None]; n, m = len(P), len(prof)
    F = grid_faces(n, m, closed, True); V = V.reshape(-1, 3)
    if cap and not closed:
        c = len(V); V = np.vstack([V, P[0], P[-1]]); k = np.arange(m); k1 = (k+1) % m
        F = np.vstack([F, np.stack([np.full(m, c), k, k1, k1], -1), np.stack([np.full(m, c+1), (n-1)*m+k1, (n-1)*m+k, (n-1)*m+k], -1)])
    return V, F
circle = lambda r, n=12: r*np.stack([np.cos(t := np.linspace(0, 2*np.pi, n, endpoint=False)), np.sin(t)], 1)
def orient(V, F, N=None):
    """Make a closed part face outwards."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; m = V.mean(0); vol = np.sum(np.einsum('ij,ij->i', a-m, np.cross(b-m, c-m)))
    if F.shape[1] == 4: d = V[F[:, 3]]; vol += np.sum(np.einsum('ij,ij->i', a-m, np.cross(c-m, d-m)))
    return F if vol >= 0 else F[:, ::-1]
def tube(P, r, n=10, closed=False, up=None):
    V, F = sweep(P, circle(1, n), up, r, closed); return V, orient(V, F)
def lathe(prof, n=64, c=(0, 0, 0), axis='y'):
    """Turn a profile of (radius, offset) pairs round the y or x axis."""
    prof = np.asarray(prof, float); t = np.linspace(0, 2*np.pi, n, endpoint=False); r, o = prof[:, 0], prof[:, 1]
    a, b = r[:, None]*np.cos(t), r[:, None]*np.sin(t); o = np.broadcast_to(o[:, None], a.shape)
    V = np.stack([a, o, b] if axis == 'y' else [o, a, b], -1).reshape(-1, 3)+np.asarray(c); return V, grid_faces(len(prof), n, False, True)
def box(c, s, R=None):
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])*s; v = v if R is None else v@np.asarray(R).T
    return v+np.asarray(c), np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
def spline(pts, n=60, closed=False):
    """Centripetal-ish smooth curve through points, evenly spaced."""
    from scipy.interpolate import splprep, splev
    p = np.asarray(pts, float)
    if closed: p = np.vstack([p, p[:1]])
    k = min(3, len(p)-1); tck, _ = splprep(p.T, s=0, k=k, per=closed); d = np.array(splev(np.linspace(0, 1, n*8), tck)).T; return resample(d, n, closed)
def resample(d, n, closed=False):
    d = np.asarray(d, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]; t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, s, d[:, k]) for k in range(d.shape[1])], 1)
def rounded(pts, r, n=8):
    """Closed polygon with rounded corners; r is one radius or one per corner."""
    p = np.asarray(pts, float); m = len(p); r = np.broadcast_to(r, m); out = []
    for i in range(m):
        a, b, c = p[i-1], p[i], p[(i+1) % m]; da, dc = unit(a-b), unit(c-b); h = np.arccos(np.clip(da@dc, -1, 1))/2
        d = min(r[i]/max(np.tan(h), 1e-6), .48*np.linalg.norm(a-b), .48*np.linalg.norm(c-b)); t = np.linspace(0, 1, n)[:, None]
        out.append((1-t)**2*(b+da*d)+2*t*(1-t)*b+t*t*(b+dc*d))
    return np.vstack(out)

class Surface:
    """A smooth surface held as a dense grid G[iu, iv] with coordinates (u, v) in metres, so panels can be cut out of it."""
    def __init__(s, u, v, G, flip=False):
        s.u, s.v, s.G = u, v, G; du = np.gradient(G, u, axis=0); dv = np.gradient(G, v, axis=1); s.N = unit(np.cross(du, dv))*(-1 if flip else 1); s.inv = {}; s.flip = flip
    def at(s, uv, what='G'):
        uv = np.asarray(uv, float); A = s.G if what == 'G' else s.N; i = np.interp(uv[:, 0], s.u, np.arange(len(s.u))); j = np.interp(uv[:, 1], s.v, np.arange(len(s.v)))
        r = np.stack([map_coordinates(A[..., k], [i, j], order=1, mode='nearest') for k in range(3)], 1); return r if what == 'G' else unit(r)
    def invert(s, axes, vr, step=4):
        """Look-up from a flat view (two of x, y, z) to (u, v), using only v inside vr."""
        m = (s.v >= vr[0]) & (s.v <= vr[1]); U, W = np.meshgrid(s.u[::step], s.v[m][::step], indexing='ij'); g = s.G[::step][:, m][:, ::step]
        return LinearNDInterpolator(g[..., list(axes)].reshape(-1, 2), np.stack([U.ravel(), W.ravel()], 1))
    def panel(s, poly, step=(.03, .03), lip=.012, depth=0., edge=.0012, bands=()):
        """Mesh a shapely region. lip turns the cut edge inwards, depth sinks the whole panel. Returns V, F, N, uv."""
        if poly.geom_type != 'Polygon':
            r = [s.panel(g, step, lip, depth, edge) for g in poly.geoms if g.area > 1e-5]; o = np.cumsum([0]+[len(a[0]) for a in r]); return np.vstack([a[0] for a in r]), np.vstack([a[1]+k for a, k in zip(r, o)]), np.vstack([a[2] for a in r]), np.vstack([a[3] for a in r])
        poly = shapely.segmentize(poly, min(step)*.8); rings = [np.array(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]
        b = np.array(poly.bounds); gu = np.arange(b[0], b[2], step[0]); gv = np.arange(b[1], b[3], step[1]); g = np.stack(np.meshgrid(gu, gv, indexing='ij'), -1).reshape(-1, 2)
        g[:, 1] += np.tile([0, 0], len(g))[:len(g)]; inner = poly.buffer(-.45*min(step)); g = g[shapely.contains_xy(inner, g[:, 0], g[:, 1])] if not inner.is_empty else g[:0]
        pts = np.vstack(rings+[g]); E = []; o = 0
        for r in rings: k = np.arange(len(r)); E += list(zip((o+k).tolist(), (o+(k+1) % len(r)).tolist())); o += len(r)
        vv, _, ff, ov, *_ = delaunay_2d_cdt([Vector(p) for p in pts], E, [], 0, 1e-7); uv = np.array([[p[0], p[1]] for p in vv]); F = np.array(ff)
        c = uv[F].mean(1); F = F[shapely.contains_xy(poly, c[:, 0], c[:, 1])]
        N = s.at(uv, 'N'); V = s.at(uv)-N*depth; a = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]])
        sgn = np.einsum('ij,ij->i', a, N[F].mean(1)); F = np.where(sgn[:, None] < 0, F[:, ::-1], F)
        if lip:
            # half-edge boundary of the kept faces, then two rings: a small round and a wall going in
            h = {}
            for t in F:
                for k in range(3): h[(t[k], t[(k+1) % 3])] = 1
            be = [(a, b) for a, b in h if (b, a) not in h]; bi = np.unique(be); pos = -np.ones(len(V), int); pos[bi] = np.arange(len(bi)); out = np.zeros((len(bi), 3))
            for a, b in be: d = unit(np.cross(V[b]-V[a], N[a])); out[pos[a]] += d; out[pos[b]] += d
            out = unit(out); n0 = N[bi]; base = V[bi]; L = []
            for o1, d1, k in ((edge*.7, edge*.3, .7), (edge, edge, 1.5), (edge, lip, 1.5)): L.append((base+out*o1-n0*d1, unit(n0*np.cos(k)+out*np.sin(k))))
            off = len(V); V = np.vstack([V]+[a for a, _ in L]); N = np.vstack([N]+[b for _, b in L]); uv = np.vstack([uv]+[uv[bi]]*3); m = len(bi); q = []
            for a, b in be:
                row = [(a, b)]+[(off+r*m+pos[a], off+r*m+pos[b]) for r in range(3)]
                for (a0, b0), (a1, b1) in zip(row, row[1:]): q += [(b0, a0, a1), (b0, a1, b1)]
            F = np.vstack([F, np.array(q)])
        return V, F, N, uv
