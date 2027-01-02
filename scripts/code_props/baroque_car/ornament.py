"""Baroque ornament from formulas: scrolls with curled ends, acanthus leaves, palmettes. Everything is designed flat as
(a, b, height) and then laid on the body, so it follows the curves. cav is how deep a point sits (0 deep, 1 proud) and picks the gold's patina."""
import numpy as np
from mesh import *
class Flat:
    """A bag of flat ornament pieces: points (a, b, h), quads and cavity values."""
    def __init__(s): s.P, s.F, s.C, s.n = [], [], [], 0
    def add(s, P, F, C): s.P.append(P); s.F.append(np.asarray(F)+s.n); s.C.append(C); s.n += len(P)
    def get(s): return np.vstack(s.P), np.vstack(s.F), np.concatenate(s.C)
    def merge(s, o, c=(0, 0), ang=0, k=1., flip=False):
        P, F, C = o.get(); P = P.copy()*k; P[:, 1] *= -1 if flip else 1; F = F[:, ::-1] if flip else F
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]); P[:, :2] = P[:, :2]@R.T+np.asarray(c); s.add(P, F, C); return s
def clothoid(p0, ang, length, k0, k1, pw=2., n=70):
    """A curve whose bend grows along its length: straight at first, then a volute. k0 and k1 are turns (radians) per metre."""
    t = np.linspace(0, 1, n*6); k = k0+(k1-k0)*t**pw; a = ang+np.r_[0, np.cumsum((k[1:]+k[:-1])/2)]*length/(n*6-1); d = np.stack([np.cos(a), np.sin(a)], 1)*length/(n*6-1)
    return resample(np.asarray(p0)+np.cumsum(d, 0)-d[0], n)
side = lambda P: np.stack([-(T := unit(np.gradient(P, axis=0)))[:, 1], T[:, 0]], 1)
def stem(o, P, w0, w1, h, m=9, bulge=.0):
    """Swept moulding with two beads and a groove."""
    n = len(P); s = np.linspace(0, 1, n); w = (w0+(w1-w0)*s**.8)*(1+bulge*np.sin(np.pi*s)); w = w*np.clip(s/.04, .25, 1); t = np.linspace(-1, 1, m); S = side(P)
    f = np.sqrt(np.maximum(1-t**2, 0)); g = np.exp(-(t/.24)**2)*.34; p = f*.92+.08-g; p[[0, -1]] = -.25; c = np.clip(p*1.05-.05, 0, 1)
    V = np.concatenate([P[:, None]+S[:, None]*(t[None, :, None]*w[:, None, None]), (p*h*(w/w0)[:, None]**.6)[..., None]], -1).reshape(-1, 3); o.add(V, grid_faces(n, m), np.tile(c, n))
def dome(o, c, r, h, n=14, m=6):
    a = np.linspace(0, 2*np.pi, n, endpoint=False); q = np.linspace(0, np.pi/2, m); R = np.sin(q)*r; Z = np.cos(q)*h; Z[-1] = -.25*h
    V = np.stack([c[0]+R[:, None]*np.cos(a), c[1]+R[:, None]*np.sin(a), np.broadcast_to(Z[:, None], (m, n))], -1).reshape(-1, 3); o.add(V, grid_faces(m, n, False, True)[:, ::1], np.repeat(np.linspace(1, .25, m), n))
def leaf(o, P, W, h, lobes=5, tip=.35, n=None, m=11, one=0):
    """Acanthus leaf along the curve P: lobed edge, fluted surface, hollow midrib and a tip that lifts. one=1 or -1 makes a half leaf."""
    n = n or max(20, lobes*8); s = np.linspace(0, 1, n); t = np.linspace(-1, 1, m); at = np.abs(t)
    e = np.sin(np.pi*np.clip(s*.93+.07, 0, 1)**.72)**.85; ph = (s*lobes) % 1; lob = .55+.45*np.sin(np.pi*ph**.62)**.8
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); ss = np.clip(s[:, None]+at[None]**1.3*.95/lobes*np.sin(np.pi*np.clip(s[:, None]*.9+.1, 0, 1)), 0, 1)
    sP = np.linspace(0, 1, len(P)); S = side(P); ip = lambda A, q: np.stack([np.interp(q, sP, A[:, k]) for k in (0, 1)], -1)
    half = np.ones(m) if not one else np.where(t*one > 0, 1, .22); wd = W*e[:, None]*(1-at[None]*(1-lob[:, None]))*half
    Q = ip(P, ss)+ip(S, ss)*(t[None]*wd)[..., None]
    fl = np.cos(2*np.pi*(s[:, None]*lobes*.55-1.55*at[None]+.25)); H = (.30+.70*(1-at**2)**.7)[None]*(.75+.35*e[:, None])+.17*fl*np.sin(np.pi*at[None])*(.3+.7*e[:, None])-.38*np.exp(-(t/.13)**2)[None]*e[:, None]+tip*s[:, None]**3
    c = np.clip(.30+.75*(H-.35), 0, 1); H = H*h; H[:, [0, -1]] = -.2*h; H[[0, -1]] = -.1*h; o.add(np.concatenate([Q, H[..., None]], -1).reshape(-1, 3), grid_faces(n, m), c.ravel())
def petal(o, c, ang, L, W, h, n=12, m=7, r0=.12):
    s = np.linspace(0, 1, n); t = np.linspace(-1, 1, m); w = W*np.sin(np.pi*np.clip(s*.86+.10, 0, 1)**1.35)**.8; w[-1] = .1*W
    d = np.array([np.cos(ang), np.sin(ang)]); nn = np.array([-d[1], d[0]]); q = L*(r0+(1-r0)*s)
    P = np.asarray(c)+q[:, None, None]*d+(t[None]*w[:, None])[..., None]*nn; H = np.sqrt(np.maximum(1-t**2, 0))[None]*(.45+.55*np.sin(np.pi*s*.8+.3))[:, None]-.35*np.exp(-(t/.3)**2)[None]*(1-s[:, None])
    cc = np.clip(H*1.1+.05, 0, 1); H = H*h; H[:, [0, -1]] = -.2*h; H[-1] = -.2*h; o.add(np.concatenate([P, H[..., None]], -1).reshape(-1, 3), grid_faces(n, m), cc.ravel())
def palmette(R=.09, h=.018, n=9, spread=2.3, curls=True):
    """Shell: a fan of petals, a second smaller fan on top, a boss and two curls. Points along +a."""
    o = Flat(); ring = Flat()
    for i, a in enumerate(np.linspace(-spread, spread, n)/2): petal(o, (0, 0), a, R*(1-.28*abs(a/spread*2)**2), R*.60/n*spread, h)
    for a in np.linspace(-spread, spread, n-4)/2*.8: petal(ring, (0, 0), a, R*.56, R*.42/n*spread, h*.8)
    P, F, C = ring.get(); P[:, 2] += h*.55; o.add(P, F, C)
    if curls:
        for sg in (1, -1):
            P = clothoid((R*.02, sg*R*.10), sg*2.2, R*1.5, -sg*4/R*.35, -sg*6.5/R, 1.5); stem(o, P, R*.13, R*.06, h*.95); dome(o, P[-1], R*.09, h*1.05)
            leaf(o, clothoid((-R*.05, sg*R*.03), sg*2.75, R*.75, sg*1/R, sg*2/R, 1), R*.2, h*.7, 4)
    o.add(*(lambda q: (q[0]+[0, 0, h*.8], q[1], q[2]))((lambda b: (dome(b, (0, 0), R*.15, h*.8), b.get())[1])(Flat()))); return o
def crest(R=.12, h=.018):
    """Cartouche: a long leaf each way, shorter ones folded round it, curls at the shoulders and a boss. Long axis along +a."""
    o = Flat()
    for sg in (1, -1):
        for a, z, b in ((1.45, .80, 1), (2.15, .72, -1), (.95, .86, -1)): leaf(o, clothoid((0, 0), sg*a, R*z, sg*b*3/R*.3, sg*b*9/R*.3, 1.2, 36), R*.20, h*.85, 5)
        Q = clothoid((-R*.1, sg*R*.12), sg*2.0, R*1.9, sg*.4/R, -sg*7/R, 1.5, 60); stem(o, Q, R*.065, R*.035, h*.9); dome(o, Q[-1], R*.06, h)
        Q = clothoid((R*.1, sg*R*.12), sg*1.1, R*1.9, -sg*.4/R, sg*7/R, 1.5, 60); stem(o, Q, R*.065, R*.035, h*.9); dome(o, Q[-1], R*.06, h)
        leaf(o, clothoid((0, 0), sg*.45, R*.95, 0, -sg*3/R, 1.2, 36), R*.19, h*1.05, 5); leaf(o, clothoid((0, 0), np.pi-sg*.45, R*.8, 0, sg*3/R, 1.2, 36), R*.18, h*1.0, 5)
    for a, z in ((0, 1.25), (np.pi, 1.0)): leaf(o, clothoid((0, 0), a, R*z, 0, .01, 1, 40), R*.21, h*1.35, 6)
    b = Flat(); dome(b, (0, 0), R*.14, h*.7); P, F, C = b.get(); o.add(P+[0, 0, h*.95], F, C); return o
def rinceau(o, pts, w=.013, h=.013, end=1, start=0, curl=.055, leaves=6, size=.06, seed=0, n=None, tail=True):
    """A running scroll: a moulding along the points, a volute at the end, leaves and small side curls springing off alternately."""
    rng = np.random.default_rng(seed); P = spline(pts, n or max(24, 8*len(pts))); Ltot = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); P = resample(P, max(24, int(Ltot/.009)))
    def volute(p, d, sg, w, r):
        V = clothoid(p, np.arctan2(d[1], d[0]), r*7.4, sg*.45/r, sg*4.3/r, 1.55, 60); return V
    d = P[-1]-P[-2]
    if end: V = volute(P[-1], d, end, w, curl); P = np.vstack([P, V[1:]]); dome(o, V[-1], w*.95, h*1.15)
    stem(o, P, w, w*.5, h, bulge=.15); k = len(P) if not end else len(P)-59; S = side(P); T = unit(np.gradient(P, axis=0))
    nb = max(2, int(round(leaves*.54)))
    for i, f in enumerate(np.linspace(.03, .90, nb)):      # each joint: a long leaf that wraps the stem, a curl that springs from under it, a husk opposite
        j = int(f*(k-1)); sg = 1 if (i+seed) % 2 == 0 else -1; z = size*(1.15-.30*f)*rng.uniform(.92, 1.1); a = np.arctan2(T[j, 1], T[j, 0]); p = P[j]
        Q = clothoid(p, a+sg*.15, z*5.0, sg*4.5*.06/z, sg*118*.06/z, 1.9, 72); stem(o, Q, w*.82, w*.34, h*.85); dome(o, Q[-1], w*.62, h*.9)
        leaf(o, clothoid(p+S[j]*sg*w*.2, a+sg*.20, z*2.5, sg*5*.06/z, -sg*27*.06/z, 1.6, 48), z*.33, h*1.2, 5)
        leaf(o, clothoid(p-S[j]*sg*w*.5, a-sg*.16, z*2.3, -sg*1*.06/z, -sg*40*.06/z, 1.9, 46), z*.30, h*1.1, 5)
    if tail and end: j = k+8; leaf(o, clothoid(P[min(j, len(P)-2)], np.arctan2(*(T[min(j, len(P)-2)][::-1]))-end*.5, size*.9, -end*5, -end*14, 1, 24), size*.24, h, 5)
def spray(o, c, ang, size, h=.014, sg=1, seed=0):
    """A clump of acanthus: big leaves fanning out, with curls between them."""
    rng = np.random.default_rng(seed)
    for a, z, b in ((-.95, .75, -1), (.95, .75, 1), (-.45, .95, -1), (.45, .95, 1), (0, 1.15, sg)): leaf(o, clothoid(c, ang+a, size*z, b*1.2/size, b*2.6/size, 1.2, 36), size*.17, h*(1+.25*(a == 0)), 5)
    for a in (-1.5, 1.5, -.7, .7): s = np.sign(a); Q = clothoid(c, ang+a, size*1.5*rng.uniform(.85, 1.1), s*1.5/size, s*8.5/size, 1.6, 50); stem(o, Q, size*.055, size*.03, h*.8); dome(o, Q[-1], size*.05, h*.9)
def band(o, x0, x1, y0, y1, h=.006, k=1):
    """Running filigree that fills a strip."""
    H = abs(y1-y0); n = max(1, int(round((x1-x0)/(H*1.5)))); dx = (x1-x0)/n; ym = (y0+y1)/2; w = H*.075; t = np.linspace(0, 1, n*22); stem(o, np.stack([x0+(x1-x0)*t, ym+H*.27*np.sin(np.pi*n*t)*k], 1), w, w, h, 9)
    for i in range(n):
        s = k*(1 if i % 2 == 0 else -1); c = np.array([x0+dx*(i+.12), ym+s*H*.08]); Q = clothoid(c, s*.9*-1+.0, H*1.55, s*1.5/H, s*11/H, 1.2, 40); stem(o, Q, w*.85, w*.5, h*.9, 9); dome(o, Q[-1], w*1.2, h)
        leaf(o, clothoid(c+[dx*.35, s*H*.16], .1, H*.55, -s*2/H, -s*3/H, 1, 20), H*.12, h*.9, 4, m=9); leaf(o, clothoid(c+[dx*.55, -s*H*.02], -s*1.0, H*.42, s*2/H, s*3/H, 1, 20), H*.10, h*.8, 4, m=9)
