"""The body: feature lines read off the side, top and front views, turned into one smooth surface.
x runs from the nose (0) to the tail (4.62), y is sideways (the half y<0 is the left of the car), z is up. Metres."""
import numpy as np
from mesh import *
L = 4.62; WF = (.831, .333); WR = (3.646, .355)          # wheel centre x and tyre radius, front and rear
ARCH = ((.831, .340, .360), (3.646, .360, .380))         # wheel arch circles: x, z, radius
def curve(*kv, s=.03):
    k = np.array(kv, float); x = np.linspace(-.3, L+.3, 2461); y = PchipInterpolator(k[:, 0], k[:, 1])(np.clip(x, k[0, 0], k[-1, 0])); y = gaussian_filter1d(y, s/(x[1]-x[0]), mode='nearest')
    return lambda q: np.interp(q, x, y)
# height of the centre line: hood, windscreen, roof, rear window, deck
zC = curve((0, .695), (.12, .745), (.35, .790), (.8, .836), (1.2, .874), (1.50, .905), (1.60, .945), (1.97, 1.185), (2.10, 1.226), (2.4, 1.248), (2.75, 1.248), (3.1, 1.222), (3.45, 1.138), (3.8, 1.022), (4.08, .935), (4.25, .908), (L, .905), s=.035)
# outer line of the hood, which climbs the windscreen pillar, runs along the roof and comes down to the deck edge
zR = curve((0, .688), (.12, .737), (.35, .779), (.8, .822), (1.2, .858), (1.55, .893), (1.66, .925), (2.02, 1.145), (2.16, 1.187), (2.45, 1.206), (2.8, 1.204), (3.1, 1.176), (3.45, 1.090), (3.8, .985), (4.08, .918), (4.25, .898), (L, .895), s=.035)
yR = curve((0, .700), (.3, .725), (.8, .745), (1.4, .740), (1.62, .715), (2.05, .560), (2.3, .530), (2.9, .530), (3.3, .545), (3.7, .570), (4.1, .605), (L, .640), s=.06)
zB = curve((0, .655), (.15, .705), (.4, .745), (.8, .778), (1.3, .815), (1.6, .835), (2.0, .845), (2.6, .850), (2.85, .864), (3.1, .905), (3.35, .922), (3.7, .910), (4.1, .875), (L, .850), s=.06)
yB = curve((0, .775), (.3, .800), (.8, .815), (1.3, .820), (1.7, .800), (2.3, .795), (2.8, .795), (3.1, .806), (3.6, .808), (4.1, .792), (L, .765), s=.08)
zW = curve((0, .560), (.3, .600), (.8, .640), (1.4, .662), (2.2, .672), (2.9, .682), (3.4, .715), (3.9, .715), (4.3, .690), (L, .670), s=.08)
yW = curve((0, .805), (.3, .850), (.8, .868), (1.3, .872), (2.1, .878), (2.8, .878), (3.3, .890), (3.9, .875), (4.3, .845), (L, .810), s=.08)
zL = curve((0, .36), (.4, .34), (1.3, .30), (2.8, .29), (3.8, .34), (L, .40), s=.1)
yL = curve((0, .785), (.4, .825), (1.3, .838), (2.8, .850), (3.8, .850), (L, .785), s=.1)
zS = curve((0, .235), (.5, .22), (1.2, .135), (3.1, .135), (3.9, .22), (4.25, .27), (L, .31), s=.05)
yS = curve((0, .735), (.5, .78), (1.2, .800), (3.1, .805), (4.1, .78), (L, .735), s=.1)
bow0 = lambda y: .075*np.abs(y/.8)**2.6+.018*(y/.8)**2     # plan curve of the nose
bow1 = lambda y: -.085*np.abs(y/.8)**2.8-.015*(y/.8)**2     # and of the tail
def section(x):
    """One cross-section from the centre of the roof or hood down to the sill, as (y, z)."""
    P = np.array([[0, zC(x)], [yR(x), zR(x)], [yB(x), zB(x)], [yW(x), zW(x)], [yL(x), zL(x)], [yS(x), zS(x)]])
    cab = np.clip((zR(x)-zB(x)-.05)/.25, 0, 1); dk = np.clip((x-3.3)/.8, 0, 1)
    bulge = [.014+.006*cab, .010+.016*cab, .014, .012, .006]       # how far each face swells
    cut = np.array([[.0, .0], [.055+.03*cab, .30-.18*cab+.05*dk], [.26-.14*cab, .22-.08*cab], [.06, .045], [.30, .30], [0, 0]])   # where rounding starts before and after each corner
    Q = []
    for i in range(5):
        a, b = P[i], P[i+1]; d = b-a; n = unit(np.array([-d[1], d[0]])); n = n if n@np.array([.3, .5]) > 0 or i > 1 and n[0] > 0 else -n
        if i >= 2 and n[0] < 0: n = -n
        Q.append((a, (a+b)/2+2*n*bulge[i], b))
    if True: Q[0] = (P[0], np.array([.5*P[1][0], P[0][1]+.004]), P[1])   # flat across the centre line
    ev = lambda q, t: (1-t)**2*q[0]+2*t*(1-t)*q[1]+t*t*q[2]; dv = lambda q, t: 2*(1-t)*(q[1]-q[0])+2*t*(q[2]-q[1]); out = []; n1, n2 = 60, 30
    for i in range(5):
        t0, t1 = (cut[i][1] if i else 0), 1-cut[i+1][0]; t = np.linspace(t0, t1, n1)[:, None]; out.append(ev(Q[i], t)[:-1] if i < 4 else ev(Q[i], t))
        if i < 4:
            a, b = ev(Q[i], t1), ev(Q[i+1], cut[i+1][1]); c = np.linalg.norm(b-a); m0, m1 = unit(dv(Q[i], t1))*c*1.1, unit(dv(Q[i+1], cut[i+1][1]))*c*1.1; h = np.linspace(0, 1, n2)[:, None]
            out.append(((2*h**3-3*h**2+1)*a+(h**3-2*h**2+h)*m0+(-2*h**3+3*h**2)*b+(h**3-h**2)*m1)[:-1])
    return np.vstack(out)
def flare(x, y, z):
    """Wide arches: how far the side is pushed out near each wheel."""
    o = 0
    for (cx, cz, r), amt, w in zip(ARCH, (.070, .095), (.155, .20)):
        d = np.hypot(x-cx, (z-cz)*np.where(z > cz, .92, 1.25))-r; g = np.where(d < 0, 1, np.exp(-(np.maximum(d, 0)/w)**2*1.6)-.03); o = np.maximum(o, amt*np.maximum(g, 0))
    return o
def body():
    u = np.linspace(0, L, 1541); R = np.stack([section(x) for x in u]); s = np.linspace(0, 1, R.shape[1])
    # even spacing in v: the average length from the centre line
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=1), axis=2).mean(0))]; v = np.linspace(0, d[-1], 801); R = np.stack([[np.interp(v, d, r[:, 0]), np.interp(v, d, r[:, 1])] for r in R]).transpose(0, 2, 1)
    R = gaussian_filter1d(gaussian_filter1d(R, 1.7, axis=1, mode='nearest'), 5, axis=0, mode='nearest'); R[:, 0, 0] = 0
    y, z = R[..., 0], R[..., 1]; X = np.broadcast_to(u[:, None], y.shape); kv = np.clip((v-.55)/.35, 0, 1)
    side = np.clip((z-zB(X)-.03)/-.10, 0, 1); side = side*side*(3-2*side); y = y+flare(X, y, z)*side
    # raised centre of the hood with a soft edge
    hood = np.clip((1.42-X)/.25, 0, 1)*np.clip((X-.02)/.25, 0, 1); w = .30+.12*X; e = np.clip((w-y)/.05, 0, 1); z = z+.016*hood*e*e*(3-2*e)
    X = X+bow0(y)*np.clip(1-u[:, None]/.9, 0, 1)**2+bow1(y)*np.clip((u[:, None]-L+.9)/.9, 0, 1)**2
    return Surface(u, v, np.stack([X, -y, z], -1), flip=True)
