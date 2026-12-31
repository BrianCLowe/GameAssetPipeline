"""Wood and iron surfaces computed per texel from the door's own 3D position."""
import math, numpy as np
from numba import njit, prange
TALL = 2.4      # wood tiles are stretched this much along the grain, which reads as longer fibres
F = dict(fastmath=True, cache=True)

@njit(inline='always')
def h3(i, j, k):
    n = (i*374761393 + j*668265263 + k*1274126177) & 0xffffffff
    n = ((n ^ (n >> 13))*1274126177) & 0xffffffff
    return (n ^ (n >> 16)) & 0xffffffff
@njit(inline='always')
def g3(h, x, y, z):
    h &= 15; u = x if h < 8 else y; v = y if h < 4 else (x if h == 12 or h == 14 else z)
    return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)
@njit(**F)
def pn(x, y, z):
    i, j, k = math.floor(x), math.floor(y), math.floor(z); x -= i; y -= j; z -= k
    i = int(i); j = int(j); k = int(k)
    u = x*x*x*(x*(x*6-15)+10); v = y*y*y*(y*(y*6-15)+10); w = z*z*z*(z*(z*6-15)+10)
    a = g3(h3(i,j,k),x,y,z)*(1-u)+g3(h3(i+1,j,k),x-1,y,z)*u
    b = g3(h3(i,j+1,k),x,y-1,z)*(1-u)+g3(h3(i+1,j+1,k),x-1,y-1,z)*u
    c = g3(h3(i,j,k+1),x,y,z-1)*(1-u)+g3(h3(i+1,j,k+1),x-1,y,z-1)*u
    d = g3(h3(i,j+1,k+1),x,y-1,z-1)*(1-u)+g3(h3(i+1,j+1,k+1),x-1,y-1,z-1)*u
    return (a*(1-v)+b*v)*(1-w)+(c*(1-v)+d*v)*w
@njit(**F)
def fbm(x, y, z, o):
    s = 0.; a = .5
    for _ in range(o): s += a*pn(x, y, z); x = x*2.03+7.1; y = y*2.03+3.7; z = z*2.03+1.3; a *= .5
    return s
@njit(inline='always')
def ss(a, b, x):
    t = min(1., max(0., (x-a)/(b-a))); return t*t*(3-2*t)
@njit(**F)
def cell(x, y, z):
    i, j, k = int(math.floor(x)), int(math.floor(y)), int(math.floor(z)); b1 = 9.; b2 = 9.
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                h = h3(i+a, j+b, k+c)
                dx = i+a+(h & 255)/255.-x; dy = j+b+((h >> 8) & 255)/255.-y; dz = k+c+((h >> 16) & 255)/255.-z
                d = dx*dx+dy*dy+dz*dz
                if d < b1: b2 = b1; b1 = d
                elif d < b2: b2 = d
    return math.sqrt(b1), math.sqrt(b2)
@njit(inline='always')
def samp(im, u, v):
    H, W = im.shape; u = min(max(u, 0.), W-1.001); v = min(max(v, 0.), H-1.001)
    i = int(u); j = int(v); a = u-i; b = v-j
    return (im[j,i]*(1-a)+im[j,i+1]*a)*(1-b)+(im[j+1,i]*(1-a)+im[j+1,i+1]*a)*b

@njit(inline='always')
def wrap(im, u, v):      # bilinear lookup in a repeating tile; u, v in tiles
    n = im.shape[0]; u = (u-math.floor(u))*n; v = (v-math.floor(v))*n
    i = int(u); j = int(v); a = u-i; b = v-j; i %= n; j %= n; i2 = (i+1) % n; j2 = (j+1) % n
    return (im[j,i]*(1-a)+im[j,i2]*a)*(1-b)+(im[j2,i]*(1-a)+im[j2,i2]*a)*b

@njit(parallel=True, **F)
def raster(res, tris, pos, loc, pid, tid, P3, L3, N):
    # texel-centre rasteriser: one thread per horizontal band
    B = 64
    for b in prange(B):
        y0b = b*res//B; y1b = (b+1)*res//B
        for t in range(tris.shape[0]):
            x0,y0,x1,y1,x2,y2 = tris[t]
            lo = max(y0b, int(math.floor(min(y0,y1,y2)-.5))); hi = min(y1b-1, int(math.ceil(max(y0,y1,y2)-.5)))
            if lo > hi: continue
            D = (x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
            if abs(D) < 1e-12: continue
            for y in range(lo, hi+1):
                for x in range(max(0, int(math.floor(min(x0,x1,x2)-.5))), min(res-1, int(math.ceil(max(x0,x1,x2)-.5)))+1):
                    px = x+.5; py = y+.5
                    w1 = ((px-x0)*(y2-y0)-(x2-x0)*(py-y0))/D; w2 = ((x1-x0)*(py-y0)-(px-x0)*(y1-y0))/D; w0 = 1-w1-w2
                    if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                        tid[y,x] = pid[t]
                        for c in range(3):
                            P3[y,x,c] = w0*pos[t,0,c]+w1*pos[t,1,c]+w2*pos[t,2,c]
                            L3[y,x,c] = w0*loc[t,0,c]+w1*loc[t,1,c]+w2*loc[t,2,c]

@njit(**F)
def wood(x, d, z, s, hw, L, tone, knots, wx, wd, wz, ao, edge, stain, near, front, fq, tile, tw, out):
    # x across, d depth, z along the grain
    drift = .05*pn(z*.7, s, 1.5)+.012*pn(z*2.6, s, 7.7)
    px = hw*1.1*math.sin(s*12.9)+drift; py = -(.035+.05*abs(math.sin(s*7.7)))*(1 if math.sin(s*3) > 0 else -1)
    r = math.sqrt((x-px)**2+(d-py)**2)
    r += .010*fbm(x*7, d*7+s, z*1.3, 3)+.0009*pn(x*60, d*60+s, z*2.2)
    kn = 0.; kd = 9.
    for q in range(knots.shape[0]):
        kx, kz, kr = knots[q]
        dx = x-kx; dz = (z-kz)*.62; e = math.sqrt(dx*dx+dz*dz)*(1+.14*pn(x*25, z*9, s+q))
        r += kr*1.5*math.exp(-(e/(kr*2.1))**2)
        if e/kr < kd: kd = e/kr
    kn = 1-ss(.75, 1.15, kd)
    ph = r/.0052+1.3*pn(r*40, s, 3.3); f = ph-math.floor(ph)
    # ring spacing varies by shifting the phase: dividing by a varying width squeezes outer rings below a texel
    late = ss(.35, .86, f)*(1-ss(.84, 1., f))            # dark hard latewood band
    ringv = .75+.5*pn(math.floor(ph)*.77, s, 9.1)
    fib = .55*pn(x*min(420., fq), d*260+s, z*7)+.45*pn(x*min(900., fq*1.1), d*260+s, z*16)
    fib2 = fbm(x*110, d*110+s, z*2.4, 3)
    pores = ss(.16, .42, pn(x*min(760., fq), d*260+s, z*34))*(1-.8*late); spl = ss(.18, .5, pn(x*min(330., fq), d*200+s, z*4.5))*ss(-.05, .3, pn(x*14, s+6, z*3))
    if kn > 0:
        kf = kd*7+.8*pn(x*70, z*70, s); kf -= math.floor(kf)
        late = late*(1-kn)+kn*(.55+.45*kf); fib *= (1-kn*.7)
    # drying cracks: long ridged noise that follows the grain, only in patches
    wob = .004*pn(z*4, s, 2.)+.0010*pn(z*23, s, 5.)
    # distance to each crack is measured in metres so widths stay believable
    tx = .3/fq     # a little under one texel: thinner lines would break into dots
    so = s+(0. if d > 0 else 40.); e_ = .0004
    n1 = pn((x+wob)*24, so, z*.8); q1 = (pn((x+wob+e_)*24, so, z*.8)-n1)/e_; d1 = abs(n1)/(abs(q1)+2.)   # one-sided: no hairpins
    m1 = ss(.10, .42, pn(x*5, so+9, z*.9)+.60*ss(.38, 0., min(z, L-z))); w1 = .0013*m1
    w1 *= ss(5., 14., q1); crack = (1-ss(w1*.5, w1+max(.0003, tx), d1))*ss(.0002, .0007, w1)
    n2 = pn((x+wob*.5)*95, so+17, z*1.3); q2 = (pn((x+wob*.5+e_)*95, so+17, z*1.3)-n2)/e_; d2 = abs(n2)/(abs(q2)+9.)
    m2 = ss(.02, .40, pn(x*11, so+3, z*1.6)); hair = (1-ss(.0001, max(.00055, 1.3*tx), d2))*m2*.8*ss(25., 60., q2)
    if kd < 1.6:
        hair = max(hair, kn*(1-ss(0., .10, abs(pn(x*55, z*30, s+31)))))
    # adze facets, dents, softened lower end
    adze = pn(x*9+s, 4.4, z*8.5)*.0014+.0005*pn(x*22+s, 1.4, z*15)
    f1, f2 = cell(x*21+s, 0.5, z*17); dent = (1-ss(.05, .22, f1))*ss(.10, .22, pn(x*5+s, z*5, 8.8))
    worn = ss(.35, .85, edge+.35*fbm(wx*30, wd*30, wz*30, 3))
    damp = ss(.40, -.05, wz+.75*fbm(wx*9, 2.2, wz*2.2+s, 4))
    h = .00070*(late*ringv-.26)+.00022*fib+.0004*fib2-.00034*pores-.00055*spl-.0032*crack-.0011*hair+adze-.0016*dent+.0007*kn
    h -= .0006*damp*(fib2+.5)*(1-late)
    # colour (linear)
    c = np.array((.150, .094, .055))
    gold = np.array((.225, .155, .094)); dark = np.array((.060, .033, .0175)); grey = np.array((.235, .212, .182))
    k = min(1., max(0., .5+.55*fib2+.85*fib+.5*pn(z*.9, x*4, s+5)))
    c = c*(1-k*.55)+gold*k*.55
    lm = min(1., late*ringv*.85); c = c*(1-lm)+dark*lm*1.25
    c = c*(1-pores*.55)*(1-spl*.45)*(1+.38*fib)
    if tw > 0:        # photographic grain from a tile, bent round the knots, a different patch for every board
        gx = x+d      # carries on round the edges of the board, true to scale on faces and edges alike
        for q in range(knots.shape[0]):
            kx, kz, kr = knots[q]; dx = x-kx
            gx -= 1.2*kr*math.exp(-((z-kz)/(3.*kr))**2-abs(dx)/(3.*kr))*math.tanh(dx/(.5*kr))
        im = tile[int(s*37.7) % tile.shape[0]]
        a = gx/tw*(1 if math.sin(s*5.1) > 0 else -1)+s*.377; b = (z+drift*.3)/(tw*TALL)+s*.713
        m = ss(-.06, .06, pn(z*1.7, s, 4.4)+.25*pn(gx*30, z*3, s)); q = np.zeros(5)     # swap between two patches so no figure repeats up the board
        for i in range(5):
            if m < 1: q[i] += (1-m)*wrap(im[i], a, b)
            if m > 0: q[i] += m*wrap(im[i], a+.43, b+.37)
        t0, t1, t2, th, tr = q
        # the script's growth rings still shape the board; the tile supplies pores and fibres
        g = (c[0]+c[1]+c[2])/.36; g = .30+.70*g
        c = np.array((t0, t1, t2))*g*(1-kn)+c*kn
        th = 1.5*math.tanh(th/1.5)      # deep pits read as rough plaster from a few steps back
        h = .00011*th+.00050*(late*ringv-.26)+.00025*fib2-.0032*crack-.0008*hair+adze-.0016*dent+.0007*kn-.0004*damp*(th*.165+.5)
    wea = ss(-.12, .42, fbm(wx*2.6+s, wd*3, wz*1.8, 4)+.12*fib+.28*(late-.3)+.18*(wz-.9))*(.78 if tw <= 0 else .56)     # sun-bleached ridges
    c = c*(1-wea)+grey*wea*(.80+.35*fib2+.55*fib-.38*late)
    c = c*(1-kn*.62)+np.array((.052, .024, .011))*kn*.62
    c = c*tone
    c = c*(1-worn*.45)+np.array((.29, .215, .14))*worn*.45*(1+.5*fib)
    c = c*(1-dent*.25)
    dm = damp*.5; c = c*(1-dm)+np.array((.040, .030, .019))*dm
    mo = damp*ss(.0, .3, fbm(wx*16, wd*16, wz*13, 4)+.05)*.45; c = c*(1-mo)+np.array((.052, .062, .026))*mo
    if front > 0:
        sm = min(.85, stain*(.85+1.0*max(0., .5+fib2+.4*fib))); c = c*(1-sm)+np.array((.060, .026, .012))*sm
        nn = near*.5; c = c*(1-nn)
    gr = (1-ss(.15, .85, ao+.22*fbm(wx*14, wd*14, wz*14, 3))); c = c*(1-gr*.62)
    ck = max(crack, hair*.8); c = c*(1-ck*.86)
    ro = .74+.10*fib2+.09*pores-.10*late*(1-wea)+.10*wea-.13*damp+.14*ck
    if tw > 0: ro += (tr-.5)*.5
    out[0], out[1], out[2] = c[0], c[1], c[2]; out[3] = min(.97, max(.4, ro)); out[4] = 0.; out[5] = h

@njit(**F)
def iron(x, d, z, s, wx, wd, wz, ao, edge, od, out):
    f1, f2 = cell(x*62+s, d*62, z*62); g1, g2 = cell(x*31+s*2, d*31, z*31+4)
    ham = .00042*ss(0., .75, f1)+.00050*ss(0., .8, g1)
    n = fbm(wx*13+s, wd*13, wz*13, 5); fine = fbm(wx*170, wd*170, wz*170+s, 3)
    rust = ss(.02, .30, n+.55*(.75-ao)+.16*fine-.06+.10*ss(.6, .0, wz))
    pit = ss(.16, .42, fbm(wx*330, wd*330, wz*330+s, 2)+.12*rust)
    wear = ss(.30, .80, edge+.38*fbm(wx*45, wd*45, wz*45+s, 3))*(1-rust*.55)
    hi = ss(.38, .75, f1)*.5+.5*ss(.45, .8, g1)
    c = np.array((.088, .082, .078))*(1+.7*fine+.9*n)
    c = c*(1-.30*hi)+np.array((.18, .172, .165))*.30*hi
    c = c*(1-wear)+np.array((.40, .385, .37))*wear
    rr = .5+.9*fbm(wx*60, wd*60, wz*60+s, 3)+.6*fine; rr = min(1., max(0., rr))
    rc = np.array((.085, .032, .014))*(1-rr)+np.array((.235, .088, .030))*rr
    rk = rust*.86; c = c*(1-rk)+rc*rk
    c = c*(1-.55*pit*(1-wear)); gr = 1-ss(.12, .8, ao); c = c*(1-gr*.55)
    met = (1-rk)*(1-.35*gr); ro = (.50+.25*fine-.12*hi)*(1-wear)+.30*wear; ro = (ro+.06)*(1-rk)+(.86+.1*fine)*rk
    h = ham-.00022*pit*(1-.5*wear)+.00016*rust*(fine+.3)+.00012*fine
    if od < .05:       # chiselled line that follows the outline
        g = math.exp(-((od-.0072)/.0011)**2)*(.8+.5*pn(x*40, z*40, s)); h -= .0009*g; c = c*(1-.5*g); ro += .12*g
    out[0], out[1], out[2] = c[0], c[1], c[2]; out[3] = min(.95, max(.22, ro)); out[4] = met; out[5] = h

@njit(parallel=True, **F)
def shade(tid, P3, L3, ao, edge, kind, seed, hw, Ln, tone, knots, near, stain, x_off, px, oidx, odist, fq, tile, tw, out):
    H, W = tid.shape
    for y in prange(H):
        o = np.zeros(6)
        for x in range(W):
            t = tid[y, x]
            if t < 0: continue
            wx, wd, wz = P3[y,x,0], -P3[y,x,1], P3[y,x,2]; lx, ld, lz = L3[y,x,0], L3[y,x,1], L3[y,x,2]
            if kind[t] == 0:
                fr = 1. if wd > .017 else 0.; u = (wx-x_off+.05)/px; v = wz/px
                st = samp(stain, u, v) if fr > 0 else 0.; ne = samp(near, u, v) if fr > 0 else 0.
                wood(lx, ld, lz, seed[t], hw[t], Ln[t], tone[t], knots[t], wx, wd, wz, ao[y,x], edge[y,x], st, ne, fr, fq[t], tile, tw[t], o)
            elif kind[t] == 1:
                od = 1.
                if oidx[t] >= 0: od = samp(odist[oidx[t]], (lx+.15)/.0005, (lz+.25)/.0005)
                iron(lx, ld, lz, seed[t], wx, wd, wz, ao[y,x], edge[y,x], od, o)
            else:
                o[:] = 0; o[0] = o[1] = o[2] = .004; o[3] = .95
            for c in range(6): out[y,x,c] = o[c]
