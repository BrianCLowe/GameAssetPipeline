"""All textures, computed from formulas. Paint is evaluated in 3D so it runs on across the edges between views."""
import numpy as np, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
srgb = lambda a: np.where((a := np.clip(a, 0, 1)) <= .0031308, a*12.92, 1.055*a**(1/2.4)-.055)
lin = lambda *c: np.where((a := np.array(c)/255) <= .04045, a/12.92, ((a+.055)/1.055)**2.4)
def noise(P, f, seed=0, octaves=4):
    """Smooth value noise at 3D points."""
    o, a = 0, 1; g = np.random.default_rng(seed).standard_normal((48, 48, 48)).astype(np.float32); tot = 0
    for k in range(octaves): o = o+a*map_coordinates(g, [(P[i]*f+7.3*k) % 48 for i in range(3)], order=1, mode='grid-wrap'); tot += a*a; a *= .5; f *= 2.03
    return o/np.sqrt(tot)/.55
def cracks(P, f, seed, wob):
    """Distance to the borders of a cell pattern: the marble veins."""
    s = P[0].shape; Q = np.stack([(p+wob*noise(P, 5, seed+i, 3)*.5).ravel() for i, p in enumerate(P)], 1)*f; r = np.random.default_rng(seed); lo, hi = Q.min(0)-1, Q.max(0)+1; n = int(np.prod(hi-lo)); d, _ = cKDTree(r.uniform(lo, hi, (n, 3))).query(Q, k=2, workers=-1); return ((d[:, 1]-d[:, 0])/f).reshape(s).astype(np.float32)
def save(a, p, mode=None): Image.fromarray((np.clip(a, 0, 1)*255+.5).astype(np.uint8), mode).save(p)
def font(sz):
    try: return ImageFont.load_default(size=sz)
    except TypeError: return ImageFont.load_default()
def word(d, x, y, s, f, **k):
    """Centred text. Pillow's own font has no accented letters, so the acute accent is drawn by hand."""
    b = s.replace('é', 'e').replace('É', 'E'); d.text((x, y), b, font=f, anchor='mm', **k)
    w = d.textlength(b, font=f); z = f.size; base = d.textbbox((x, y), 'x', font=f, anchor='mm')[1]-d.textbbox((0, 0), 'x', font=f, anchor='ls')[1]      # where the baseline falls
    for i, c in enumerate(s):
        if c in 'éÉ': a = x-w/2+(d.textlength(b[:i], font=f)+d.textlength(b[:i+1], font=f))/2; t = base+d.textbbox((0, 0), b[i], font=f, anchor='ls')[1]; d.line([(a-z*.04, t-z*.06), (a+z*.09, t-z*.19)], fill=k['fill'], width=max(2, int(z*.08)))
def traces(W, H, n, seed, step, wr=(1, 3), col=None, keep=None):
    """Circuit tracks: bundles of lines that run straight, jog at 45 degrees and end in a pad."""
    r = np.random.default_rng(seed); im = Image.new('RGB', (W, H)); d = ImageDraw.Draw(im)
    for _ in range(n):
        x, y = r.uniform(0, W), r.uniform(0, H); k = r.integers(1, 5); dr = r.choice([-1, 1]); c = col[r.integers(len(col))]; pts = [(0., 0.)]
        for _ in range(r.integers(2, 6)):
            a, b = pts[-1]; L = r.uniform(2, 9)*step; pts.append((a+dr*L, b)); j = r.uniform(.5, 2.5)*step*r.choice([-1, 1]); pts.append((a+dr*(L+abs(j)), b+j))
        pts.append((pts[-1][0]+dr*r.uniform(1, 5)*step, pts[-1][1])); w = int(r.integers(wr[0], wr[1]+1))
        for i in range(k): d.line([(x+a, y+b+i*step*.5) for a, b in pts], fill=c, width=w, joint='curve')
        if r.random() < .5: e = pts[-1]; d.rectangle([x+e[0]-step*.3, y+e[1]-step*.15, x+e[0]+step*.3, y+e[1]+step*(k*.5-.3)], outline=c, width=w)
    return np.asarray(im).astype(np.float32)/255
glow = lambda a, s: np.stack([gaussian_filter(a[..., i], s) for i in range(3)], -1)
CY, MG, BL, GO = (70, 170, 255), (176, 108, 54), (150, 92, 46), (190, 120, 58)      # blue, and three bronzes

def paint(car, out, res, SHEET, ROW, door_at=(0, 0), door_k=1.):
    """Dark oxblood metallic with marble veins, gold dust and circuit tracks. door_at: move the door circuit, in metres (up, back)."""
    m = SHEET/res; B = car.B.G[::6, ::4].reshape(-1, 3); yy = (np.arange(res)+.5)*m; xx = (np.arange(res)+.5)*m; base = np.zeros((res, res, 3), np.float32); rough = np.zeros((res, res), np.float32); metal = rough.copy(); emit = np.zeros((res, res, 3), np.float32)
    def region(k, x0, x1, tex):
        a = (yy >= ROW[k][0]-.004) & (yy < ROW[k][0]+ROW[k][1]-.004); b = (xx >= x0) & (xx < x1); return np.ix_(a, b), np.meshgrid(xx[b], yy[a])
    def lo(q, v, X, Y, s=10):      # smooth between the samples; only outside them take the nearest one
        g = (X[::s, ::s], Y[::s, ::s]); a = griddata(q, v, g, 'linear'); b = griddata(q, v, g, 'nearest'); m = np.isnan(a); a = np.where(m, b, a); a = np.where(m, gaussian_filter(a, 2), a); a = gaussian_filter(a, 1)
        i = np.minimum(np.arange(X.shape[0])/s, a.shape[0]-1); j = np.minimum(np.arange(X.shape[1])/s, a.shape[1]-1); I, J = np.meshgrid(i, j, indexing='ij'); return map_coordinates(a, [I, J], order=1)
    for k, x0, x1 in (('side', 0, SHEET), ('top', 0, SHEET), ('front', 0, 2.1), ('rear', 2.1, SHEET)):
        ix, (X, Y) = region(k, x0, x1, res)
        if k == 'side': b = B[(B[:, 1] < 0) & (B[:, 2] < 1.1)]; a, h = X-.07, Y-ROW[k][0]; P = (a, lo(b[:, [0, 2]], b[:, 1], a, h), h)
        elif k == 'top': b = B[B[:, 2] > .7]; a, h = X-.07, Y-1-ROW[k][0]; P = (a, h, lo(b[:, :2], b[:, 2], a, h))
        else: h = Y-ROW[k][0]; y = X-(1.02 if k == 'front' else 3.2); S = (car.nose if k == 'front' else car.tail).G[::4, ::4].reshape(-1, 3); P = (lo(S[:, 1:], S[:, 0], y, h), y, h)
        P = [np.asarray(p, np.float32) for p in P]; n1 = noise(P, 2.2, 1); n2 = noise(P, 9, 2); mott = np.clip(.5+.30*n1+.20*n2, 0, 1)[..., None]
        c = lin(32, 7, 9)*(1-mott)+lin(70, 16, 19)*mott; c = c*(1+.35*np.clip(noise(P, 3.1, 9)[..., None], -1, 1)*np.array([.45, .3, .3]))
        d1 = cracks(P, 7, 3, .05); d2 = cracks(P, 19, 4, .02); pres = np.clip(.5+.8*noise(P, 3.5, 5), 0, 1); v1 = np.exp(-(d1/.0012)**2)*(.10+.75*pres**1.5); v2 = np.exp(-(d2/.0011)**2)*np.clip(pres-.35, 0, 1)*.8; halo = np.exp(-d1/.010)*.22*pres
        c = c*(1-halo[..., None])+lin(128, 40, 34)*halo[..., None]; v = np.clip(v1*.55+v2*.40, 0, 1)[..., None]; vc = np.where((noise(P, 2.0, 6) > .25)[..., None], lin(206, 138, 76), lin(168, 84, 62)); c = c*(1-v)+vc*v
        r = np.random.default_rng(8); fl = gaussian_filter((r.random(X.shape) > .9988).astype(np.float32), .9)*6*np.clip(pres*1.3-.2, 0, 1); fl = np.clip(fl, 0, 1)[..., None]; c = c*(1-fl)+lin(240, 190, 110)*fl
        spark = (r.random(X.shape).astype(np.float32)-.5)*.16; c = c*(1+spark[..., None]); ro = .36+.05*n2+.10*v[..., 0]; me = np.full(X.shape, .50)+.4*np.maximum(v[..., 0], fl[..., 0])
        H, W = X.shape; st = .022/m; T = traces(W, H, dict(side=26, top=75, front=12, rear=16)[k], 20, st, (1, 2), [CY, BL, BL, MG]); mask = np.clip(.45+.9*noise(P, 1.6, 12), 0, 1)[..., None]
        if k == 'side': mask = mask*np.where((h > .74) | (a < 1.5+door_at[1]) | (a > 2.95+door_at[1]), 1, 0)[..., None]; sh = lambda q: np.roll(q, (int(door_at[0]/m), int(door_at[1]/m)), (0, 1)); T2, dark = map(sh, door(W, H, m, ROW[k][0])); T2 = T2*door_k; dk = gaussian_filter(dark, .012/m)[..., None]; c = c*(1-dk*.80)
        if k == 'top': mask = mask*(.25+.75*np.clip((np.abs(h)-.25)/.25, 0, 1))[..., None]
        e = T*mask*.30; c = c*(1-.55*(T*mask).max(-1, keepdims=True))+.5*T**2*mask; em = (e+glow(e, .004/m)*.5)
        if k == 'side': em = em+T2*.62+glow(T2, .005/m)*.35+glow(T2, .016/m)*.15; c = c*(1-T2.max(-1, keepdims=True)*.8)+T2**2*.5
        base[ix], rough[ix], metal[ix], emit[ix] = c, ro, me, em
    f = lambda a: a[::-1]; save(f(srgb(base)), f'{out}/paint_base.png'); save(f(np.stack([np.ones_like(rough), rough, metal], -1)), f'{out}/paint_orm.png'); save(f(np.clip(emit, 0, 1)**.8), f'{out}/paint_emit.png')
def door(W, H, m, y0):
    """The lit circuit on the door, traced from the picture."""
    s = 2; im = Image.new('RGB', (W*s, H*s)); d = ImageDraw.Draw(im); dk = Image.new('L', (W, H)); X = lambda a, b: (((a-25)*.002917+.07)/m*s, ((478-b)*.002917)/m*s); w = max(1, int(.0035/m*s))
    L = lambda q, c, k=1.: d.line([X(*p) for p in q], fill=tuple(int(v) for v in c), width=max(1, int(w*k)), joint='curve')
    ImageDraw.Draw(dk).polygon([tuple(v/s for v in X(*p)) for p in ((572, 258), (1000, 252), (985, 345), (950, 385), (574, 385))], fill=255)
    for i in range(5): o = i*7; L([(632, 268+o), (700, 268+o), (742-o*.3, 268+o), (775-o*.4, 300+o*.55), (828+o*.4, 300+o*.55), (868+o*.3, 268+o), (1000, 268+o)], CY, .9 if i else 1.5)
    for i in range(3): o = i*7; L([(578, 308+o), (700, 308+o), (745, 338+o*.7), (850, 338+o*.7), (880, 312+o), (985, 308+o)], MG if i < 2 else BL, .8)
    for i in range(3): L([(790, 372+i*6), (860, 372+i*6), (890, 345+i*6), (975, 345+i*6)], CY if i == 0 else BL, .9)
    for i in range(3): L([(580, 345+i*7), (620, 345+i*7), (640, 358+i*5), (760, 358+i*5)], GO, .7)
    d.rectangle([*X(590, 300), *X(626, 258)][0:2]+[*X(626, 258)], outline=CY, width=w) if X(590, 300)[1] < X(626, 258)[1] else None; L([(598, 268), (618, 268), (618, 290), (598, 290), (598, 268)], CY, 1.2); L([(604, 274), (612, 274), (612, 284), (604, 284), (604, 274)], BL, 1.5)
    for i in range(5): L([(628+i*11, 350), (628+i*11, 380)], BL if i % 2 else CY, 1.6)
    L([(690, 192), (775, 192), (800, 216)], CY, 1.0); L([(775, 196), (792, 196), (803, 216), (786, 216), (775, 196)], CY, 3.2)
    for i in range(3): L([(580, 212+i*9), (660-i*12, 212+i*9), (680-i*12, 200+i*9), (765, 200+i*9)], BL, .7)
    for i in range(4): L([(575, 252-i*0), (1000, 247)], (60, 30, 60), .6)
    return np.asarray(im.resize((W, H), 3)).astype(np.float32)/255, np.asarray(dk).astype(np.float32)/255
def small(out):
    r = np.random.default_rng(1); f = font
    # red stays at 1 in every _orm sheet: with a mid red, Unreal takes the blue-ish gold sheet for a normal map and drops its metal
    # gold: u runs along the piece, v is how proud it stands
    H, W = 512, 1024; v = np.linspace(1, 0, H)[:, None]; n = gaussian_filter(r.standard_normal((H, W)), (10, 14), mode='wrap'); n /= n.std(); n2 = gaussian_filter(r.standard_normal((H, W)), 2, mode='wrap'); n2 /= n2.std(); q = np.clip((v+.012*n-.02)/.72, 0, 1)**.9
    c = lin(34, 21, 13)*(1-q[..., None])+lin(166, 124, 82)*q[..., None]; c = c*(1+.02*n2[..., None]); save(srgb(c), f'{out}/gold_base.png'); ro = np.clip(.56-.22*q+.012*n+.01*n2, .14, .8); save(np.stack([np.ones_like(ro), ro, np.ones_like(ro)*(.85+.15*q)], -1), f'{out}/gold_orm.png')
    # engraved ground for the flat gold plates: hammered, darker, tiles every quarter metre
    N = 1024; n = gaussian_filter(r.standard_normal((N, N)), 9, mode='wrap'); n /= n.std(); y, x = np.mgrid[0:N, 0:N]; n2 = gaussian_filter(r.standard_normal((N, N)), 1.5, mode='wrap'); n2 /= n2.std(); h = np.abs(n); gy, gx = np.gradient(h); nx, ny = -gx*5, gy*5; nz = 1/np.sqrt(nx**2+ny**2+1); save(np.stack([nx*nz*.5+.5, ny*nz*.5+.5, nz*.5+.5], -1), f'{out}/plate_normal.png'); q = np.clip(.25+.35*h, 0, 1)[..., None]; save(srgb((lin(52, 31, 17)*(1-q)+lin(150, 112, 74)*q)*(1+.08*n2[..., None])), f'{out}/plate_base.png'); save(np.stack([np.ones((N, N)), np.clip(.42-.08*h+.04*n2, .2, .8), np.ones((N, N))*.95], -1), f'{out}/plate_orm.png')
    # glass circuits
    for nm, sz, k, sd in (('glass_side', (1024, 288), 15, 5), ('glass_rear', (1024, 1024), 34, 6)): T = traces(*sz, k, sd, 24, (1, 3), [CY, CY, CY, BL]); g = np.linspace(0, 1, sz[0])[None, :, None]; T = T*(np.clip((g-.45)*2.2, .0, 1) if nm == 'glass_side' else .9); save(np.clip(T+glow(T, 5)*.7, 0, 1), f'{out}/{nm}_emit.png')
    # lamps
    N = 512; y, x = np.mgrid[-1:1:N*1j, -1:1:N*1j]; R = np.hypot(x, y); A = np.arctan2(y, x); fac = .5+.5*np.cos(A*24); ring = lambda c, w: np.exp(-((R-c)/w)**2)
    k = np.clip(np.exp(-(R/.26)**2)*1.5+.25*ring(.50, .03)+ring(.90, .03)*.55+.16*(.3+.7*fac)*(R > .3)*(R < .86)+.05, 0, 1); save(np.stack([k**2.2*.62+.02*k, k**1.25*.84, k**.7], -1), f'{out}/lamp_head_emit.png')
    k = np.clip(np.exp(-(R/.55)**2)*.9+ring(.9, .05)*.5+.15, 0, 1); save(np.stack([k**2*.55, k*.72, k**.8], -1), f'{out}/lamp_fog_emit.png')
    dots = (.5+.5*np.cos(x*70))*(.5+.5*np.cos(y*70)); k = np.clip(.16+.62*ring(.80, .09)+.75*np.exp(-(R/.34)**2)+.45*dots*(R < .68), 0, 1); save(np.stack([k**2.6*.45+.01, k**1.3*.66, k**.6], -1), f'{out}/lamp_tail_emit.png')
    def txt(nm, w, h, s, col, sz, bg=(4, 8, 14), frame=True):
        im = Image.new('RGB', (w, h), bg); d = ImageDraw.Draw(im); word(d, w/2, h/2, s, f(sz), fill=col, stroke_width=max(1, sz//28), stroke_fill=col); 
        if frame: d.rectangle([w*.03, h*.07, w*.97, h*.93], outline=tuple(v//2 for v in col), width=3)
        a = np.asarray(im).astype(float)/255; save(np.clip(a+glow(a, 6)*.6, 0, 1), f'{out}/{nm}_emit.png')
    txt('screen', 768, 352, 'Liberté', CY, 150); txt('sillscreen', 1024, 96, 'BAROQUE  CIRCUIT  V8', (70, 170, 210), 50, frame=False)
    w, h = 1024, 192; im = Image.new('RGB', (w, h), (3, 4, 6)); d = ImageDraw.Draw(im)
    for s in (-1, 1):
        for i in range(4): d.line([(w/2+s*120, 50+i*22), (w/2+s*(210+i*12), 50+i*22), (w/2+s*(240+i*12), 80+i*14), (w/2+s*470, 80+i*14)], fill=BL if i % 2 else CY, width=3)
        d.rectangle(sorted([w/2+s*300, w/2+s*380])[:1]+[40]+sorted([w/2+s*300, w/2+s*380])[1:]+[70], outline=CY, width=3)
    a = np.asarray(im)/255.; save(np.clip(a*.6+glow(a, 6)*.5, 0, 1), f'{out}/tailpanel_emit.png')
    g = np.zeros((96, 512, 3)); 
    for i in range(5): g[10+i*17:20+i*17] = np.array([.12, .55, 1])*(.45+.55*(np.sin(np.arange(512)*.55+i) > -.3))[:, None]
    save(np.clip(g+glow(g, 4)*.5, 0, 1), f'{out}/scoopgrid_emit.png')
    im = Image.new('RGB', (512, 512), (46, 5, 8)); d = ImageDraw.Draw(im); c = (236, 178, 118)
    for q in (30, 62): d.ellipse([q, q, 512-q, 512-q], outline=c, width=7)
    P = lambda t, r_: (256+r_*np.cos(t), 256-r_*np.sin(t))      # eight-pointed rose
    for i in range(8): t = i*np.pi/4; q = 178 if i % 2 == 0 else 120; d.polygon([P(t, q), P(t+np.pi/8, 46), P(t, 26), P(t-np.pi/8, 46)], outline=c, fill=c if i % 2 == 0 else (120, 52, 34), width=3)
    d.ellipse([226, 226, 286, 286], fill=(46, 5, 8), outline=c, width=6)
    a = np.asarray(im)/255.; save(np.clip(a*.8+glow(a, 9)*.5, 0, 1), f'{out}/badge_emit.png')
def tyre(out, sl, n=26):
    """Tread and sidewall. v runs across the section; sidewall first, then tread, then the inner wall."""
    W, H = 4096, 1024; u = np.arange(W)/W; v = (np.arange(H)+.5)/H; U, V = np.meshgrid(u, v); va, vb = sl[24], sl[28]; t = (V-va)/(vb-va); tread = (t > 0) & (t < 1); h = np.ones((H, W)); 
    for g in (.2, .4, .6, .8): h = np.minimum(h, np.clip((np.abs(t-g)-.018)/.008, 0, 1))
    k = 70; ph = (U*k+np.abs(t-.5)*2.2) % 1; sip = np.clip((np.abs(ph-.5)-.055)/.03, 0, 1); h = np.where(np.abs(t-.5) > .1, np.minimum(h, sip), h); h = np.where(tread, h, 1.); side = (V < va); s = V/va
    rib = .5+.5*np.cos(U*2*np.pi*360); h = np.where(side & (s > .80), .6+.4*rib, h); gy, gx = np.gradient(gaussian_filter(h, 1, mode='wrap')); nx, ny = -gx*1.6, -gy*1.6; nz = 1/np.sqrt(nx**2+ny**2+1); save(np.stack([nx*nz*.5+.5, -ny*nz*.5+.5, nz*.5+.5], -1)[::-1], f'{out}/tyre_normal.png')
    c = (.014+.010*h)[..., None]*np.ones(3); save(srgb(c)[::-1], f'{out}/tyre_base.png'); E = np.zeros((H, W, 3)); band = np.exp(-((s-.64)/.018)**2)*side; E += band[..., None]*np.array([.05, .03, .016])
    y0, y1 = int(.34*va*H), int(.56*va*H); im = Image.new('RGB', (W, max(8, y1-y0))); d = ImageDraw.Draw(im); hh = im.height
    for i in range(4): word(d, W*(i+.5)/4, hh*.56, 'LIBERTÉ  GT', font(int(hh*.80)), fill=(44, 28, 15))
    E[y0:y1] += np.asarray(im)[::1]/255.; save(np.clip(E, 0, 1)[::-1], f'{out}/tyre_emit.png')
