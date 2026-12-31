"""Head and tunic to style the hair on: the MakeHuman base mesh, released as CC0 by its authors. Usage: bust.py out/bust.npz"""
import argparse, urllib.request
from pathlib import Path
import igl, numpy as np

SRC = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/"
FILES = {"base.obj": "3dobjs/base.obj",
         "shape.target": "targets/macrodetails/caucasian-female-young.target",
         "build.target": "targets/macrodetails/universal-female-young-averagemuscle-averageweight.target"}

def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("out", type=Path); a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (a.out.parent / name).exists():
            urllib.request.urlretrieve(SRC + url, a.out.parent / name)
    verts, faces, group = [], [], None
    for line in open(a.out.parent / "base.obj"):
        p = line.split()
        if not p: continue
        if p[0] == "v": verts.append([float(x) for x in p[1:4]])
        elif p[0] == "g": group = p[1]
        elif p[0] == "f": faces.append((group, [int(x.split("/")[0]) - 1 for x in p[1:]]))
    v = np.array(verts)
    for name in ("shape.target", "build.target"):
        for line in open(a.out.parent / name):
            p = line.split()
            if p and p[0][0] != "#": v[int(p[0])] += [float(x) for x in p[1:4]]
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1) * 10                 # cm, Z up, face looks along -Y
    crown = max(v[f][:, 2].max() for g, f in faces if g == "body")
    v[:, 2] -= crown                                                    # origin at crown height
    def part(names, floor=-62):
        tri = []
        for g, f in faces:
            if g in names and v[f][:, 2].min() > floor:
                tri.append(f[:3])
                if len(f) == 4: tri.append([f[0], f[2], f[3]])
        used, idx = np.unique(np.array(tri), return_inverse=True)
        return v[used], idx.reshape(-1, 3)
    bv, bf = part({"body"}); ev, ef = part({"helper-l-eye", "helper-r-eye"}); sv, sf = part({"helper-tights"})
    # tunic: body-suit helper mesh, let out a little and cut to a round neck
    fn = np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]]); n = np.zeros_like(sv)
    for i in range(3): np.add.at(n, sf[:, i], fn)
    sv = sv + .42 * n / (np.linalg.norm(n, axis=1)[:, None] + 1e-9)
    sv, sf = igl.loop(sv, sf.astype("i8"), 2)
    c = sv[sf].mean(1)
    sf = sf[(np.abs(c[:, 0]) > 10) | (c[:, 2] < -25.3 - np.clip(-c[:, 1], 0, 9) * .6)]
    used, idx = np.unique(sf, return_inverse=True)
    cv, cf = sv[used], idx.reshape(-1, 3)
    edge = max((np.array(l) for l in igl.boundary_loop_all(cf)), key=lambda l: cv[l][:, 2].mean() if len(l) > 20 else -99)
    for _ in range(30): cv[edge] = .5 * cv[edge] + .25 * (cv[np.roll(edge, 1)] + cv[np.roll(edge, -1)])
    np.savez(a.out, bv=bv, bf=bf, ev=ev, ef=ef, cv=cv, cf=cf)

if __name__ == "__main__":
    main()
