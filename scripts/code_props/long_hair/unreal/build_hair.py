"""The hair files Unreal needs, for the character fitted in out/tina_bust.npz.
out/Tina_loose.abc: long loose. out/gold4: high updo with gold, every hanging braid as its own groom (b2, b3, b4), the rest of the hair
(rest), the gold in pieces per braid, and the vine with its chains as one piece for the head."""
import work
import subprocess
import sys
import time
import numpy as np
import bpy
from fit import backward

o = work.W / 'out'
b = str(o / 'tina_bust.npz')
g = o / 'gold4'
g.mkdir(exist_ok=True)


def start(*c):
    return subprocess.Popen([sys.executable, str(work.HAIR / c[0]), *map(str, c[1:])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), c


def fin(ps):
    bad = 0
    for p, c in ps:
        out = p.communicate()[0]
        print('>>', *c[:2], 'exit', p.returncode, '\n' + out[-1200:], flush=True)
        bad |= p.returncode
    if bad:
        sys.exit(1)


t = time.time()
loose, plain, jewels = o / 'tina_loose.npz', g / 'plain.npz', g / 'jewels.npz'
fin([start('groom.py', f'bust={b}', f'out={loose}')])
tied = ('tied.py', 'style=cascade', f'bust={b}', f'loose={loose}', 'N=45000')
fin([start('export_abc.py', loose, o / 'Tina_loose.abc', 40, 1200, '--bust', b), start(*tied, f'out={plain}'), start(*tied, f'out={jewels}', 'jewels=1')])
fin([start('jewelry.py', f'bust={b}', f'hair={jewels}', f'out={g / f"b{i}"}', 'glb=1', f'split={i}') for i in (2, 3, 4)])
# only the hanging braids are drawn in by their cuffs; the rest keeps its plain shape
a = dict(np.load(plain))
n = np.load(g / 'b2_hair.npz')
m = np.isin(a['group'], (2, 3, 4))
assert np.array_equal(a['group'], n['group'])
a['P'][m] = n['P'][m]
a['W'][m] = n['W'][m]
np.savez(g / 'tina.npz', **a)
# what is left of the gold when the braids' pieces are gone sits on the head
w = np.load(g / 'b2.npz')
v, f = w['v'], w['f']
K = lambda x: np.ascontiguousarray(x).view('V12').ravel()
gone = np.zeros(len(v), bool)
for i in (2, 3, 4):
    for k in np.load(g / f'b{i}_pieces.npz')['names']:
        gone |= np.isin(K(v), K(np.load(g / f'b{i}_{k}.npz')['v']))
k = ~gone
F = (np.cumsum(k) - 1)[f[k[f].all(1)]]
x = backward(v[k].astype('f8'), np.load(b)['q'])
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('Vine')
me.from_pydata((x * .01).tolist(), [], F.tolist())
me.polygons.foreach_set('use_smooth', [True] * len(F))
me.materials.append(bpy.data.materials.new('Gold'))
ob = bpy.data.objects.new('Vine', me)
bpy.context.scene.collection.objects.link(ob)
bpy.ops.export_scene.gltf(filepath=str(g / 'vine.glb'))
fin([start('export_abc.py', g / 'tina.npz', g / f'{k}.abc', 150, 1200, '--bust', b, '--parts', '--rope', 1, '--only', v)
     for k, v in dict(rest='0,4,5', b2='1', b3='2', b4='3').items()])
print('all', round(time.time() - t), 's')
