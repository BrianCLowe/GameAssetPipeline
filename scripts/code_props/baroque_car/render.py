"""Renders the exported GLB itself in a dark studio with a wet floor, from the four views of the picture and a few more.
    python render.py --glb out/car/SM_BaroqueCar.glb --out out/car --views side,front"""
import argparse, bpy, math, os, numpy as np
from mathutils import Vector
from scipy.ndimage import gaussian_filter
from PIL import Image
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--glb', required=True); ap.add_argument('--out', required=True); ap.add_argument('--views', default='side,front,top,rear'); ap.add_argument('--scale', type=float, default=1.); ap.add_argument('--samples', type=int, default=32); ap.add_argument('--prefix', default='r_'); ap.add_argument('--yaw', type=float, default=0, help='turn the model so that its nose points to +X'); ap.add_argument('--exposure', type=float, default=1.)
a = ap.parse_args(); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=os.path.abspath(a.glb)); sc = bpy.context.scene
if a.yaw: bpy.ops.object.empty_add(); e = bpy.context.object; [setattr(o, 'parent', e) for o in sc.objects if o.parent is None and o is not e]; e.rotation_euler[2] = math.radians(a.yaw)
sc.render.engine = 'CYCLES'; sc.cycles.samples = a.samples; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 6; sc.cycles.sample_clamp_indirect = 4
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.012, .016, .026, 1)
bpy.ops.mesh.primitive_plane_add(size=60); fl = bpy.context.object; m = bpy.data.materials.new('floor'); m.use_nodes = True; nt = m.node_tree; p = nt.nodes['Principled BSDF']; p.inputs['Base Color'].default_value = (.010, .011, .014, 1); n = nt.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1.6; n.inputs['Detail'].default_value = 8; r = nt.nodes.new('ShaderNodeMapRange'); r.inputs[1].default_value = .35; r.inputs[2].default_value = .65; r.inputs[3].default_value = .12; r.inputs[4].default_value = .38; nt.links.new(n.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], p.inputs['Roughness']); fl.data.materials.append(m)
def area(loc, tgt, sx, sy, pw, col=(1, 1, 1)):
    l = bpy.data.lights.new('a', 'AREA'); l.shape = 'RECTANGLE'; l.size = sx; l.size_y = sy; l.energy = pw; l.color = col; o = bpy.data.objects.new('a', l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False; o.visible_glossy = True
area((0, 0, 4.2), (0, 0, 0), 6.5, 2.2, 150, (.86, .92, 1))
for s in (1, -1): area((-.3, s*4.6, 2.9), (0, 0, .7), 7, 1.5, 170, (1, .93, .88)); area((0, s*5.5, .9), (0, 0, .6), 8, .5, 30, (.6, .75, 1))
area((6.5, 0, 2.6), (2.2, 0, .6), 2.8, 1.4, 90, (.85, .92, 1)); area((-6.5, 0, 2.6), (-2.2, 0, .7), 2.8, 1.4, 110, (1, .9, .85))
V = dict(right=((.9, -6, .8), (.55, 0, .42), 62, 1400, 620), side=((.07, 14, .9), (.07, 0, .62), 97, 1630, 520), front=((9.5, 0, .80), (0, 0, .60), 120, 980, 620), top=((-.07, 0, 14), (-.07, .001, 0), 98, 1320, 580), rear=((-5.9, 3.9, 1.15), (-.55, .10, .55), 52, 1316, 600), hero=((5.2, 3.6, 1.05), (.25, .05, .52), 50, 1600, 900), wheel=((3.6, 3.2, .75), (1.2, .7, .5), 60, 1200, 900), nose=((4.6, 1.2, .8), (2.1, .1, .5), 60, 1200, 900), haunch=((-2.6, 3.4, 1.35), (-1.3, .7, .75), 60, 1200, 900), roof=((3.4, 2.2, 3.1), (.4, 0, .9), 50, 1200, 900))
for k in a.views.split(','):
    loc, t, lens, rx, ry = V[k]; c = bpy.data.cameras.new(k); c.lens = lens; o = bpy.data.objects.new(k, c); sc.collection.objects.link(o); o.location = loc; q = (Vector(t)-Vector(loc)).to_track_quat('-Z', 'Y'); o.rotation_euler = q.to_euler(); 
    if k == 'top': o.rotation_euler = (0, 0, math.pi)
    sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = int(rx*a.scale), int(ry*a.scale); sc.render.image_settings.file_format = 'OPEN_EXR'; f = f'{os.path.abspath(a.out)}/{a.prefix}{k}'; sc.render.filepath = f+'.exr'; bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(f+'.exr'); W, H = im.size; x = np.empty(W*H*4, np.float32); im.pixels.foreach_get(x); x = x.reshape(H, W, 4)[::-1, :, :3]*a.exposure; os.remove(f+'.exr')
    b = np.clip(x-1.0, 0, 12); s = W/1600; gl = sum(k_*np.stack([gaussian_filter(b[..., i], g*s) for i in range(3)], -1) for g, k_ in ((4, .10), (16, .10), (60, .10))); st = np.stack([gaussian_filter(b[..., i], (1.3*s, 90*s)) for i in range(3)], -1)*np.array([.25, .5, 1])*.14; x = x+gl+st
    y = (x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); y = np.clip(y, 0, 1); y = np.where(y <= .0031308, 12.92*y, 1.055*y**(1/2.4)-.055); Image.fromarray((y*255+.5).astype(np.uint8)).save(f+'.png')
