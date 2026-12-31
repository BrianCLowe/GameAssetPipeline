"""Renders the exported GLB itself, not the working scene."""
import argparse, bpy, math, os
from mathutils import Vector
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--out', required=True, help='folder used with build.py')
ap.add_argument('--views', default='front,handle', help='front, back, angle, handle, hinge, low'); ap.add_argument('--scale', type=float, default=1.); ap.add_argument('--samples', type=int, default=40)
args = ap.parse_args()
if 'back' in args.views.split(',') and args.views != 'back': ap.error('render back on its own: its lights are on the other side')
OUT, names, K, spp = os.path.abspath(args.out), args.views.split(','), args.scale, args.samples
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f'{OUT}/SM_MedievalDoor.glb')
sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = spp; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 5
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes['Background'] if 'Background' in nt.nodes else nt.nodes.new('ShaderNodeBackground')
tc = nt.nodes.new('ShaderNodeTexCoord'); sx = nt.nodes.new('ShaderNodeSeparateXYZ'); rp = nt.nodes.new('ShaderNodeValToRGB')
nt.links.new(tc.outputs['Generated'], sx.inputs[0]); nt.links.new(sx.outputs[2], rp.inputs[0]); nt.links.new(rp.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .55
if not bg.outputs[0].links:
    wo = nt.nodes.new('ShaderNodeOutputWorld'); nt.links.new(bg.outputs[0], wo.inputs[0])
rp.color_ramp.elements[0].color = (.10, .085, .07, 1); rp.color_ramp.elements[1].color = (.62, .72, .88, 1)
def plane(size, loc, rot, c):
    bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=rot); m = bpy.data.materials.new('b'); m.use_nodes = True
    p = m.node_tree.nodes.get('Principled BSDF'); p.inputs['Base Color'].default_value = (*c, 1); p.inputs['Roughness'].default_value = .9; bpy.context.object.data.materials.append(m)
sgn = -1 if 'back' in names else 1
plane(14, (0, 0, -.004), (0, 0, 0), (.20, .19, .18)); plane(14, (0, .45*sgn, 0), (math.pi/2, 0, 0), (.30, .29, .28))
def area(loc, tgt, size, power, col):
    l = bpy.data.lights.new('a', 'AREA'); l.size = size; l.energy = power; l.color = col; o = bpy.data.objects.new('a', l); sc.collection.objects.link(o)
    o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
s = sgn
area((-2.3, -1.9*s, 3.3), (.6, 0, 1.1), .5, 330, (1, .90, .77)); area((3.2, -2.6*s, 1.6), (.6, 0, 1.0), 2.2, 60, (.72, .84, 1))
C = dict(front=((.574, -6.4, 1.22), (.574, 0, 1.105), 85, 1000, 1500), handle=((.60, -1.05, 1.28), (.94, 0, 1.0), 52, 1500, 1125),
    hinge=((.62, -1.15, 1.52), (.40, 0, 1.64), 48, 1500, 1125), low=((.2, -1.2, .62), (.42, 0, .30), 45, 1500, 1125),
    angle=((-1.9, -3.9, 1.75), (.56, 0, 1.08), 62, 1000, 1500), back=((.574, 6.4, 1.22), (.574, 0, 1.105), 85, 1000, 1500))
for n in names:
    loc, t, lens, rx, ry = C[n]; c = bpy.data.cameras.new(n); c.lens = lens; o = bpy.data.objects.new(n, c); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(t)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.camera = o
    sc.render.resolution_x, sc.render.resolution_y = int(rx*K), int(ry*K); sc.render.filepath = f'{OUT}/r_{n}.png'; bpy.ops.render.render(write_still=True)
