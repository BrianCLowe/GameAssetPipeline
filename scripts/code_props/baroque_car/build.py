"""Build the baroque muscle car: geometry, textures and a GLB, all from code.

    python build.py --out out/car              # full size
    python build.py --out out/car --res 2048   # quicker, smaller paint sheet
"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
import surfaces as tex; from parts import build, SHEET, ROW; from scene import to_blender
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--out', required=True); ap.add_argument('--res', type=int, default=4096); ap.add_argument('--keep-textures', action='store_true', help='reuse the textures already in --out'); ap.add_argument('--tripo', metavar='WORK', help='build on the shape measured from a Tripo model: the folder tripo_shape/measure.py wrote')
a = ap.parse_args(); OUT = os.path.abspath(a.out); TX = OUT+'/textures'; os.makedirs(TX, exist_ok=True); t0 = time.time(); log = lambda *x: print(f'[{time.time()-t0:5.1f}s]', *x, flush=True)
more, door = {}, {}
if a.tripo:
    import shutil; W = os.path.abspath(a.tripo); os.environ['TRIPO_SHAPE_WORK'] = W; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tripo_shape')); import hybrid; build, more, door = hybrid.build2, hybrid.MATERIALS, dict(door_at=(.06, .09), door_k=.76)
    for k in ('base', 'orm', 'normal', 'emit'): shutil.copyfile(f'{W}/tripo_{k}.png', f'{TX}/tripo_{k}.png')
bpy.ops.wm.read_factory_settings(use_empty=True); car = build(log)
if not (a.keep_textures and os.path.exists(TX+'/paint_base.png')): tex.paint(car, TX, a.res, SHEET, ROW, **door); log('paint')
tex.small(TX); tex.tyre(TX, car.tyre_v); log('textures')
# name: colour, metal, roughness, then options
M = dict(paint=dict(t=1, coat=.55, e=1.5), gold=dict(t=1), plate=dict(t=1), black=dict(c=(.012, .012, .014), r=.6), tyre=dict(t=1, r=.62, e=1.2), chrome=dict(c=(.82, .83, .86), m=1, r=.08), redmetal=dict(c=(.20, .008, .012), m=.85, r=.22, coat=1), disc=dict(c=(.10, .098, .10), m=1, r=.42), darkmetal=dict(c=(.05, .05, .06), m=.9, r=.32), leather=dict(c=(.030, .012, .018), r=.5),
    glass_side=dict(c=(.010, .016, .024), r=.03, alpha=.72, e=.5), glass_rear=dict(c=(.010, .016, .024), r=.03, alpha=.80, e=.35), glass_wind=dict(c=(.010, .016, .022), r=.03, alpha=.62), lamp_head=dict(c=(.10, .22, .42), r=.05, e=6.), lamp_fog=dict(c=(.10, .22, .42), r=.05, e=4.), lamp_tail=dict(c=(.01, .05, .16), r=.06, e=7.), lamp_amber=dict(c=(.45, .09, .008), r=.12, ec=(1, .16, .008), e=.75),
    glow_ice=dict(c=(.08, .22, .45), ec=(.10, .42, 1), e=3.5), glow_deep=dict(c=(.01, .03, .08), ec=(.02, .12, .38), e=1.2, r=.15), scoopgrid=dict(c=(.01, .01, .01), e=1.8), screen=dict(c=(.01, .01, .01), e=1.3, r=.1), sillscreen=dict(c=(.01, .01, .01), e=1.3, r=.1), badge=dict(c=(.06, .006, .008), e=.8, r=.1, m=.3), tailpanel=dict(c=(.01, .01, .01), e=2.5, r=.1))
M.update(more)
# panels, leaves and rims are open sheets whose backs show at edges and gaps, so every material is exported two-sided
def material(n, c=(1, 1, 1), m=0., r=.5, t=0, coat=0, e=0., ec=None, alpha=1.):
    mt = bpy.data.materials.new('M_Car_'+n); mt.use_nodes = True; mt.use_backface_culling = False; nt = mt.node_tree; p = nt.nodes['Principled BSDF']; p.inputs['Base Color'].default_value = (*c, 1); p.inputs['Metallic'].default_value = m; p.inputs['Roughness'].default_value = r; p.inputs['Alpha'].default_value = alpha
    def img(k, data):
        f = f'{TX}/{n}_{k}.png'
        if not os.path.exists(f): return None
        x = nt.nodes.new('ShaderNodeTexImage'); x.image = bpy.data.images.load(f); x.image.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; return x
    if t and (x := img('base', 0)): nt.links.new(x.outputs[0], p.inputs['Base Color'])
    if t and (x := img('orm', 1)): s = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(x.outputs[0], s.inputs[0]); nt.links.new(s.outputs[1], p.inputs['Roughness']); nt.links.new(s.outputs[2], p.inputs['Metallic'])
    if t and (x := img('normal', 1)): q = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(x.outputs[0], q.inputs['Color']); nt.links.new(q.outputs[0], p.inputs['Normal'])
    if coat: p.inputs['Coat Weight'].default_value = coat; p.inputs['Coat Roughness'].default_value = .10
    if e:
        p.inputs['Emission Strength'].default_value = e; x = img('emit', 0)
        if x: nt.links.new(x.outputs[0], p.inputs['Emission Color'])
        elif ec: p.inputs['Emission Color'].default_value = (*ec, 1)
    if alpha < 1: mt.surface_render_method = 'BLENDED'
    return mt
mats = {k: material(k, **v) for k, v in M.items()}; obs = to_blender(car.S.parts, mats); tri = {o.name: len(o.data.polygons) for o in obs}; log('triangles', sum(tri.values()), tri)
root = bpy.data.objects.new('SM_BaroqueCar', None); bpy.context.scene.collection.objects.link(root)
for o in obs: o.parent = root
bpy.context.view_layer.update(); bb = np.array([o.matrix_world@v.co for o in obs for v in list(o.data.vertices)[::50]]); log('size', np.ptp(bb, 0).round(3), 'lowest', bb[:, 2].min().round(4))
bpy.ops.export_scene.gltf(filepath=OUT+'/SM_BaroqueCar.glb', export_format='GLB', export_image_format='AUTO', export_tangents=False, export_yup=True); log('GLB', round(os.path.getsize(OUT+'/SM_BaroqueCar.glb')/1e6, 1), 'MB')
