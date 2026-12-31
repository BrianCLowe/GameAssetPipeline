"""Preview pictures of the strands on the bust. Usage: render.py --bust out/bust.npz --hair out/hair.npz --out out/ --views front,face,back"""
import bpy,numpy as np,sys,math,argparse
from mathutils import Vector
ap=argparse.ArgumentParser()
ap.add_argument('--bust',default='out/bust.npz')
ap.add_argument('--hair',default='');ap.add_argument('--out',default='out/');ap.add_argument('--views',default='front,q,side,back')
ap.add_argument('--res',type=int,default=700);ap.add_argument('--spp',type=int,default=48);ap.add_argument('--sub',type=int,default=1)
ap.add_argument('--color',default='brown');ap.add_argument('--jewels',default='');ap.add_argument('--zoom',type=float,default=1);ap.add_argument('--rad',type=float,default=1.)
a=ap.parse_args()
bpy.ops.wm.read_factory_settings(use_empty=True)
S=bpy.context.scene;S.render.engine='CYCLES';C=S.cycles
C.samples=a.spp;C.use_denoising=True;C.max_bounces=12;C.transparent_max_bounces=16
S.render.threads_mode='AUTO';S.view_settings.view_transform='AgX';S.view_settings.look='AgX - Medium High Contrast'
S.cycles_curves.shape='RIBBONS'
def mat(n,col,rough,sss=0,**k):
    m=bpy.data.materials.new(n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough
    b.inputs['Specular IOR Level'].default_value=.2 if sss else .5
    if sss:b.inputs['Subsurface Weight'].default_value=sss;b.inputs['Subsurface Radius'].default_value=(1,.4,.2);b.inputs['Subsurface Scale'].default_value=.6
    return m
def mesh(n,v,f,m,sub=2):
    me=bpy.data.meshes.new(n);me.from_pydata(v.tolist(),[],f.tolist());me.update()
    me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
    o=bpy.data.objects.new(n,me);S.collection.objects.link(o);me.materials.append(m)
    if sub:
        s=o.modifiers.new('s','SUBSURF');s.levels=s.render_levels=sub
    return o
d=np.load(a.bust)
skin=mat('skin',(.62,.43,.34),.5,.25)
body=mesh('body',d['bv'],d['bf'],skin)
if len(d['ef']):mesh('eyes',d['ev'],d['ef'],mat('eye',(.5,.45,.42),.25))
if len(d['cf']):
    o=mesh('cloth',d['cv'],d['cf'],mat('cloth',(.055,.085,.075),.85),0);s=o.modifiers.new('t','SOLIDIFY');s.thickness=.25;s.offset=0
if a.hair:
    h=np.load(a.hair)
    # tint the scalp under the hair, as a game character's skin texture would
    from scipy.spatial import cKDTree
    q=cKDTree(h['P'][:,0]).query(d['bv'],k=12)[0][:,-1];at=body.data.attributes.new('scalp','FLOAT','POINT');at.data.foreach_set('value',np.clip(1.6-q*2.4,0,.85).astype('f4'))
    nt=skin.node_tree;n1=nt.nodes.new('ShaderNodeAttribute');n1.attribute_name='scalp';mx=nt.nodes.new('ShaderNodeMix');mx.data_type='RGBA'
    mx.inputs[6].default_value=(.62,.43,.34,1);mx.inputs[7].default_value=(.10,.055,.035,1);nt.links.new(n1.outputs['Fac'],mx.inputs[0]);nt.links.new(mx.outputs[2],nt.nodes['Principled BSDF'].inputs['Base Color'])
    P=h['P'][::a.sub].astype('f4');W=h['W'][::a.sub].astype('f4')*a.rad*math.sqrt(a.sub)
    n,k,_=P.shape
    cu=bpy.data.hair_curves.new('hair');cu.add_curves([k]*n)
    cu.attributes['position'].data.foreach_set('vector',P.ravel())
    at=cu.attributes.get('radius') or cu.attributes.new('radius','FLOAT','POINT');at.data.foreach_set('value',(W/2).ravel())
    o=bpy.data.objects.new('hair',cu);S.collection.objects.link(o)
    m=bpy.data.materials.new('hair');m.use_nodes=True;nt=m.node_tree;nt.nodes.clear()
    b=nt.nodes.new('ShaderNodeBsdfHairPrincipled');out=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(b.outputs[0],out.inputs[0])
    b.parametrization='MELANIN'
    mel,red,tint={'brown':(.56,.3,None),'dark':(.85,.35,None),'blonde':(.22,.45,None),'auburn':(.5,.9,None),'midnight':(.8,.3,None)}[a.color]
    b.inputs['Melanin'].default_value=mel;b.inputs['Melanin Redness'].default_value=red
    b.inputs['Roughness'].default_value=.28;b.inputs['Radial Roughness'].default_value=.38;b.inputs['Coat'].default_value=.05
    b.inputs['Random Color'].default_value=.35;b.inputs['Random Roughness'].default_value=.2
    if a.color=='midnight':b.parametrization='COLOR';b.inputs['Color'].default_value=(.018,.034,.068,1)
    cu.materials.append(m)
if a.jewels:
    j=np.load(a.jewels);g=mat('gold',(.80,.50,.17),.27);nt=g.node_tree;b=nt.nodes['Principled BSDF'];b.inputs['Metallic'].default_value=1
    ao=nt.nodes.new('ShaderNodeAmbientOcclusion');ao.inputs['Distance'].default_value=.25;mx=nt.nodes.new('ShaderNodeMix');mx.data_type='RGBA'
    mx.inputs[6].default_value=(.10,.05,.02,1);mx.inputs[7].default_value=(.80,.50,.17,1);nt.links.new(ao.outputs['AO'],mx.inputs[0]);nt.links.new(mx.outputs[2],b.inputs['Base Color'])   # antique: dark in the crevices
    mesh('jewels',j['v'],j['f'],g,0)
def light(loc,size,e,col=(1,1,1),to=(0,-3,-14)):
    l=bpy.data.lights.new('l','AREA');l.size=size;l.energy=e;l.color=col;o=bpy.data.objects.new('l',l);S.collection.objects.link(o)
    o.location=loc;o.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler();return o
w=bpy.data.worlds.new('w');S.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.20,.21,.23,1);w.node_tree.nodes['Background'].inputs[1].default_value=.8
cam=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',cam);S.collection.objects.link(co);S.camera=co;cam.lens=85;cam.clip_end=5000
L=None
views={'front':(0,-5,-21,.86),'q':(38,-5,-21,.86),'side':(90,-3,-21,.86),'back':(180,-3,-24,.98),'bq':(145,-3,-24,1.1),'top':(0,0,0,.6),'three':(125,0,-20,.86),'crown':(118,2,-6,.42),'bun':(150,2,-8,.36),'drape':(38,-6,-26,.62),'cuffs':(28,-10,-33,.34),'join':(172,2,-15,.3),'brow':(0,-5,-7,.36),'bhead':(152,-2,-11,.5),'braid':(28,-6,-22,.8),'face':(25,-7,-12,.55),'ends':(165,0,-42,.5)}
for v in a.views.split(','):
    az,ey,ez,z=views[v];t=math.radians(az);D=190*z*a.zoom*1.0
    tgt=Vector((0,ey+1 if v!='front' else -3,ez));el=60 if v=='top' else 4
    dr=Vector((math.sin(t)*math.cos(math.radians(el)),-math.cos(t)*math.cos(math.radians(el)),math.sin(math.radians(el))))
    if v=='top':tgt=Vector((0,-4,-6))
    co.location=tgt+dr*D;co.rotation_euler=(-dr).to_track_quat('-Z','Y').to_euler()
    for l in [o for o in S.objects if o.type=='LIGHT']:bpy.data.objects.remove(l)
    def rot(x,y,zz):return (x*math.cos(t)-y*math.sin(t),x*math.sin(t)+y*math.cos(t),zz)
    light(rot(-110,-150,80),70,420000,(1,.95,.88));light(rot(150,-90,20),120,90000,(.85,.92,1));light(rot(70,150,90),60,380000,(1,.97,.92))
    S.render.resolution_x=int(a.res*.8);S.render.resolution_y=a.res;S.render.filepath=a.out+v+'.png'
    bpy.ops.render.render(write_still=True)
