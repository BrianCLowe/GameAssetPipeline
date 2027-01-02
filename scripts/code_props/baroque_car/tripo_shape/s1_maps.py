"""Step 1. The Tripo model at real length (4.80 m), its mesh and its texture sheets as plain files. Dark paint is lifted, lamps get a glow map."""
import bpy,numpy as np,os,json
from mathutils import Vector
from PIL import Image
from scipy.ndimage import gaussian_filter
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath='tripo.glb')
o=[o for o in bpy.data.objects if o.type=='MESH'][0];bpy.context.view_layer.objects.active=o;o.select_set(True);bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
n=len(o.data.vertices);V=np.zeros(n*3,np.float32);o.data.vertices.foreach_get('co',V);V=V.reshape(-1,3);k=4.80/np.ptp(V[:,0]);V*=k;V-=[(V[:,0].max()+V[:,0].min())/2,(V[:,1].max()+V[:,1].min())/2,V[:,2].min()];o.data.vertices.foreach_set('co',V.ravel());o.data.update();print('FIX size',np.ptp(V,0).round(3))
m=o.data.materials[0];nt=m.node_tree;p=[x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'][0]
im=p.inputs['Base Color'].links[0].from_node.image;W,H=im.size;a=np.zeros(W*H*4,np.float32);im.pixels.foreach_get(a);a=a.reshape(H,W,4)[...,:3];print('FIX base',W,H,'median',np.median(a.reshape(-1,3),0).round(3),'mean',a.reshape(-1,3).mean(0).round(3))
L=a.max(-1);blue=np.clip((a[...,2]-a[...,0]-.10)/.18,0,1)*np.clip((L-.22)/.25,0,1)
blue=np.maximum(blue,np.clip((L-.70)/.1,0,1)*np.clip((gaussian_filter(blue,14)-.22)/.15,0,1))      # the white hearts of the lamps
me0=o.data;nl=len(me0.loops);uv=np.zeros(nl*2,np.float32);me0.uv_layers[0].data.foreach_get('uv',uv);uv=uv.reshape(-1,2);lv=np.zeros(nl,np.int32);me0.loops.foreach_get('vertex_index',lv);T=lv.reshape(-1,3);C=V[T].mean(1);mir=(np.abs(C[:,1])>.72)&(C[:,2]>.83)&(C[:,2]<1.05)&(np.abs(C[:,0]-.45)<.45);print('FIX mirror faces',mir.sum())
from PIL import ImageDraw
mk=Image.new('L',(W,H));dd=ImageDraw.Draw(mk)
for q in uv.reshape(-1,3,2)[mir]:dd.polygon([(u*W,v*H) for u,v in q],fill=255,outline=255)
blue*=1-np.asarray(mk)/255.
amb=np.clip((a[...,0]-a[...,2]-.45)/.2,0,1)*np.clip((L-.62)/.15,0,1)*np.clip((.52-a[...,1]/np.maximum(a[...,0],.01))/.1,0,1)
print('FIX blue share',(blue>.5).mean().round(4),'amber',(amb>.5).mean().round(4))
s=lambda x:np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055);l=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
g=l(a);Y=g.max(-1,keepdims=True);red=np.clip((g[...,:1]-g[...,2:])/np.maximum(Y,1e-4),0,1)
dark=np.exp(-Y/.10)                                          # only the dark paint is lifted, not gold or lamps
out=g*(1+1.9*dark)+dark*np.array([.021,.0030,.0036])*np.clip(red*2.5,0,1)
def save(x,f):Image.fromarray((np.clip(x,0,1)[::-1]*255+.5).astype('uint8')).save(f)
save(s(np.clip(out,0,1)),'base.png');e=g*blue[...,None]*1.0+g*amb[...,None]*.5;save(s(np.clip(e,0,1)),'emit.png')

def sheet(x):      # the picture behind a shader input, as bytes, bottom row first
    while x.type!='TEX_IMAGE':x=next(i.links[0].from_node for i in x.inputs if i.links)
    i=x.image;a=np.zeros(i.size[0]*i.size[1]*4,np.float32);i.pixels.foreach_get(a);return (a.reshape(i.size[1],i.size[0],4)[...,:3]*255+.5).astype('uint8')
np.save('normal.npy',sheet(p.inputs['Normal'].links[0].from_node));np.save('orm.npy',sheet(p.inputs['Roughness'].links[0].from_node))
np.savez('mesh.npz',V=V,T=T,uv=uv)
