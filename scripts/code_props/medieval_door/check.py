"""Reads the exported GLB back and reports size, triangles, UV overlap and texture density."""
import bpy, numpy as np, os, sys
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=os.path.join(os.path.abspath(sys.argv[1]), 'SM_MedievalDoor.glb'))
for o in bpy.data.objects:
    if o.type!='MESH': continue
    m=o.data; m.calc_loop_triangles(); n=len(m.loop_triangles)
    v=np.empty(len(m.vertices)*3); m.vertices.foreach_get('co',v); v=v.reshape(-1,3)
    uv=np.empty(len(m.loops)*2); m.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2)
    tl=np.empty(n*3,int); m.loop_triangles.foreach_get('loops',tl); tv=np.empty(n*3,int); m.loop_triangles.foreach_get('vertices',tv)
    q=uv[tl.reshape(-1,3)]; p=v[tv.reshape(-1,3)]
    u=q[:,1]-q[:,0]; w=q[:,2]-q[:,0]; a2=.5*abs(u[:,0]*w[:,1]-u[:,1]*w[:,0]); a3=.5*np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    # overlap: count texel centres covered by more than one triangle
    from PIL import Image, ImageDraw
    R=2048; c=np.zeros((R,R),np.uint8)
    for t in q*R:
        lo=np.floor(t.min(0)).astype(int); hi=np.ceil(t.max(0)).astype(int); X,Y=np.meshgrid(np.arange(lo[0],hi[0])+.5,np.arange(lo[1],hi[1])+.5)
        e=[(t[(i+1)%3,0]-t[i,0])*(Y-t[i,1])-(t[(i+1)%3,1]-t[i,1])*(X-t[i,0]) for i in range(3)]
        k=np.logical_and.reduce([x>1e-6 for x in e])|np.logical_and.reduce([x<-1e-6 for x in e]); c[lo[1]:hi[1],lo[0]:hi[0]]+=k.astype(np.uint8)
    print(o.name,'tris',n,'verts',len(v),'size',np.ptp(v,0).round(3),'min',v.min(0).round(3),'uv',uv.min().round(4),uv.max().round(4),'mats',len(m.materials),'overlap texels',(c>1).sum(),'of',(c>0).sum())
    d=np.sqrt(a2/a3.clip(1e-12))*4096/1000; print('texel density px/mm p1,p50,p99',np.percentile(d[a3>1e-9],[1,50,99]).round(2))
