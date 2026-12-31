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
# with one-sided materials, nothing seen from outside may show its back
from mathutils import Vector
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); sc = bpy.context.scene
for name, s, tilt in (('front', -1, 0), ('back', 1, 0), ('front from left', -1, .6), ('front from right', -1, -.6), ('back from left', 1, .6), ('back from right', 1, -.6)):
    bad = hit = 0; d = Vector((tilt, -s, -.15)).normalized()
    for x in np.arange(-.02, v[:, 0].max(), .004):
        for z in np.arange(.02, v[:, 2].max(), .006):
            ok, loc, nrm, *_ = sc.ray_cast(dg, Vector((x, 0, z))-d*2, d)
            if ok: hit += 1; bad += nrm.dot(d) > 1e-3
    print('facing check', name, 'back faces', bad, 'of', hit)
g = [o for o in bpy.data.objects if o.type == 'MESH'][0].data
c = v[(v[:, 0] < -.0174)]; print('hinge knuckle: leftmost point at y', c[:, 1].mean().round(4), '(0 means the pin is on the pivot)')
# from behind, the strip between the door edge and each hinge barrel must be closed by something facing the viewer
for z in (.36, 1.66):
    n = 0
    for x in np.arange(-.012, .03, .0005):
        for h in np.linspace(-.0395, .0395, 80):
            ok, _, nrm, *_ = sc.ray_cast(dg, Vector((x, 1, z+h)), Vector((0, -1, 0))); n += ok and nrm.y < -.2      # open air above and below the strap is fine; an inside face is not
    print('hinge gap at', z, 'm: open rays', n, 'of 6720')
