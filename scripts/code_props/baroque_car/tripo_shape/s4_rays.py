"""Step 4. Rays from outside on every cross-section: distance to the car, and whether the ray met paint or gold."""
import bpy,numpy as np,time
from mathutils.bvhtree import BVHTree
from mathutils import Vector
from scipy.ndimage import binary_dilation
YO=.0098      # this Tripo car sat 10 mm off centre
t0=time.time();log=lambda *a:print('FIT',round(time.time()-t0,1),*a,flush=True)
S=np.load('smooth.npz');d=np.load('mesh.npz');T=d['T'];uv=d['uv'].reshape(-1,3,2);V=S['V']*[-1,-1,1]+[2.4,YO,0];body=~S['wheel']&~S['cut'];gold=np.load('goldmask.npy')
from PIL import Image
emi=binary_dilation(np.asarray(Image.open('emit.png').convert('L'))[::-1]>25,iterations=4)
F=T[body];U=uv[body];bv=BVHTree.FromPolygons(V.tolist(),F.tolist())
xs=np.arange(.02,4.79,.008);th=np.linspace(-.52,np.pi+.52,561);c0=np.array([0,.55]);nx,nt=len(xs),len(th)
r=np.full((nx,nt),np.nan);w=np.zeros((nx,nt));nr=np.zeros((nx,nt))
for i,x in enumerate(xs):
    for j,a in enumerate(th):
        dy,dz=-np.cos(a),np.sin(a);o=Vector((x,dy*2.5,c0[1]+dz*2.5));p,n,k,dist=bv.ray_cast(o,Vector((0,-dy,-dz)))
        if p is None or dist>2.45:continue
        q=V[F[k]];e1,e2,e=q[1]-q[0],q[2]-q[0],np.array(p)-q[0];M=np.array([[e1@e1,e1@e2],[e1@e2,e2@e2]]);s=np.linalg.lstsq(M,[e1@e,e2@e],rcond=None)[0];t=U[k][0]*(1-s.sum())+U[k][1]*s[0]+U[k][2]*s[1];tx=(t*4096).astype(int).clip(0,4095)
        r[i,j]=2.5-dist;w[i,j]=0 if gold[tx[1],tx[0]] or emi[tx[1],tx[0]] else 1;nr[i,j]=abs(n[0])
log('rays',np.isfinite(r).mean().round(3),'paint',w.mean().round(3));np.savez('rays.npz',r=r,w=w,nr=nr,xs=xs,th=th)
