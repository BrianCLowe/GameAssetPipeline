"""Step 7. Fair nose and tail: the painted skin of Tripo's ends measured from a vertical axis inside the car, lamps, grille and gold left out, joined to the fair body."""
import bpy,numpy as np,time,sys
from mathutils.bvhtree import BVHTree
from mathutils import Vector
from scipy.sparse import diags,identity,kron,vstack,coo_matrix
from scipy.sparse.linalg import splu
from scipy.ndimage import binary_dilation
from scipy.interpolate import RectBivariateSpline
from PIL import Image
S=np.load('smooth.npz');d=np.load('mesh.npz');T=d['T'];uv=d['uv'].reshape(-1,3,2);V=S['V']*[-1,-1,1]+[2.4,.0098,0];body=~S['wheel']&~S['cut'];gold=np.load('goldmask.npy')
emi=binary_dilation(np.asarray(Image.open('emit.png').convert('L'))[::-1]>25,iterations=4);F=T[body];U=uv[body];bv=BVHTree.FromPolygons(V.tolist(),F.tolist())
fd=np.load('fair.npz');sp=RectBivariateSpline(fd['xs'],fd['th'],fd['r']);bx=np.arange(.10,4.72,.01);bt=np.linspace(-.5,np.pi+.5,500);br=sp(bx,bt);BG=np.stack([np.broadcast_to(bx[:,None],br.shape),-np.cos(bt)*br,.55+np.sin(bt)*br],-1)
I0,J0=np.meshgrid(np.arange(len(bx)-1),np.arange(499),indexing='ij');a=(I0*500+J0).ravel();bb=BVHTree.FromPolygons(BG.reshape(-1,3).tolist(),np.stack([a,a+500,a+501,a+1],1).tolist())
def ray(b,o,dr,L):
    p,n,k,t=b.ray_cast(o,dr);return (None,)*3 if p is None or t>L else (p,n,k)
for nm,cx,sg in(('nose',1.0,-1),('tail',3.7,1)):
    ph=np.arange(0,1.2501,.006);zs=np.arange(.20,1.0001,.006);np_,nz=len(ph),len(zs);R=np.zeros((np_,nz));W=R.copy()
    for s in(1,-1):
        for i,a in enumerate(ph):
            dr=np.array([sg*np.cos(a),s*np.sin(a),0])
            for j,z in enumerate(zs):
                o=Vector(np.array([cx,0,z])+dr*2.);D=Vector(-dr);p,n,k=ray(bv,o,D,1.9);q,m,_=ray(bb,o,D,1.9);w=0
                if p is not None:
                    Q=V[F[k]];e1,e2,e=Q[1]-Q[0],Q[2]-Q[0],np.array(p)-Q[0];A=np.array([[e1@e1,e1@e2],[e1@e2,e2@e2]]);l=np.linalg.lstsq(A,[e1@e,e2@e],rcond=None)[0];t=U[k][0]*(1-l.sum())+U[k][1]*l[0]+U[k][2]*l[1];tx=(t*4096).astype(int).clip(0,4095);r=(np.array(p)-[cx,0,z])@dr;y=abs(p[1]);x=p[0]
                    w=0 if gold[tx[1],tx[0]] or emi[tx[1],tx[0]] else 1
                    if nm=='nose':
                        if (.43<y<.905)&(.475<z<.735)or(y<.47)&(.30<z<.725)or z<.285 or np.hypot(y-.655,z-.33)<.062 or abs(n[2])>.93 or x>.34:w=0
                    else:
                        if (y<.895)&(.630<z<.842)or(y<.235)&(z<.575)or(y<.72)&(z<.475)or (y>.70)&(z<.475-(y-.70)*1.45) or (z>.866)&(y<.84) or abs(n[2])>.93 or x<4.50 or (.84<y<.9)&(.66<z<.74):w=0
                        
                    if nm=='nose' and w==0 and y<.46 and .30<z<.725 and x<.16:w=.03
                    yy=np.tan(a)*(4.712-cx) if nm=='tail' else 9
                    if nm=='tail' and yy<.80 and .842<z<.90:r=(4.712-cx)/np.cos(a);w=1.
                    if q is not None:
                        x2=q[0];ok=(x2>.22)|(x2>.13)&(z>.83) if nm=='nose' else (x2<4.55)|(z>.88)&(x2<4.66)
                        if ok:r=(np.array(q)-[cx,0,z])@dr;w=3
                    if w:R[i,j]+=r*w;W[i,j]+=w
    R=R/np.maximum(W,1e-9);W=np.minimum(W/2,2);g=lambda n:diags([-1,1],[0,1],shape=(n-1,n));d2=lambda n:diags([1,-2,1],[0,1,2],shape=(n-2,n)).tocsr()
    dp,dz=.006*.95,.006;sym=vstack([d2(np_),coo_matrix(([-2,2],([0,0],[0,1])),shape=(1,np_))]).tocsr();Ds=[kron(sym,identity(nz))/dp**2,kron(identity(np_),d2(nz))/dz**2,kron(g(np_),g(nz))/dp/dz];Ds=[x.tocsr() for x in Ds];cf=[1,1,2];ell=.022;N=np_*nz;w0=W.ravel();b=R.ravel();w=w0.copy();bw=[np.ones(D.shape[0]) for D in Ds]
    for it in range(5):
        K=sum(c*(D.T@diags(q)@D) for c,D,q in zip(cf,Ds,bw))*ell**4;x=splu((diags(w)+K+1e-9*identity(N)).tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True)).solve(w*b);e=b-x;s=.0018;w=w0*np.where((w0>=1.5)|(w0<.1),1,1/(1+(e/s)**2));bw=[np.maximum(1/np.sqrt(1+((D@x)/4.)**2),.04) for D in Ds]
    e=abs(e)*1000;print(nm,'mm off paint',np.percentile(e[(w0>0)&(w0<1.5)],[50,90]).round(2),'off body',np.percentile(e[w0>=1.5],[50,90,99]).round(2),flush=True);np.savez(f'endfair_{nm}.npz',ph=ph,zs=zs,r=x.reshape(np_,nz),W=W,cx=cx,sg=sg)
