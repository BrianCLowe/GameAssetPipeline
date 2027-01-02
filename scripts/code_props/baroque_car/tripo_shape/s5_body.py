"""Step 5. A fair surface through the painted panels: bending energy against the rays, gold and add-on parts left out, creases kept, left and right averaged."""
import numpy as np,time
from scipy.sparse import coo_matrix,diags,identity,kron,vstack
from scipy.sparse.linalg import splu
from scipy.ndimage import binary_dilation,gaussian_filter,gaussian_filter1d
t0=time.time();log=lambda *a:print('FAIR',round(time.time()-t0,1),*a,flush=True)
d=np.load('rays.npz');r,w,nr,xs,th=d['r'],d['w'].copy(),d['nr'],d['xs'],d['th'];nx,nt=r.shape;h=nt//2
X,A=np.meshgrid(xs,th,indexing='ij');Y=-np.cos(A)*np.nan_to_num(r);Z=.55+np.sin(A)*np.nan_to_num(r);ay=abs(Y)
w=(~binary_dilation(w==0,iterations=2)).astype(float)
ok=np.isfinite(r);w[~ok]=0
def off(m):w[m]=0
off((X>.60)&(X<1.47)&(ay<.40)&(Z>.9))                 # scoop
off((X>1.93)&(X<2.20)&(ay>.72)&(Z>.90))               # mirrors
off((X>2.66)&(X<2.88)&(ay>.8)&(Z>.80)&(Z<.90))        # handles
off((X>1.40)&(X<1.72)&(ay<.75)&(Z>.93)&(Z<1.05))      # cowl and wipers
off((X>4.565)&(Z>.80)&(ay<.79));off(X>4.70);off((X>4.40)&(ay<.21)&(Z>.9));off(nr>.80)                    # spoiler, faces looking fore and aft
for cx,cz,R in((.9685,.3697,.367),(3.708,.3733,.3757)):off(np.hypot(X-cx,Z-cz)<R*1.13)
off(Z<.20);off(X<.10)
step=abs(np.nan_to_num(r)-np.nan_to_num(np.roll(r,1,1)))>.02;off(binary_dilation(step,iterations=2))
# both sides of the car are one measurement
R0=np.nan_to_num(r);ws=w+w[:,::-1];rs=(w*R0+w[:,::-1]*R0[:,::-1])/np.maximum(ws,1e-9);log('left-right difference mm',np.percentile(abs(R0-R0[:,::-1])[(w>0)&(w[:,::-1]>0)]*1000,[50,90,99]).round(1))
rs,ws=rs[:,:h+1],ws[:,:h+1]/2;m=h+1;N=nx*m;dx=xs[1]-xs[0];dt=(th[1]-th[0])*.88
def d2(n,mir=False):
    D=diags([1,-2,1],[0,1,2],shape=(n-2,n)).tolil()
    if mir:D=vstack([D,coo_matrix(([-2,2],([0,0],[n-1,n-2])),shape=(1,n))]).tocsr()
    return D.tocsr()
I=identity
Dxx=kron(d2(nx),I(m))/dx**2;Dtt=kron(I(nx),d2(m,True))/dt**2;g=lambda n:diags([-1,1],[0,1],shape=(n-1,n));Dxt=kron(g(nx),g(m))/(dx*dt)
Ds=[Dxx.tocsr(),Dtt.tocsr(),Dxt.tocsr()];cf=[1,1,2]
W=ws.ravel().copy();b=rs.ravel();bw=[np.ones(D.shape[0]) for D in Ds];ell=.020
for it in range(4):
    K=sum(c*(D.T@diags(q)@D) for c,D,q in zip(cf,Ds,bw))*ell**4
    M=(diags(W)+K+1e-9*I(N)).tocsc();x=splu(M,permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True)).solve(W*b)
    res=b-x;s=.0016;W=ws.ravel()*np.where(res>0,1/(1+(res/s)**2),1/(1+(res/(2*s))**2))      # things standing proud of the surface count least
    k0=3.;bw=[np.maximum(1/np.sqrt(1+((D@x)/k0)**2),.02) for D in Ds];log(it,'residual mm',np.percentile(abs(res[ws.ravel()>0])*1000,[50,90]).round(2))
r1=x.reshape(nx,m);r2=np.concatenate([r1,r1[:,-2::-1]],1);np.savez('fair.npz',r=r2,xs=xs,th=th)
