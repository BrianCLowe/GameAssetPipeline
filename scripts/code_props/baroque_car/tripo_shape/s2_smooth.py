"""Step 2. Takes ripples out of the painted panels: crease-keeping smoothing of the surface, calmer normal map, sensible gloss."""
import numpy as np,time
from PIL import Image,ImageDraw
from scipy.sparse import coo_matrix,diags
from scipy.ndimage import gaussian_filter,binary_dilation
t0=time.time();log=lambda *a:print('SM',round(time.time()-t0,1),*a)
d=np.load('mesh.npz');V,T=d['V'].astype(float),d['T'];uv=d['uv'].reshape(-1,3,2)
b=np.asarray(Image.open('base.png').convert('RGB'))[::-1].astype(np.float32);nm=np.load('normal.npy').astype(np.float32);orm=np.load('orm.npy').astype(np.float32)
R,G,B=b[...,0],b[...,1],b[...,2];L=b.max(-1)
gold=((R>100)&(G>R*.45)&(R>B*1.3));dk=(R>48)&(G>R*.50)&(R>B*1.25);gold|=dk&(gaussian_filter(dk.astype(np.float32),5)>.42);emi=np.asarray(Image.open('emit.png').convert('L'))[::-1]>25
glass=(B>R*1.08)&(L>42)&~emi
soft=lambda m,s:gaussian_filter(m.astype(np.float32),s)
gs=np.clip(soft(binary_dilation(gold,iterations=2),2)*1.3,0,1);gl=np.clip(soft(glass,5)*1.5-.25,0,1)*(1-gs)
# welded mesh
_,f,w=np.unique(V.round(5),axis=0,return_index=True,return_inverse=True);w=w.ravel();P=V[f].copy();t=w[T];ok=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2]);n=len(P)
def raster(m):
    im=Image.new('L',(4096,4096));dr=ImageDraw.Draw(im)
    for q in uv[m]*4096:dr.polygon([tuple(p) for p in q],fill=255,outline=255)
    return np.asarray(im)>0
C=V[T].mean(1);AX=((1.4315,.3697,.367),(-1.308,.3733,.3757))      # axle x, axle z, tyre radius, fitted to the tread
rr=np.array([np.hypot(C[:,0]-x,C[:,2]-z)/r for x,z,r in AX]).min(0);rad=rr*.367;q=(uv.mean(1)*4096).astype(int).clip(0,4095);col=b[q[:,1],q[:,0]];body=(rr>.80)&((col[:,0]>col[:,1]*1.45)&(col[:,0]>34))
ay=np.abs(C[:,1]);wheel=(rr<.768)&(ay>.655);cut=(rr>=.768)&(rr<1.022)&(ay>.60)&~body      # Tripo's tyres are fused to the arches: cut them out, clean ones go on
from scipy.sparse.csgraph import connected_components
rest=np.flatnonzero(~wheel&~cut);e=np.vstack([t[rest][:,[0,1]],t[rest][:,[1,2]]]);cc,lb=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)),False);sz=np.bincount(lb[t[rest][:,0]],minlength=cc);bad=(sz[lb[t[rest][:,0]]]<600)&(rr[rest]<1.35)&(ay[rest]>.5);cut[rest[bad]]=True;log('scraps removed',bad.sum())
tyre=cut;log('wheel faces',wheel.sum(),tyre.sum())
keep=np.clip(soft(binary_dilation(emi,iterations=14),4),0,1)      # lamps and the lit emblem stay as Tripo made them
# how golden each triangle is: average over sample points
g=0
for k in((.33,.33,.34),(.7,.15,.15),(.15,.7,.15),(.15,.15,.7)):q=(np.einsum('k,fki->fi',k,uv)*4096).astype(int).clip(0,4095);g=g+np.maximum(gs,keep)[q[:,1],q[:,0]]/4
vg=np.zeros(n);np.maximum.at(vg,t.ravel(),np.repeat(np.maximum(g,wheel|cut|(C[:,2]<.12)),3))
E=np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]);A=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(n,n)).tocsr();A=((A+A.T)>0).astype(float);deg=np.asarray(A.sum(1)).ravel();D=diags(1/np.maximum(deg,1))
vg=np.maximum(vg,(D@A)@vg);mv=np.clip(1-vg*1.4,0,1);log('movable',(mv>.5).mean().round(3))
# triangles sharing a corner
Inc=coo_matrix((np.ones(3*len(t)),(np.repeat(np.arange(len(t)),3),t.ravel())),shape=(len(t),n)).tocsr();FF=(Inc@Inc.T).tocoo();i,j=FF.row,FF.col;log('pairs',len(i))
def fn(P):x=np.cross(P[t[:,1]]-P[t[:,0]],P[t[:,2]]-P[t[:,0]]);a=np.linalg.norm(x,axis=1);return x/np.maximum(a,1e-12)[:,None],a
P0=P.copy();fc=np.bincount(t.ravel(),minlength=n)
for it in range(6):
    N,a=fn(P);M=N.copy()
    for _ in range(6):
        ww=a[j]*np.exp(-np.maximum(0,1-np.einsum('ij,ij->i',M[i],M[j]))/(.030 if it<3 else .10));M=np.stack([np.bincount(i,ww*M[j,k],len(t)) for k in range(3)],1);M/=np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
    for _ in range(8):
        c=P[t].mean(1);dl=np.zeros((n,3))
        for k in range(3):s=np.einsum('ij,ij->i',M,c-P[t[:,k]])[:,None]*M;dl+=np.stack([np.bincount(t[:,k],s[:,q],n) for q in range(3)],1)
        P+=dl/np.maximum(fc,1)[:,None]*mv[:,None]
    off=P-P0;l=np.linalg.norm(off,axis=1);P=P0+off*np.minimum(1,.006/np.maximum(l,1e-9))[:,None]
log('moved mm',(np.percentile(np.linalg.norm(P-P0,axis=1)*1000,[50,90,99])).round(2))
ny=np.median
# maps
ty=np.clip(soft(raster(tyre),2),0,1)*(1-gs)
calm=(1-gs)*(1-ty)*(1-keep);k=(1-.80*calm)[...,None];nm=(nm-[127.5,127.5,255])*k+[127.5,127.5,255]
pr,pm=.27,.35
rough=pr*(1-gs)+gs*(.30+.15*np.clip(1-L/190,0,1));metal=pm*(1-gs)+gs
rough=rough*(1-gl)+.05*gl;metal=metal*(1-gl);rough=rough*(1-ty)+.72*ty;metal=metal*(1-ty)
em=soft(emi,2);rough=rough*(1-em)+.15*em;metal*=1-em
Image.fromarray(np.stack([np.full_like(rough,255),rough*255,metal*255],-1).clip(0,255).astype('uint8')[::-1]).save('orm.png');Image.fromarray(nm.clip(0,255).astype('uint8')[::-1]).save('normal.png')
N,a=fn(P);LV=t.ravel();LF=np.repeat(np.arange(len(t)),3);S=coo_matrix((np.ones(len(LV)),(np.arange(len(LV)),LV)),shape=(len(LV),n)).tocsr();Q=(S@Inc.T).tocoo();same=np.einsum('ij,ij->i',N[LF[Q.row]],N[Q.col])
def corner(c):ww=a[Q.col]*(same>c);x=np.stack([np.bincount(Q.row,ww*N[Q.col,k],len(LV)) for k in range(3)],1);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
m=np.clip(mv[LV]*1.5,0,1)[:,None];CN=corner(-2)*(1-m)+corner(np.cos(np.radians(32)))*m;CN/=np.maximum(np.linalg.norm(CN,axis=1,keepdims=True),1e-12)
np.savez('smooth.npz',V=P[w],wheel=wheel,cut=cut,CN=CN);log('done')
