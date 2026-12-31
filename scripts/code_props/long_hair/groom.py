"""Grow long, loose, wavy hair on a head. Usage: groom.py bust=out/bust.npz out=out/hair.npz [N=80000 seed=3 wave=1.15 ...]

Units cm, Z up, face looks along -Y, origin at crown height. About 20 seconds on 4 cores.
1. Roots are scattered inside a hairline. 2. Guide hairs grow from the scalp, away from the parting, fall, slide over the
body and tunic, and make room for each other. 3. Every strand follows its nearest guides, then gathers into fine
clumps and larger locks, gets waves, stray hairs and a haircut."""
import sys,time
import igl,numba as nb,numpy as np
from scipy.spatial import cKDTree
A=dict(bust='out/bust.npz',N=80000,NG=2600,seed=3,wave=1.15,period=11.5,locks=230,fine=3600,out='out/hair.npz',pts=60,pack=26.,mix=.9)
for x in sys.argv[1:]:
    k,v=x.split('=');A[k]=type(A[k])(v)
R=np.random.default_rng(A['seed']);T0=time.time()
def log(*a):print(f'{time.time()-T0:5.1f}s',*a,flush=True)
d=np.load(A['bust'])
# ---------- signed distance to head, body and tunic
H=.45;lo=np.array([-25,-25,-64.]);dim=np.array([112,92,156])
g=np.stack(np.meshgrid(*[lo[i]+H*np.arange(dim[i]) for i in range(3)],indexing='ij'),-1).reshape(-1,3)
S=igl.signed_distance(g,d['bv'].astype('f8'),d['bf'].astype('i8'),sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
C=igl.signed_distance(g,d['cv'].astype('f8'),d['cf'].astype('i8'),sign_type=igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]-.18
SDF=np.minimum(S,C).reshape(dim)
log('sdf')
@nb.njit(cache=True,fastmath=True)
def sd(S,x,y,z):
    u=(x-lo_[0])/H_;v=(y-lo_[1])/H_;w=(z-lo_[2])/H_
    u=min(max(u,0.),S.shape[0]-1.001);v=min(max(v,0.),S.shape[1]-1.001);w=min(max(w,0.),S.shape[2]-1.001)
    i=int(u);j=int(v);k=int(w);u-=i;v-=j;w-=k
    a=(S[i,j,k]*(1-w)+S[i,j,k+1]*w)*(1-v)+(S[i,j+1,k]*(1-w)+S[i,j+1,k+1]*w)*v
    b=(S[i+1,j,k]*(1-w)+S[i+1,j,k+1]*w)*(1-v)+(S[i+1,j+1,k]*(1-w)+S[i+1,j+1,k+1]*w)*v
    return a*(1-u)+b*u
lo_=(float(lo[0]),float(lo[1]),float(lo[2]));H_=H
@nb.njit(cache=True,fastmath=True)
def grad(S,x,y,z):
    e=.4;a=sd(S,x+e,y,z)-sd(S,x-e,y,z);b=sd(S,x,y+e,z)-sd(S,x,y-e,z);c=sd(S,x,y,z+e)-sd(S,x,y,z-e)
    q=1/(np.sqrt(a*a+b*b+c*c)+1e-9);return a*q,b*q,c*q
# ---------- roots
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def hairline(p):
    """height of the hairline at this azimuth (0 = front, 180 = back)"""
    az=np.degrees(np.arctan2(np.abs(p[:,0]),-(p[:,1]+4.5)))
    w=.35*np.sin(p[:,0]*2.1)+.2*np.sin(p[:,0]*5.3+1)
    return np.interp(az,[0,12,28,40,52,62,70,80,92,104,116,130,150,180],[-3.4,-3.3,-3.3,-4.1,-5.6,-7.2,-9.6,-10.6,-8.0,-8.2,-12.5,-15.6,-17.3,-17.6])+w*(az<75)
PART=lambda y:1.5+.12*np.sin(y*2.3)+.10*np.sin(y*5.1+.7)       # x of the parting, slightly off centre
def scalp(n,seed):
    r=np.random.default_rng(seed);v,f=d['bv'],d['bf'];c=v[f].mean(1);f=f[(c[:,2]>-19)&(c[:,1]>-15)]
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]];ar=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    i=r.choice(len(f),n*6,p=ar/ar.sum());u=np.sqrt(r.random((n*6,1)));w=r.random((n*6,1))
    p=a[i]*(1-u)+b[i]*u*(1-w)+c[i]*u*w
    m=p[:,2]-hairline(p)
    ear=(np.abs(p[:,0])>6.9)&(p[:,1]>-6.2)&(p[:,1]<-.6)&(p[:,2]<-8)&(p[:,2]>-15)
    keep=(m>0)&~ear&(r.random(len(p))<.25+.75*ss(0,1.0,m))
    return p[keep][:n],m[keep][:n]
def relax(p,n):                                           # even spacing: farthest-ish sampling
    r=np.random.default_rng(1);idx=[0];D=np.full(len(p),1e9)
    for _ in range(n-1):
        D=np.minimum(D,((p-p[idx[-1]])**2).sum(1));idx.append(int(D.argmax()))
    return np.array(idx)
cand,_=scalp(16000,11);G0=cand[relax(cand,A['NG'])];NG=len(G0)
side=np.where(G0[:,0]>PART(G0[:,1]),1.,-1.)
SK=lambda y:20*(1-ss(-1.5,.5,y))                          # the two sides only stay apart along the parting
rank=np.clip((G0[:,2]+17)/16,0,1)*(1-.45*ss(-6,-11,G0[:,1]))
# ---------- guide drape
SEG=1.2;NP=66
@nb.njit(cache=True,fastmath=True)
def flow(x,y,z,sg,nx,ny,nz,fr):
    f=min(max((-y-3.)/9.,0.),1.);w=min(max((abs(x)-3.5)/3.5,0.),1.);b=min(max((y+1)/4.,0.),1.)
    lat=sg*(1-b)+b*min(max((x-1.2)/4.,-1.),1.);b=min(max((y-.5)/3.5,0.),1.);dx=lat*(1.-w)*(1-.45*b)+.05*lat;cr=min(max((y+7.)/3.5,0.),1.)*min(max((3.-y)/2.,0.),1.);dy=((.75*f+.12)*(1-.45*w)+1.1*cr*(1-w))*fr;dz=-.45-.75*w-.5*b
    q=dx*nx+dy*ny+dz*nz;dx-=q*nx;dy-=q*ny;dz-=q*nz;q=1/(np.sqrt(dx*dx+dy*dy+dz*dz)+1e-9)
    return dx*q,dy*q,dz*q
@nb.njit(cache=True,fastmath=True)
def splat(P,D):
    D[:]=0
    for g in range(P.shape[0]):
        for i in range(2,P.shape[1]):
            a=P[g,i,0]+30;b=P[g,i,1]+30;c=P[g,i,2]+78
            ia=int(a);ib=int(b);ic=int(c)
            if ia<1 or ib<1 or ic<1 or ia>D.shape[0]-3 or ib>D.shape[1]-3 or ic>D.shape[2]-3: continue
            a-=ia;b-=ib;c-=ic
            for o in range(8):
                D[ia+(o&1),ib+((o>>1)&1),ic+(o>>2)]+=(a if o&1 else 1-a)*(b if o&2 else 1-b)*(c if o&4 else 1-c)
@nb.njit(parallel=True,cache=True,fastmath=True)
def grow(P,Q,S,D,side,rank,fr,fwd,rest,push):
    """grow every guide from its root: it keeps its heading, follows the comb on the head, then falls, slides over
    whatever it meets, and is pushed out of places that already hold too much hair"""
    for g in nb.prange(P.shape[0]):
        x,y,z=Q[g,0];hx=hy=hz=0.
        for i in range(1,P.shape[1]):
            a,b,c=grad(S,x,y,z);ds=sd(S,x,y,z)
            on=min(max((z+14.5)/4.,0.),1.)*min(max((5-ds)/2.,0.),1.)
            fx,fy,fz=flow(x,y,z,side[g],a,b,c,fr[g])
            lift=.13*np.exp(-(i-1)*.7)*(.4+rank[g])
            gx=0.;gy=0.;gz=-1.
            if z<-17 and z>-37: gy=-.22*fwd[g]
            if z<-17: gx=-.3*min(max((abs(x)-9.)/4.,0.),1.)*(1. if x>0 else -1.)
            tx=on*(fx+lift*a)+(1-on)*gx;ty=on*(fy+lift*b)+(1-on)*gy;tz=on*(fz+lift*c)+(1-on)*gz
            if i==1: hx,hy,hz=tx,ty,tz
            # crowding, looked up where this guide lay last time
            u,v,w=Q[g,i];ia=int(u+30.5);ib=int(v+30.5);ic=int(w+78.5)
            if i>2 and ia>2 and ib>2 and ic>2 and ia<D.shape[0]-3 and ib<D.shape[1]-3 and ic<D.shape[2]-3 and D[ia,ib,ic]>.4*rest:
                q=push/rest;kx=-q*(D[ia+2,ib,ic]-D[ia-2,ib,ic]);ky=-q*(D[ia,ib+2,ic]-D[ia,ib-2,ic])
                q=1.-.75*min(max((z+16.)/6.,0.),1.);kx*=q;ky*=q;m=np.sqrt(kx*kx+ky*ky);l=min(1.,.45/(m+1e-9));tx+=kx*l;ty+=ky*l
            k=.34+.22*on
            hx+=k*(tx-hx);hy+=k*(ty-hy);hz+=k*(tz-hz)
            need=.10+(.2+.38*rank[g])*min(i/8.,1.) if z>-18 else .3+.7*rank[g]
            if ds<need+.6:
                q=hx*a+hy*b+hz*c
                if q<0: 
                    q*=min((need+.6-ds)/.6,1.);hx-=q*a;hy-=q*b;hz-=q*c
            q=np.sqrt(hx*hx+hy*hy+hz*hz)
            if q<.35: hx+=.3*a;hy+=.3*b-.6*fwd[g];hz-=.1;q=np.sqrt(hx*hx+hy*hy+hz*hz)
            hx/=q;hy/=q;hz/=q
            nx=x+SEG*hx;ny=y+SEG*hy;nz_=z+SEG*hz
            ds=sd(S,nx,ny,nz_)
            if ds<need:
                a,b,c=grad(S,nx,ny,nz_);q=min(need-ds,.5);nx+=q*a;ny+=q*b;nz_+=q*c
                q=SEG/np.sqrt((nx-x)**2+(ny-y)**2+(nz_-z)**2);nx=x+(nx-x)*q;ny=y+(ny-y)*q;nz_=z+(nz_-z)*q
            x,y,z=nx,ny,nz_;P[g,i,0]=x;P[g,i,1]=y;P[g,i,2]=z
az=np.degrees(np.arctan2(np.abs(G0[:,0]-1.5*(G0[:,2]>-5)),-(G0[:,1]+4.5)))
coh=np.sin(G0[:,0]*.9+G0[:,2]*.5)+np.sin(G0[:,1]*.8-G0[:,2]*.4+2)
fr=1+.18*coh; 
split=np.where(side>0,88,62)+14*coh                        # more hair forward on one side than on the other
fwd=np.where(az<split,1.,-1.)
P=np.repeat(G0[:,None],NP,1);D=np.zeros((62,62,84));Q=P.copy()
for it in range(45):
    push=0 if it==0 else .22
    grow(P,Q,SDF,D,side,rank,fr,fwd,A['pack'],push)
    Q=P.copy() if it==0 else Q+(.35 if it<30 else .15)*(P-Q);splat(Q,D)
P=Q.copy()
log('drape',D.max(),'tip z',np.percentile(P[:,-1,2],[5,50,95]).round(1))
went=np.where(P[np.arange(NG),(P[:,:,2]<-33).argmax(1),1]<-3,1.,-1.);log('guides that ended on the other side',(went!=fwd).sum());fwd=went
stuck=((np.diff(P[...,2],axis=1)>.05)&(P[:,1:,2]<-19)).sum(1)>1;log('guides caught on the shoulder',stuck.sum())
near=cKDTree(np.c_[G0,side*20,fwd*20][~stuck]).query(np.c_[G0,side*20,fwd*20][stuck])[1]
P[stuck]=P[~stuck][near]+(G0[stuck]-G0[~stuck][near])[:,None]
# smooth guides against their neighbours, which removes crossings
q=np.c_[G0,side*SK(G0[:,1]),fwd*20];_,nn=cKDTree(q).query(q,k=7)
off=P-P[:,:1]
for _ in range(2):off=.4*off+.6*off[nn].mean(1)
P=off+P[:,:1]
# ---------- strands
r0,m0=scalp(A['N'],21);N=len(r0);ps=np.where(r0[:,0]>PART(r0[:,1]),1.,-1.)
# a hair follows only guides that pass the shoulder on its own side, front or back, or the average runs through the body
fs=fwd[cKDTree(np.c_[G0,side*SK(G0[:,1])]).query(np.c_[r0,ps*SK(r0[:,1])])[1]]
kg=cKDTree(np.c_[G0,side*SK(G0[:,1]),fwd*20]);dist,ii=kg.query(np.c_[r0,ps*SK(r0[:,1]),fs*20],k=5)
w=1/(dist+.12)**2;w/=w.sum(1)[:,None]
K=A['pts']
def guidecurve(ii,w,root):
    o=np.zeros((len(ii),NP,3),'f4');off=(P-P[:,:1]).astype('f4')
    for j in range(ii.shape[1]):o+=off[ii[:,j]]*w[:,j,None,None].astype('f4')
    return o+root[:,None].astype('f4')
X=guidecurve(ii,w,r0)
def assign(n,seed,jit):
    r=np.random.default_rng(seed);c=r.choice(N,n,replace=False);q=np.c_[r0,ps*SK(r0[:,1]),fs*20]
    return c,cKDTree(q[c]).query(q+np.c_[r.normal(0,jit,(N,3)),np.zeros((N,2))])[1]
c1,l1=assign(A['locks'],5,.18);c2,l2=assign(A['fine'],6,.05)
s=np.arange(NP)*SEG
r=np.random.default_rng(8);fly=(r.random(N)<.035)&((np.abs(np.degrees(np.arctan2(r0[:,0],-(r0[:,1]+4.5))))>80)|(r0[:,2]>-6));fk=np.where(fly,.25,1)[:,None]
def pull(X,cen,lab,amt):X+=(X[cen][lab]-X)*(amt*fk*r.uniform(.75,1.1,(N,1)))[...,None].astype('f4')
pull(X,c2,l2,.72*ss(1.5,16,s)[None]);pull(X,c1,l1,(.30*ss(5,18,s)+.36*ss(22,55,s))[None]*r.uniform(.6,1.3,A['locks'])[l1][:,None])
# waves: a loose helix per lock, in step within a lock
T=np.gradient(X,axis=1);T/=np.linalg.norm(T,axis=2)[...,None]+1e-9
out=np.zeros_like(X)
@nb.njit(parallel=True,cache=True)
def frames(X,S,out):
    for a in nb.prange(X.shape[0]):
        for i in range(X.shape[1]):out[a,i]=grad(S,X[a,i,0],X[a,i,1],X[a,i,2])
frames(X,SDF,out)
for _ in range(6):out[:,1:]=.4*out[:,1:]+.6*out[:,:-1]
B=np.cross(T,out);B/=np.linalg.norm(B,axis=2)[...,None]+1e-6;O=np.cross(B,T)
# the phase follows height, not length, so locks that hang side by side swing together wherever they are rooted
nl=A['locks'];mid=X[c1,30];ph=(r.uniform(-1,1,nl)*A['mix']+np.sin(mid[:,0]*.35+.6)*1.3+np.sin(mid[:,1]*.4)*.8)[l1]+r.normal(0,.2,A['fine'])[l2]+r.normal(0,.1,N)
per=(A['period']*r.uniform(.93,1.08,nl))[l1]*r.normal(1,.012,A['fine'])[l2]
amp=(A['wave']*r.uniform(.55,1.25,nl))[l1]*r.normal(1,.12,N)
am=amp[:,None]*(.10*ss(3,9,s)[None]+.90*ss(0,1,(s[None]-(11+r.uniform(-4,5,nl))[l1][:,None])/20))
zz=X[:,:,2];th=-2*np.pi*(zz+18)/per[:,None]*(1-.004*(zz+18))+ph[:,None]
X+=(am*np.sin(th))[...,None]*B+(am*.55*np.cos(th))[...,None]*O
# fine disorder
def noise(k,seed):
    q=np.random.default_rng(seed).normal(0,1,(N,k,3)).astype('f4');t=np.linspace(0,k-1.001,NP);i=t.astype(int);f=(t-i);f=(f*f*(3-2*f))[None,:,None].astype('f4')
    return q[:,i]*(1-f)+q[:,i+1]*f
g=(ss(0,30,s)[None]*np.where(fly,.6,.085)[:,None])[...,None].astype('f4')
X+=noise(7,31)*g+noise(20,32)*g*.35
# haircut: scissor line plus uneven, tapered ends
a0=np.degrees(np.arctan2(np.abs(X[:,40,0]),-(X[:,40,1]+2)))
cut=-49-7*ss(50,170,a0)+r.normal(0,1.3,nl)[l1]+r.exponential(3.2,N)-1
short=np.where(m0<1.0,r.uniform(.25,1,N),1)
L=np.empty(N)
below=X[:,:,2]<cut[:,None];L=np.where(below.any(1),below.argmax(1),NP-1)*SEG
L=np.clip(L*np.where(r.random(N)<.12,r.uniform(.55,1,N),1)*short,3,s[-1])
t=np.linspace(0,1,K)[None]*L[:,None]/SEG;i=np.minimum(t.astype(int),NP-2);f=(t-i)[...,None].astype('f4')
ar=np.arange(N)[:,None];g=lambda j:X[ar,np.clip(j,0,NP-1)]
p0,p1,p2,p3=g(i-1),g(i),g(i+1),g(i+2)
Y=.5*(2*p1+(p2-p0)*f+(2*p0-5*p1+4*p2-p3)*f*f+(3*p1-p0-3*p2+p3)*f**3)
@nb.njit(parallel=True,cache=True)
def settle(Y,S,L):
    k=Y.shape[1]
    for a in nb.prange(Y.shape[0]):
        for i in range(1,k):
            need=min(.02+.05*i*L[a]/k,.12)
            for _ in range(4):
                x,y,z=Y[a,i];q=sd(S,x,y,z)
                if z<-23: need=.12+.26*min((-23-z)/4.,1.)
                if q<need:
                    n=grad(S,x,y,z)
                    for m in range(3):Y[a,i,m]+=n[m]*(need-q)
settle(Y,SDF,L)
# drop the few hairs that crossed the bare throat or the middle of the chest
bad=((np.abs(Y[...,0])<3.0)&(Y[...,1]<-3)&(Y[...,2]<-19)&(Y[...,2]>-34)).any(1);jump=(np.linalg.norm(np.diff(Y,axis=1),axis=2)>2.2*L[:,None]/K).any(1)
log('dropped: throat',bad.sum(),'pushed through the body',(jump&~bad).sum());bad|=jump
Y,r0,m0,l1,l2,ps,L=[q[~bad] for q in (Y,r0,m0,l1,l2,ps,L)];N=len(Y)
u=np.linspace(0,1,K)[None]
W=.0085*np.clip(r.normal(1,.12,N),.6,1.4)[:,None]*np.where(m0<1,.7,1)[:,None]*(1-.65*u**4)
np.savez(A['out'],P=Y.astype('f4'),W=np.broadcast_to(W,(N,K)).astype('f4'),lock=l1,fine=l2,G=P.astype('f4'),side=ps)
log('done',N,K,'mean length',L.mean().round(1),'finite',np.isfinite(Y).all())
