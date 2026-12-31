"""Braided and tied-up styles on the same head. Usage: tied.py style=braid|updo|cascade bust=out/bust.npz loose=out/hair.npz out=out/braid.npz

Each strand is combed over the scalp to a tie, enters a bundle there, and follows it: a three-strand braid or a coiled
rope laid along a path. Face-framing strands are borrowed from the loose style (groom.py), so run that first."""
import sys,time
import numba as nb,numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
from head import babies,field,grad,hairline,sd,scalp,ss
A=dict(style='braid',bust='out/bust.npz',loose='out/hair.npz',out='out/tied.npz',N=80000,pts=150,seed=4,jewels=0)          # jewels=1 narrows the braids where jewelry.py puts its cuffs
for x in sys.argv[1:]:
    k,v=x.split('=');A[k]=type(A[k])(v)
T0=time.time();log=lambda *a:print(f'{time.time()-T0:5.1f}s',*a,flush=True)
d=np.load(A['bust']);SDF=field(d);log('sdf');r=np.random.default_rng(A['seed'])
r0,m0=scalp(d,A['N'],21,True);N=len(r0);X0,Y0,Z0=r0.T;AX=np.abs(X0)
def labels(n,seed):
    q=np.random.default_rng(seed).choice(N,n,replace=False);return cKDTree(r0[q]).query(r0)[1]
l1=labels(420,5);l2=labels(5000,6)
M=90;STEP=.5
@nb.njit(parallel=True,cache=True)
def comb(R0,tgt,via,wv,top,stop,S,P,cnt):
    """hug the scalp from each root to the tie; `via` bends the way there, `top` is how high the hair rides at the tie"""
    for a in nb.prange(R0.shape[0]):
        x,y,z=R0[a];P[a,0]=R0[a];d0=np.sqrt((tgt[a,0]-x)**2+(tgt[a,1]-y)**2+(tgt[a,2]-z)**2)+1e-6;n=1;hx=hy=hz=0.
        for i in range(1,P.shape[1]):
            dx=tgt[a,0]-x;dy=tgt[a,1]-y;dz=tgt[a,2]-z;ds=np.sqrt(dx*dx+dy*dy+dz*dz)
            if ds<stop:break
            f=min(max(1-ds/d0,0.),1.);w=wv*(1-f)**2
            dx=dx/ds+w*via[a,0];dy=dy/ds+w*via[a,1];dz=dz/ds+w*via[a,2]
            nx,ny,nz=grad(S,x,y,z);q=dx*nx+dy*ny+dz*nz;dx-=q*nx;dy-=q*ny;dz-=q*nz
            q=1/(np.sqrt(dx*dx+dy*dy+dz*dz)+1e-6);k=1. if i==1 else .35
            hx+=k*(dx*q-hx);hy+=k*(dy*q-hy);hz+=k*(dz*q-hz);q=STEP/(np.sqrt(hx*hx+hy*hy+hz*hz)+1e-6)
            x+=hx*q;y+=hy*q;z+=hz*q
            want=.06+(top[a]-.06)*min(i*STEP/(1.6 if R0[a,2]>-5 else 3.),1.)
            nx,ny,nz=grad(S,x,y,z);e=want-sd(S,x,y,z)
            e=e if e>0 else e*.35
            x+=nx*e;y+=ny*e;z+=nz*e
            P[a,i,0]=x;P[a,i,1]=y;P[a,i,2]=z;n=i+1
        cnt[a]=n
        for i in range(n,P.shape[1]):P[a,i]=P[a,n-1]
def unit(v):return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def ondist(p,h,least=False):
    """move points to distance h from the body, or only the ones that are closer than that"""
    p=np.array(p,float);h=np.broadcast_to(h,len(p))
    for _ in range(4):
        for i in range(len(p)):
            e=h[i]-sd(SDF,*p[i])
            if e>0 or not least:p[i]+=np.array(grad(SDF,*p[i]))*e
    return p
def axis(way,h=None,n=300,flat=None,hang=False):
    """smooth path through waypoints with frames; h keeps it that far off the body, or at least that far if it hangs"""
    way=np.array(way,float);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(way,axis=0),axis=1)**.7)]
    p=CubicSpline(t,way)(np.linspace(0,t[-1],n))
    if h is not None:
        for _ in range(6 if hang else 1):
            p=ondist(p,h,hang)
            for _ in range(40):p[1:-1]=.5*p[1:-1]+.25*(p[2:]+p[:-2])
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];u=np.linspace(0,s[-1],n);p=np.stack([np.interp(u,s,p[:,i]) for i in range(3)],1)
    T=unit(np.gradient(p,axis=0));O=np.array([grad(SDF,*q) for q in p]) if flat is None else flat(p)
    for _ in range(30):O[1:-1]=.5*O[1:-1]+.25*(O[2:]+O[:-2])
    O=unit(O-(O*T).sum(1,keepdims=True)*T);return dict(p=p,T=T,O=O,B=np.cross(T,O),s=u,L=s[-1])
def follow(ax,s,b,o):
    s=np.clip(s,0,ax['L']);f=lambda q:np.stack([np.interp(s,ax['s'],q[:,i]) for i in range(3)],-1)
    return f(ax['p'])+f(ax['B'])*b[...,None]+f(ax['O'])*o[...,None]
def disc(idx,j=.16):
    """place in the bundle: neighbours on the scalp stay neighbours"""
    q=np.random.default_rng(7);n=5000;rr=np.sqrt(q.random(n));t=q.random(n)*2*np.pi;c=np.stack([rr*np.cos(t),rr*np.sin(t)],1)[l2[idx]]+r.normal(0,j,(len(idx),2))
    return c/np.maximum(1,np.linalg.norm(c,axis=1))[:,None]
def braid(ax,idx,W,pitch,lead,tail=5.,taper=.65,tie=True,twist=.5,slim=0,k=None,neck=.42,cuffs=(),squeeze=.56):
    """three-strand braid; W is its half width"""
    n=len(idx);D=disc(idx);k=lobe(ax,idx) if k is None else np.full(n,k);S=np.linspace(0,1,150)[None]*(ax['L']*np.clip(1-r.exponential(.03,n),.8,1) if tie else np.full(n,ax['L']))[:,None]
    end=ax['L']-tail if tie else ax['L']+9
    sc=1-(1-taper)*np.clip(S/ax['L'],0,1);on=ss(0,lead,S)*(1-ss(end-2.2,end-.2,S))
    if slim:sc=sc*(.5+.5*ss(0,slim,S))      # starts slim, so it lies close at the temple
    for c in (cuffs if A['jewels'] else ()):sc=sc*(1-(1-squeeze)*np.exp(-((S-c*ax['L'])/(.62*W+.35))**4))
    ph=2*np.pi*(S/pitch+k[:,None]/3)
    a=.56*W*np.sin(ph)*on*sc;b=.27*W*np.sin(2*ph)*on*sc
    rad=(.54*on+neck*(1-on))*W*sc
    ax['cuffs']=[c*ax['L'] for c in cuffs]
    if tie:
        ax['end']=end
        g=np.clip((S-end)/tail,0,1);rad=np.where(S>end-.3,W*sc*(.30+.55*np.sin(np.pi*np.minimum(g*1.15,1))**.8*(1-.4*g)),rad)
    t=twist*2*np.pi*S/pitch;u=D[:,:1]*np.cos(t)-D[:,1:]*np.sin(t);v=D[:,:1]*np.sin(t)+D[:,1:]*np.cos(t)
    return follow(ax,S,a+rad*u,b+rad*.80*v)
def lobe(ax,idx):
    """which of the three bundles: split by where the hair arrives round the tie"""
    q=r0[idx]-ax['p'][0];t=np.arctan2(q@ax['O'][0],q@ax['B'][0]);o=np.argsort(np.argsort(t[np.unique(l1[idx],return_index=True)[1]]))
    un,inv=np.unique(l1[idx],return_inverse=True);w=np.bincount(inv);c=np.empty(len(un));o=np.argsort([t[inv==i].mean() for i in range(len(un))]);cs=np.cumsum(w[o])/w.sum();c[o]=np.minimum((cs*2.999).astype(int),2)
    return c[inv]
def rope(ax,idx,R,turns,taper=.7):
    D=disc(idx,.1);S=np.linspace(0,1,150)[None]*ax['L']*np.clip(1-r.exponential(.04,len(idx)),.75,1)[:,None];sc=R*(1-(1-taper)*S/ax['L'])
    t=turns*2*np.pi*S/ax['L'];u=D[:,:1]*np.cos(t)-D[:,1:]*np.sin(t);v=D[:,:1]*np.sin(t)+D[:,1:]*np.cos(t)
    return follow(ax,S,sc*u,sc*v)
def noise(n,k,m,seed):
    q=np.random.default_rng(seed).normal(0,1,(n,k,3));t=np.linspace(0,k-1.001,m);i=t.astype(int);f=t-i;f=(f*f*(3-2*f))[None,:,None];return q[:,i]*(1-f)+q[:,i+1]*f
def waves(ax,idx,wide,thick,amp=1.1,period=9.5,start=7):
    """loose wavy hair falling from the tie and spreading as it goes"""
    n=len(idx);q=np.random.default_rng(12);un=l1[idx];D=(disc(idx,.05)*.35+(lambda c:c/np.maximum(1,np.linalg.norm(c,axis=1))[:,None])(q.normal(0,.62,(420,2)))[un]*.85+r.normal(0,.05,(n,2)))
    S=np.linspace(0,1,150)[None]*(ax['L']*np.clip(q.uniform(.80,1.0,420)[un]-r.exponential(.05,n),.45,1))[:,None]
    sp=ss(0,24,S);g=1-.30*ss(.55,1,S/S[:,-1:]);ph=(q.uniform(-1,1,420)*1.3)[un][:,None]+D[:,:1]*1.6+q.normal(0,.2,5000)[l2[idx]][:,None]
    z=follow(ax,S,np.zeros_like(S),np.zeros_like(S))[...,2];th=-2*np.pi*z/(period*q.uniform(.93,1.08,420)[un])[:,None]+ph;am=amp*q.uniform(.6,1.25,420)[un][:,None]*ss(start-4,start+14,S)
    return follow(ax,S,D[:,:1]*(1.1+(wide-1.1)*sp)*g+am*np.sin(th),D[:,1:]*(.9+(thick-.9)*sp)+am*.5*np.cos(th)*(1-.3*D[:,1:]))
K=A['pts'];OUT=[];LEN=[];SRC=[]
def resample(P,K,dense=0,share=.56):
    """even points along each strand; the first `dense` cm can take a larger share of them"""
    s=np.concatenate([np.zeros((len(P),1)),np.cumsum(np.linalg.norm(np.diff(P,axis=1),axis=2),1)],1);o=np.empty((len(P),K,3));u=np.linspace(0,1,K)[None]*np.ones((len(P),1));T=s[:,-1:]*u
    if dense:T=np.where(u<share,dense*u/share,dense+(s[:,-1:]-dense)*(u-share)/(1-share))
    rs(P,s,T,o);return o,s[:,-1]
@nb.njit(parallel=True,cache=True)
def rs(P,s,T,o):
    K=o.shape[1];n=P.shape[1]
    for a in nb.prange(P.shape[0]):
        j=0
        for i in range(K):
            t=T[a,i]
            while j<n-2 and s[a,j+1]<t:j+=1
            f=(t-s[a,j])/(s[a,j+1]-s[a,j]+1e-9);f=min(max(f,0.),1.)
            for m in range(3):o[a,i,m]=P[a,j,m]*(1-f)+P[a,j+1,m]*f
def bridge(P,c,Q,J,join):
    """smooth hand-over from the last used point of P (c points used) to point J of Q"""
    a=np.arange(len(P));e=P[a,c-1];e0=P[a,np.maximum(c-4,0)];q0=Q[:,J];tq=unit(Q[:,J+2]-Q[:,J]);g=np.linalg.norm(q0-e,axis=1)[:,None];te=unit(e-e0+1e-6*(q0-e))
    t=np.linspace(0,1,join)[None,1:-1,None];h=lambda x:x[:,None]
    return (2*t**3-3*t**2+1)*h(e)+(t**3-2*t**2+t)*h(te*g)+(-2*t**3+3*t**2)*h(q0)+(t**3-t**2)*h(tq*g)
AXES=[]
def gather(idx,ax,make,layer=.9,via=(0,0,0),wv=0.,stop=2.6,rough=.05,join=16,fly=.03,dense=0):
    """comb the strands in idx to the start of ax, then run them along make(ax)"""
    R0=r0[idx];tgt=np.repeat(ax['p'][:1],len(idx),0);dist=np.linalg.norm(R0-tgt,axis=1)
    top=.12+layer*np.clip(dist/dist.max(),0,1)*r.uniform(.55,1.1,420)[l1[idx]]+.12*r.random(5000)[l2[idx]]
    P=np.empty((len(idx),M,3));c=np.empty(len(idx),'i8');v=np.broadcast_to(np.array(via,float),(3,)) if np.ndim(via)==1 else None
    V=np.repeat(v[None],len(idx),0) if v is not None else via
    comb(R0,tgt,V,wv,top,stop,SDF,P,c);Q=make(ax,idx);AXES.append(ax)
    J=4;br=bridge(P,c,Q,J,join)
    F,Ln=resample(np.concatenate([P,br,Q[:,J:]],1),K,dense)
    for _ in range(2):F[:,1:-1]=.5*F[:,1:-1]+.25*(F[:,2:]+F[:,:-2])
    fl=np.where(r.random(len(idx))<fly,6,1)[:,None,None];F+=noise(len(idx),9,K,len(OUT)+3)*rough*fl*ss(0,.15,np.linspace(0,1,K))[None,:,None]+noise(len(idx),30,K,len(OUT)+50)*rough*.35*fl*ss(0,.1,np.linspace(0,1,K))[None,:,None]
    OUT.append(F);LEN.append(Ln);SRC.append(idx);log('group',len(OUT),len(idx),'strands, length',Ln.mean().round(1))
@nb.njit(parallel=True,cache=True)
def settle(Y,S):
    for a in nb.prange(Y.shape[0]):
        for i in range(1,Y.shape[1]):
            need=min(.03+.03*i,.12)
            for _ in range(3):
                x,y,z=Y[a,i];q=sd(S,x,y,z)
                if z<-24:need=.3
                if q<need:
                    n=grad(S,x,y,z)
                    for m in range(3):Y[a,i,m]+=n[m]*(need-q)
def borrow(sel,cut):
    """face-framing strands from the loose style, cut to a softer length"""
    h=np.load(A['loose']);P=h['P'];f=h['lock'];m=sel(P[:,0]);keep=np.flatnonzero(m);P=P[keep].astype(float)
    z=cut(P[:,0])+np.random.default_rng(2).normal(0,1.2,len(P))-np.random.default_rng(3).exponential(1.5,len(P))
    below=P[:,:,2]<z[:,None];n=np.where(below.any(1),below.argmax(1),P.shape[1]-1)
    for a in range(len(P)):P[a,n[a]:]=P[a,n[a]]
    P,_=resample(P,K);OUT.append(P);LEN.append(np.linalg.norm(np.diff(P,axis=1),axis=2).sum(1));SRC.append(None);log('face strands',len(P))
tend=(lambda p:(np.abs(p[:,0])>3.4)&(np.abs(p[:,0])<7.2)&(p[:,1]<-7.6)&(p[:,2]<hairline(p)+1.7)) if A['style']=='cascade' else lambda p:(np.abs(p[:,0])>4.2)&(np.abs(p[:,0])<7.1)&(p[:,1]<-8.)&(p[:,2]<hairline(p)+2.1)
free=~tend(r0)
sgn=np.where(X0>1.2,1,-1)
if A['style']=='cascade':
    # a loose coil high on the head; braids and waves fall from under it, one braid forward over the left shoulder
    c=np.array([0.,2.2,-1.1]);n=unit(np.array([0,.62,.78]));n0=n;u=np.array([1.,0,0]);v=np.cross(n,u);base=c+n*.5
    ring=lambda th,R,h:base+np.outer(np.cos(th)*R,u)+np.outer(np.sin(th)*R,v)+np.outer(np.broadcast_to(h,len(th)),n)
    lab=r.random(420)[l1];low=free&(Z0<-6.)&(Y0>-7);hi=free&~low;more=hi&(lab>.74)&(Z0<-1.2);g_coil=np.flatnonzero(hi&(lab<.48));g_loop=np.flatnonzero(hi&(lab>=.48)&~more)
    th=np.linspace(0,2*np.pi*1.75,50);x=th/th[-1]
    coil=axis(np.r_[[base+n*.5],(ring(th+2.2,2.9-1.75*x,1.3+2.1*x**.9)+np.outer(.35*np.sin(th*2.3+1),n)+np.outer(.3*np.sin(th*1.7),u))[2:]],flat=lambda p:np.repeat(n[None],len(p),0))
    tl=np.linspace(0,2*np.pi*1.05,36);loop=axis(np.r_[[base+n*.5],(ring(tl-.9,3.7+.3*np.sin(tl*2+.5),.9+.35*np.sin(tl*3)))[2:]],flat=lambda p:np.repeat(n[None],len(p),0))
    gather(g_coil,coil,lambda a,i:rope(a,i,1.65,3.2,taper=.75),layer=1.5,stop=2.8,rough=.06,fly=.04)
    gather(g_loop,loop,lambda a,i:rope(a,i,1.35,3,taper=.8),layer=1.5,stop=2.8,rough=.06,fly=.04)
    part=lab;h=lambda *a:np.interp(np.linspace(0,1,300),[0,.12,.3,.6,1],a)
    fall=axis([(0,6.2,-4.6),(0,7.6,-8.),(-.3,7.4,-15),(-.8,6.6,-22),(-1.2,8.5,-30),(-1.4,10.,-40),(-1.4,9.6,-54)],h(1.6,2.2,2.0,1.9,1.9))
    b1=axis([(1.5,5.9,-4.4),(3.8,7.2,-7.6),(6.2,7.,-13),(8.,5.4,-18.5),(9.2,1.6,-22.6),(9.4,-3.6,-25.6),(9.4,-9.4,-30.5),(9.8,-13.,-37.5),(10.,-14.2,-47)],h(1.5,2.2,2.0,1.7,1.7),hang=True)
    b2=axis([(-1.2,6.3,-4.6),(-2.6,8.6,-8.6),(-3.2,9.6,-16),(-3.8,9.4,-24),(-4.4,11.,-33),(-4.6,12.2,-46)],h(2.2,3.6,3.9,3.9,3.9))
    b3=axis([(.8,6.4,-4.6),(1.6,8.6,-9),(2.2,9.4,-17),(2.6,9.3,-25),(2.6,11.,-34),(2.4,11.8,-42)],h(2.2,3.6,3.9,3.8,3.8))
    for a,q,W,p,cf in ((b1,low&(part<.26),1.35,5.0,(.22,.42,.62)),(b2,low&(part>=.26)&(part<.41),1.1,4.2,(.35,.66)),(b3,low&(part>=.41)&(part<.52),.95,3.7,(.5,))):
        gather(np.flatnonzero(q),a,lambda a,i:braid(a,i,W,p,2.,tail=5,taper=.75,neck=.6,cuffs=cf),layer=1.,stop=2.6,rough=.07,fly=.05)
    gather(np.flatnonzero(low&(part>=.52)|more),fall,lambda a,i:waves(a,i,7.6,1.5),layer=1.2,stop=2.6,rough=.06,fly=.04)
    borrow(tend,lambda p:np.where(p[:,0]>0,-23.,-27.)+3*np.sin(p[:,1]*4))
elif A['style']=='braid':
    # two slim braids run back from the temples; everything joins one heavy braid that comes forward over the left shoulder
    front=free&(Y0<-7.2)&(Z0>-8.5)
    main=axis([(1.3,4.9,-13.6),(2.7,4.7,-17.),(5.6,3.7,-20.8),(8.6,.6,-24.2),(8.9,-5.,-28.5),(7.8,-9.8,-34),(7.2,-12.5,-41),(7.4,-12.4,-49)],np.interp(np.linspace(0,1,300),[0,.08,1],[1.7,2.0,2.0]))
    log('main braid length',round(main['L'],1))
    heavy=lambda i,k=None:braid(main,i,2.5,8.4,1.6,tail=7,taper=.6,k=k,neck=.62,cuffs=(.30,.52,.71))
    for q in (-1,1):
        a=axis([(q*6.6,-7.4,-5.2),(q*7.3,-3.,-6.4),(q*6.4,1.5,-8.2),(q*3.9,4.2,-10.2),(1.3+q*1.7,5.2,-12.6),(1.5+q*1.1,5.3,-14.6)],np.interp(np.linspace(0,1,300),[0,.25,.6,.8,1],[.75,1.35,2.2,2.5,2.6]))
        def into(a,i,q=q):   # the slim braid runs on into the heavy one and becomes part of one of its three bundles
            S1=braid(a,i,1.2,4.3,1.5,tie=False,taper=.85,slim=9,cuffs=(.62,));S2=heavy(i,1 if q*main['B'][0][0]>0 else 2);n=np.full(len(i),138)
            return np.concatenate([S1[:,:138],bridge(S1,n,S2,9,14),S2[:,9:]],1)
        gather(np.flatnonzero(front&(sgn==q)),a,into,dense=36,layer=.45,via=(0,.7,0),wv=.8,stop=2.0)
    gather(np.flatnonzero(free&~front),main,lambda a,i:heavy(i),layer=1.15,via=(0,.4,-.3),wv=.5,stop=3.)
    borrow(tend,lambda p:np.where(p[:,0]>0,-27.,-30.))
else:
    # swept up into a coiled bun, with a braid round its base and slim braids from the temples
    c=np.array([0.,4.6,-6.2]);n=unit(np.array([0,.86,.50]));n0=n;u=np.array([1.,0,0]);v=np.cross(n,u);base=c+n*.2
    ring=lambda th,R,h:base+np.outer(np.cos(th)*R,u)+np.outer(np.sin(th)*R,v)+np.outer(np.broadcast_to(h,len(th)),n)
    front=free&(Y0<-7.2)&(Z0>-8.5);rest=np.flatnonzero(free&~front)
    for q in (-1,1):
        a=axis([(q*6.4,-7.6,-4.4),(q*7.2,-3.4,-5.),(q*6.2,.6,-5.6),(q*4.3,3.4,-6.4),(q*2.2,5.2,-7.2)],np.interp(np.linspace(0,1,300),[0,.3,.6,1],[.7,.95,1.7,2.2]))
        gather(np.flatnonzero(front&(sgn==q)),a,lambda a,i:braid(a,i,1.05,3.9,1.5,tie=False,taper=.9,slim=9,cuffs=(.55,)),layer=.45,via=(0,.7,.1),wv=.8,stop=2.0)
    th=np.linspace(0,2*np.pi*2.35,60);x=th/th[-1]
    coil=axis(np.r_[[base+n*.6],ring(th+1.2,3.0-2.35*x**1.1,1.3+1.9*x**.8)[2:],[base+n*2.4]],flat=lambda p:np.repeat(n[None],len(p),0))
    tb=np.linspace(0,2*np.pi*1.06,40);wrap=axis(np.r_[[base+n*.6],ring(tb-1.7,4.25,.75)[2:]],flat=lambda p:unit(p-base-np.outer((p-base)@n,n))*.75+n*.65)
    pick=r.random(420)[l1[rest]]<.6
    gather(rest[pick],coil,lambda a,i:rope(a,i,1.4,7),layer=1.15,stop=2.8)
    gather(rest[~pick],wrap,lambda a,i:braid(a,i,1.25,4.6,2.5,tie=False,taper=.9),layer=1.15,stop=2.8)
    borrow(tend,lambda p:np.where(p[:,0]>0,-19.,-22.))
GR=np.concatenate([np.full(len(o),i) for i,o in enumerate(OUT)]);Y=np.concatenate(OUT);L=np.concatenate(LEN);settle(Y,SDF);n=len(Y)
jump=(np.linalg.norm(np.diff(Y,axis=1),axis=2)>5.*L[:,None]/K).any(1);log('dropped',jump.sum());Y=Y[~jump];GR=GR[~jump];n=len(Y)
W=.0085*(80000/A['N'])**.5*np.clip(r.normal(1,.12,n),.6,1.4)[:,None]*(1-.6*np.linspace(0,1,K)[None]**5)
B,BW=babies(d,1800,41,K,SDF,True);Y=np.r_[Y,B];W=np.r_[W,BW]
ex=dict(group=np.r_[GR,np.full(len(B),-1)])
for i,a in enumerate(AXES):ex|={f'ax{i}_{k}':a[k] for k in 'pTOBs'}|{f'ax{i}_cuffs':np.array(a.get('cuffs',[])),f'ax{i}_end':np.array(a.get('end',-1.))}
ex['style']=A['style']
if A['style']!='braid':ex|=dict(bun=c,bun_n=n0)
np.savez(A['out'],P=Y.astype('f4'),W=W.astype('f4'),**ex);log('done',n,K,'finite',np.isfinite(Y).all())
