"""Gold hair jewelry fitted to a braided or tied-up style. Usage: jewelry.py bust=out/bust.npz hair=out/braid.npz out=out/braid_gold [glb=1]

Make the hair with tied.py jewels=1 first. Pieces: engraved cuffs round the braids, a vine with leaves and berries round the
bun, and fine chains with drops that hang by gravity and rest on the hair. Sizes come from the hair itself. Writes .npz for render.py and, with glb=1, a .glb.

split=N also writes each cuff of braid N, and the chain on its first cuff, as its own piece (OUT_cuff0 ...), in the same place as in
the full set, so an engine can hang each one on the braid's nearest bone. OUT_pieces.npz holds where each sits: origin and axes."""
import sys
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter
from head import H,dim,field,grad,lo,sd
A=dict(bust='out/bust.npz',hair='out/braid.npz',out='out/gold',glb=0,seed=5,split=-1)
for x in sys.argv[1:]:
    k,v=x.split('=');A[k]=type(A[k])(v)
h=np.load(A['hair']);P=h['P'].astype('f8');GR=h['group'];style=str(h['style']);b=np.load(A['bust']);r=np.random.default_rng(A['seed']);V=[];F=[];n0=0;PC={}
def piece(i,name,k,p,*axes):
    if i==A['split']:PC[name]=(k,len(V),np.array([p,*axes]))
def unit(v):return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def add(v,f):
    global n0
    V.append(v);F.append(np.asarray(f)+n0);n0+=len(v)
def grid(n,m,closed=True):
    i,j=np.meshgrid(np.arange(n if closed else n-1),np.arange(m-1),indexing='ij');q=(i+1)%n
    a,b_,c,d=i*m+j,q*m+j,q*m+j+1,i*m+j+1;return np.concatenate([np.stack([a,b_,c],-1).reshape(-1,3),np.stack([a,c,d],-1).reshape(-1,3)])
def ball(c,R,axes=np.eye(3),k=10):
    t=np.linspace(0,2*np.pi,k*2,endpoint=False);p=np.linspace(0,np.pi,k);g=np.stack([np.outer(np.cos(t),np.sin(p)),np.outer(np.sin(t),np.sin(p)),np.outer(np.ones_like(t),np.cos(p))],-1).reshape(-1,3)
    add(np.asarray(c)+(g*R)@axes,grid(2*k,k)[:,::-1])
def tube(p,R,k=8,closed=False):
    p=np.asarray(p);T=unit(np.roll(p,-1,0)-np.roll(p,1,0) if closed else np.gradient(p,axis=0));u=unit(np.cross(T,[.3,.5,.81]));N=[u[0]]
    for i in range(1,len(p)):q=N[-1]-(N[-1]@T[i])*T[i];N.append(q/np.linalg.norm(q))
    N=np.array(N);B=np.cross(T,N);t=np.linspace(0,2*np.pi,k,endpoint=False);R=np.broadcast_to(R,len(p))
    v=p[None]+(np.cos(t)[:,None,None]*N+np.sin(t)[:,None,None]*B)*R[None,:,None];f=grid(k,len(p))
    if closed:
        a=np.arange(k);q=(a+1)%k;m=len(p);f=np.r_[f,np.stack([a*m+m-1,q*m+m-1,q*m],1),np.stack([a*m+m-1,q*m,a*m],1)]
    add(v.reshape(-1,3),f)
def ring(c,x,y,R,w,n=28,k=8):t=np.linspace(0,2*np.pi,n,endpoint=False);tube(c+R*(np.cos(t)[:,None]*x+np.sin(t)[:,None]*y),w,k,True)
# ---------- hair and body together as something jewelry can rest on
c=((P.reshape(-1,3)-lo)/H).round().astype(int);ok=((c>=0)&(c<dim)).all(1);c=c[ok]
occ=np.bincount(np.ravel_multi_index(c.T,dim),minlength=int(np.prod(dim))).reshape(dim);full=gaussian_filter(occ.astype(float),.6)>7
S=np.minimum(field(b),gaussian_filter((distance_transform_edt(~full)-distance_transform_edt(full)+.0)*H,.5)).astype('f8')
def rest(p,d,it=6):
    p=np.array(p,float)
    for _ in range(it):
        for i in range(len(p)):p[i]+=np.array(grad(S,*p[i]))*(d-sd(S,*p[i]))
    return p
def ax(i):return {'rows':np.flatnonzero((GR==i)|((GR<i)&(GR>=0)&(style=='braid')&(i==2)))}|{k:h[f'ax{i}_{k}'] for k in ('p','T','O','B','s','cuffs','end')}
def at(a,s):
    f=lambda q:np.array([np.interp(s,a['s'],q[:,k]) for k in range(3)]);T=unit(f(a['T']));O=f(a['O']);O=unit(O-(O@T)*T);return f(a['p']),T,O,np.cross(T,O)
# ---------- pieces
def cuff(a,s,L,wall=.07,beads=True):
    """band sized from the hair it holds, with rolled rims and a scroll pattern in relief"""
    p,T,O,B=at(a,s);Q=P[a['rows']].reshape(-1,3);q=Q-p;m=(np.abs(q@T)<L*.48)&(np.linalg.norm(q,axis=1)<3.2);x,y=q[m]@B,q[m]@O
    x0,x1=np.percentile(x,[2,98]);y0,y1=np.percentile(y,[2,98]);p=p+B*(x0+x1)/2+O*(y0+y1)/2;ra=(x1-x0)/2*1.03+wall;rb=(y1-y0)/2*1.03+wall
    # tuck stray hairs inside the band, easing off beyond its rims
    q=Q-p;z=np.abs(q@T)/L;m=(z<1.1)&(np.linalg.norm(q,axis=1)<4);x,y=q[m]@B,q[m]@O;e=np.hypot(x/(ra-wall),y/(rb-wall));lim=.95+np.clip(z[m]-.6,0,1)*1.6;f=np.minimum(1,lim/np.maximum(e,1e-6))-1
    Q[m]+=(x*f)[:,None]*B+(y*f)[:,None]*O;P[a['rows']]=Q.reshape(-1,P.shape[1],3)
    n,k=260,46;t=np.linspace(0,2*np.pi,n,endpoint=False);z=np.linspace(-1,1,k);Z,Th=np.meshgrid(z,t);per=2*np.pi*np.sqrt((ra*ra+rb*rb)/2);N=max(4,int(round(per/(L*.75))))
    rim=np.exp(-((np.abs(Z)-.88)/.085)**2)+.55*np.exp(-((np.abs(Z)-.66)/.045)**2)
    u=Th*N/2;w1=np.sin(u*2)*.42;scroll=np.exp(-((Z-w1)/.085)**2)+np.exp(-((Z+w1)/.085)**2)+.9*np.exp(-(((Z)/.13)**2+((np.mod(u*2/np.pi+.5,1)-.5)/.11)**2))
    d=.055*rim+.045*np.clip(scroll,0,1.1)*(np.abs(Z)<.6)-.02*(np.abs(Z)<.6);d*=np.clip(L/1.3,.6,1.2);bulge=.05*(1-Z**2)
    co,si=np.cos(Th),np.sin(Th);R=lambda e:p+((ra+e)*co)[...,None]*B+((rb+e)*si)[...,None]*O+(Z*L/2)[...,None]*T
    out=R(d+bulge);inn=R(np.full_like(Z,-wall));f=grid(n,k);o_=out.reshape(-1,3);tri=o_[f[:,:3]]
    # faces must point away from the braid: engines draw only their front side
    fl=-1 if (np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*(tri.mean(1)-p)).sum()<0 else 1
    add(o_,f[:,::fl]);add(inn.reshape(-1,3),f[:,::-fl])
    for e in (0,k-1):add(np.stack([out[:,e],inn[:,e]],1).reshape(-1,3),grid(n,2)[:,::fl if e else -fl])
    if beads:
        for t in np.arange(N)*2*np.pi/N+np.pi/N/2:ball(p+(ra+.06)*np.cos(t)*B+(rb+.06)*np.sin(t)*O,.075*np.clip(L/1.3,.7,1.2),k=7)
    return p,T,O,B,ra,rb
def leaf(p,d,up,L):
    """small pointed leaf with a raised rib, curling away from the hair"""
    d=unit(d);s=unit(np.cross(up,d));up=np.cross(d,s);u=np.linspace(0,1,12);w=np.linspace(-1,1,7);U,W=np.meshgrid(u,w,indexing='ij');wd=.30*L*np.sin(np.pi*U**.75)**.9+.004
    for sg in (1,-1):
        v=p+(U*L)[...,None]*d+(W*wd)[...,None]*s+(.22*L*U**2-.10*L*W**2*np.sin(np.pi*U)+.05*L*np.exp(-(W/.18)**2)*(1-U)+sg*.018)[...,None]*up;f=grid(12,7,False);add(v.reshape(-1,3),f if sg>0 else f[:,::-1])
def drop(p,size=1.):
    """pendant: ring, pierced lozenge, bead and spike"""
    x=np.array([1.,0,0]);o=np.array(grad(S,*p));o[2]=0;o=unit(o) if np.linalg.norm(o)>.1 else np.array([0,1.,0]);x=unit(np.cross(o,[0,0,1.]));z=np.array([0,0,-1.]);k=size
    ring(p+z*.12*k,x,z,.11*k,.028*k,18,6);c=p+z*.62*k
    lz=[c+x*.27*k,c+z*.40*k,c-x*.27*k,c-z*.40*k]
    q=np.concatenate([np.linspace(lz[i],lz[(i+1)%4],9)[:-1] for i in range(4)]);q=c+(q-c)*(1-.16*np.abs(np.sin(np.linspace(0,4*np.pi,len(q),endpoint=False))))[:,None];tube(q,.045*k,8,True)
    ball(c,.12*k,k=8)
    for e in lz[:1]+lz[2:3]:ball(e,.06*k,k=6)
    b0=p+z*1.12*k;ball(b0,np.array([.095,.095,.095])*k,k=8);u=np.linspace(0,1,14);tube(b0+np.outer(u*.75*k+.05*k,z),.075*k*np.sin(np.pi*(.12+.88*u))**.8+.004,8);ball(b0+z*.86*k,.045*k,k=6)
def chain(p,link=.20):
    """round links, each turned a quarter from the last"""
    p=np.asarray(p);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];m=max(2,int(s[-1]/(link*.72)));u=np.linspace(0,s[-1],m);q=np.stack([np.interp(u,s,p[:,i]) for i in range(3)],1);T=unit(np.gradient(q,axis=0))
    t=np.linspace(0,2*np.pi,14,endpoint=False)
    for i in range(m):
        o=np.array(grad(S,*q[i]));a=unit(np.cross(T[i],o));c=np.cross(a,T[i]);y=unit(a+c) if i%2 else unit(a-c);tube(q[i]+link*.52*np.cos(t)[:,None]*T[i]+link*.33*np.sin(t)[:,None]*y,link*.105,6,True)
def hang(p,L,d=.16):
    """follow gravity from p over whatever is underneath"""
    q=[np.array(p,float)];v=np.array([0,0,-1.])
    while len(q)*.2<L:
        x=q[-1]+unit(.5*v+.5*np.array([0,0,-1.]))*.2;e=d-sd(S,*x)
        if e>0:x=x+np.array(grad(S,*x))*min(e,.18)
        v=unit(x-q[-1]);q.append(x)
    return np.array(q)
def drape_back(a,b_,sag,n=90,gap=.13):
    """chain across the back of the head between a and b, lying on the outermost strands"""
    t=np.linspace(0,1,n);p=a*(1-t)[:,None]+b_*t[:,None];p[:,2]-=sag*4*t*(1-t);q=P.reshape(-1,3);q=q[(q[:,1]>0)&(q[:,2]>-22)][::3];y=np.empty(n)
    for i in range(n):
        m=(np.abs(q[:,0]-p[i,0])<.22)&(np.abs(q[:,2]-p[i,2])<.22);y[i]=np.percentile(q[m,1],99)+gap if m.sum()>20 else p[i,1]
    y=np.maximum(y,p[:,1]*(np.minimum(t,1-t)<.04)+y*(np.minimum(t,1-t)>=.04))
    for w in (3,2,1):y=np.max([np.roll(y,k)-.05*abs(k) for k in range(-w,w+1)],0)
    for _ in range(12):y[1:-1]=.5*y[1:-1]+.25*(y[2:]+y[:-2])
    p[:,1]=y;return p
def vine(path,O,closed=True,step=1.15,big=1.):
    """two wires twisted together, with leaves to both sides and berries between them"""
    n=len(path);T=unit(np.roll(path,-1,0)-np.roll(path,1,0));B=np.cross(T,O);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))];w=2*np.pi*np.round(s[-1]/1.5)/s[-1]
    for ph in (0,np.pi):tube(path+B*(.13*np.sin(s*w+ph))[:,None]+O*(.09*np.cos(s*w+ph)+.06)[:,None],.062*big,8,closed)
    for j,u in enumerate(np.arange(step/2,s[-1],step)):
        i=np.searchsorted(s,u)%n;g=1 if j%2 else -1;leaf(path[i]+O[i]*.1,T[i]*.75+B[i]*g*.8,O[i],(1.05+.35*r.random())*big)
        if j%2==0:
            for a in ((0,0),(.2,.13),(-.03,.25)):ball(path[i]+O[i]*.17-B[i]*g*(.2+a[0])+T[i]*a[1],.085*big,k=7)
        else:   # curling tendril
            t=np.linspace(0,1,26);R=.36*(1-.75*t);an=t*8.5;tube(path[i]+O[i]*.12-np.outer(.30*np.minimum(t*4,1)+R*np.sin(an)*.9,B[i]*g)+np.outer(R*np.cos(an)-.36,T[i])+np.outer(.1*t,O[i]),.034*big*(1-.3*t),6)
# ---------- place them
if 'bun' in h:
    c=h['bun'];n=h['bun_n'];u=np.array([1.,0,0]);v=np.cross(n,u);th=np.linspace(0,2*np.pi,150,endpoint=False);D=np.cos(th)[:,None]*u+np.sin(th)[:,None]*v
    q=P[np.isin(GR,(2,3) if style=='updo' else (0,1))].reshape(-1,3)-c;q=q[::2];hh=q@n;hv=1.15 if style=='updo' else 1.5;q=q[np.abs(hh-hv)<.45];an=np.arctan2(q@v,q@u);ra_=np.hypot(q@u,q@v);R=np.empty(150)
    for i,t in enumerate(th):m=np.abs((an-t+np.pi)%(2*np.pi)-np.pi)<.05;R[i]=np.percentile(ra_[m],96) if m.sum()>30 else np.nan
    R=np.where(np.isnan(R),np.nanmedian(R),R);R=np.minimum(R,np.median(R)*1.2)
    for _ in range(10):R=np.maximum(R*.97,.5*R+.25*(np.roll(R,1)+np.roll(R,-1)))
    p=c+n*hv+D*(R+.10)[:,None];O=unit(D+n*.35);vine(p,O,step=.98,big=1.12 if style=='updo' else 1.)
    low=np.argsort(p[:,2]);k=low[0]
    for off,L in ((-24,2.6),(-12,4.2),(0,5.6),(12,4.2),(24,2.6)):q=hang(p[(k+off)%150]+O[(k+off)%150]*.12,L);chain(q);drop(q[-1],.95)
    if style=='updo':
        for i in (0,1):
            a=ax(i)
            for s in a['cuffs']:cuff(a,s,1.15)
    else:
        for i,L in ((2,1.6),(3,1.35),(4,1.2)):
            a=ax(i)
            for j,s in enumerate(a['cuffs']):
                k=len(V);p,T,O,B,ra,rb=cuff(a,s,L);piece(i,f'cuff{j}',k,p,T,O,B)
                if j==0:k=len(V);e=p+T*L*.42+O*(rb+.14);q=hang(e,1.9);chain(q,.16);drop(q[-1],.7);piece(i,'chain',k,e,T,O,B)
            k=len(V);p,T,O,B,ra,rb=cuff(a,float(a['end'])+.1,1.1);piece(i,'end',k,p,T,O,B)
else:
    top=[]
    for i in (0,1):
        a=ax(i)
        for s in a['cuffs']:p,T,O,B,ra,rb=cuff(a,s,1.15);top.append(p+O*rb)
    for sag in (.6,2.6):q=drape_back(top[0],top[1],sag);chain(q);[drop(q[j],.8) for j in ((45,) if sag<2 else (27,63))]
    a=ax(2)
    for j,s in enumerate(a['cuffs']):
        p,T,O,B,ra,rb=cuff(a,s,2.1-.25*j)
        for g in ((-.8,1.6),(0,2.6),(.8,1.6)) if j==1 else ():
            e=p+T*.9+O*(rb*np.sqrt(max(0,1-g[0]**2*.6))+.12)+B*g[0]*ra*.8;q=hang(e,g[1]);chain(q,.17);drop(q[-1],.75)
    p,T,O,B,ra,rb=cuff(a,float(a['end'])+.1,1.5)
np.savez(A['out']+'_hair.npz',**{**dict(h),'P':P.astype('f4')})
v=np.concatenate(V).astype('f4');f=np.concatenate(F).astype('i4');np.savez(A['out']+'.npz',v=v,f=f);print('jewelry',len(v),'vertices',len(f),'triangles')
OUT=[('',v,f)]+[('_'+k,np.concatenate(V[i:j]).astype('f4'),np.concatenate(F[i:j]).astype('i4')-sum(map(len,V[:i]))) for k,(i,j,_) in PC.items()]
if PC:np.savez(A['out']+'_pieces.npz',names=np.array(list(PC)),frames=np.array([x[2] for x in PC.values()]));[np.savez(A['out']+k+'.npz',v=v,f=f) for k,v,f in OUT[1:]];print('pieces',{k[1:]:len(v) for k,v,_ in OUT[1:]})
if A['glb']:
    import bpy
    for tag,v,f in OUT:
        if 'q' in b:
            from fit import backward
            v=backward(v.astype('f8'),b['q']).astype('f4')
        bpy.ops.wm.read_factory_settings(use_empty=True);me=bpy.data.meshes.new('HairJewelry');me.from_pydata((v*.01).tolist(),[],f.tolist());me.polygons.foreach_set('use_smooth',[True]*len(f))
        m=bpy.data.materials.new('AntiqueGold');m.use_nodes=True;q=m.node_tree.nodes['Principled BSDF'];q.inputs['Base Color'].default_value=(.80,.50,.17,1);q.inputs['Metallic'].default_value=1;q.inputs['Roughness'].default_value=.27;me.materials.append(m)
        o=bpy.data.objects.new('HairJewelry',me);bpy.context.scene.collection.objects.link(o);bpy.ops.export_scene.gltf(filepath=A['out']+tag+'.glb')
