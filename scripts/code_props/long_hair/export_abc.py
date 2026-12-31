"""Write the strands as an Alembic groom that Unreal's Groom importer reads. Usage: export_abc.py hair.npz out.abc [points] [guides] [--bust fitted_bust.npz] [--parts] [--rope guides] [--only 1]

--parts writes a separate groom group for the bun, each braid, the loose waves and the face strands, so each can have its own physics.
--rope N (with --parts) cuts each braid from its strands at the tie: the combed part joins the bun, and the braid follows N guides
down its middle. Point i of every strand sits beside point i of the guide, so import that group with interpolation distance Index.
--only 0,2 (with --parts) writes just those groups, renumbered from 0 in ascending order, so one braid can be a groom of its own that follows bones."""
import bpy,numpy as np,sys
bust=sys.argv.pop(sys.argv.index('--bust')+1) if '--bust' in sys.argv else None
if bust:sys.argv.remove('--bust')
rope=int(sys.argv.pop(sys.argv.index('--rope')+1)) if '--rope' in sys.argv else 0
if rope:sys.argv.remove('--rope')
only=sorted({int(x) for x in sys.argv.pop(sys.argv.index('--only')+1).split(',')}) if '--only' in sys.argv else None
if only:sys.argv.remove('--only')
parts='--parts' in sys.argv
if parts:sys.argv.remove('--parts')
if (rope or only) and not parts:sys.exit('--rope and --only need --parts')
src,dst=sys.argv[1:3];K=int(sys.argv[3]) if len(sys.argv)>3 else 40;NGD=int(sys.argv[4]) if len(sys.argv)>4 else 1200
h=np.load(src);P=h['P'];W=h['W'];n,k,_=P.shape
t=np.linspace(0,k-1,K);i=np.minimum(t.astype(int),k-2);f=(t-i)[None,:,None].astype('f4')
P=P[:,i]*(1-f)+P[:,i+1]*f;W=W[:,i]*(1-f[...,0])+W[:,i+1]*f[...,0]
L=np.linalg.norm(np.diff(P,axis=1),axis=2).sum(1)
r=np.random.default_rng(0)
# strand label from tied.py -> groom group; fine hairline hairs (-1) go with the hair combed to the bun or braid
PART={'cascade':{-1:0,0:0,1:0,2:1,3:2,4:3,5:4,6:5},'braid':{-1:0,0:0,1:0,2:0,3:1},'updo':{-1:0,0:0,1:0,2:0,3:0,4:1}}
gid=np.array([PART[str(h['style'])][int(x)] for x in h['group']],'i4') if parts else np.zeros(n,'i4')
def cut(P,W,ax,i,K,over=2.5):
    """split strands at the tie: (combed part, braid part), the braid with its points level with K even steps along the axis.
    The braid part starts where the strand has joined the bundle for good."""
    from scipy.spatial import cKDTree
    p,s=h[f'ax{i}_p'],h[f'ax{i}_s'];D,q=cKDTree(p).query(P);q=s[q];off=((D>2.2)|(q<.4))&(np.arange(P.shape[1])<.4*P.shape[1]);first=P.shape[1]-off[:,::-1].argmax(1);q=np.minimum.accumulate(q[:,::-1],1)[:,::-1]+np.arange(q.shape[1])*1e-4   # never runs back up
    u=np.linspace(0,1,K);ix=np.arange(q.shape[1]);out=[]
    for a in range(len(P)):
        e=q[a,-1];t=u*s[-1];k=.85*e;t=np.where(t<k,t,k+(e-k)*(t-k)/(s[-1]-k));b=q[a,min(first[a],P.shape[1]-2)];f=np.interp(np.where(t<2*b,b+t/2,t),q[a],ix);g=np.linspace(0,np.interp(max(over,b+1),q[a],ix),K)
        out.append([np.stack([np.interp(v,ix,c) for c in (*P[a].T,W[a])],1) for v in (g,f)])
    o=np.array(out);return o[:,0],o[:,1]
def spread(c,m):
    """m guides from the longer strands in c, with roots as far apart as possible"""
    c=c[L[c]>=np.percentile(L[c],45)];c=r.choice(c,min(8000,len(c)),replace=False);root=P[c,0];D=np.full(len(c),1e9);g=[0]
    for _ in range(min(m,len(c))-1):D=np.minimum(D,((root-root[g[-1]])**2).sum(1));g.append(int(D.argmax()))
    return c[g]
share=np.bincount(gid)**.5;g=np.concatenate([spread(np.flatnonzero(gid==i),max(48,round(NGD*x/share.sum()))) for i,x in enumerate(share)]) if parts else spread(np.arange(n),NGD)
PG,WG,gg=P[g],W[g],gid[g]
if rope:
    lab=h['group'];X=[]
    for i in np.unique(lab[np.isin(lab,[int(x[2:-2]) for x in h.files if x.startswith('ax') and x.endswith('_p')])]):
        j=PART[str(h['style'])][int(i)]
        if j==0 or np.sum(lab==i)==0 or float(h[f'ax{i}_end'])<0:continue        # only braids that end in a tie hang free
        m=lab==i;top,low=cut(P[m],W[m],h,i,K);P[m]=low[...,:3];W[m]=low[...,3];X.append(top)
        p,s=h[f'ax{i}_p'],h[f'ax{i}_s'];t=np.linspace(0,s[-1],K);f=lambda k:np.stack([np.interp(t,s,h[f'ax{i}_{k}'][:,c]) for c in range(3)],1);w=0 if rope==1 else .5
        c=np.array([f('p')+w*(np.cos(v)*f('B')+np.sin(v)*f('O')) for v in np.arange(rope)*2*np.pi/rope],'f4');b=gg==j
        PG=np.r_[PG[~b],c];WG=np.r_[WG[~b],np.full(c.shape[:2],.008,'f4')];gg=np.r_[gg[~b],np.full(rope,j,'i4')]
    if not X:sys.exit(f"--rope: the {h['style']} style has no braid that ends in a tie and hangs free; so far only cascade does")
    X=np.concatenate(X);P=np.r_[P,X[...,:3]].astype('f4');W=np.r_[W,X[...,3]].astype('f4');gid=np.r_[gid,np.zeros(len(X),'i4')];n=len(P)
if only:k,q=np.isin(gid,only),np.isin(gg,only);P,W,gid=P[k],W[k],np.searchsorted(only,gid[k]).astype('i4');PG,WG,gg=PG[q],WG[q],np.searchsorted(only,gg[q]).astype('i4');n=len(P)
A=np.concatenate([P,PG]);AW=np.concatenate([W,WG]);N=len(A);gd=np.r_[np.zeros(n,'i4'),np.ones(len(PG),'i4')]
az=np.arctan2(A[:,0,0],-(A[:,0,1]+4.5))/(2*np.pi)+.5;uv=np.stack([az,np.clip(-A[:,0,2]/20,0,1)],1).astype('f4')
if bust and 'q' in (b:=np.load(bust)):
    from fit import backward
    A=backward(A.reshape(-1,3).astype('f8'),b['q']).reshape(A.shape)   # back onto the character
bpy.ops.wm.read_factory_settings(use_empty=True)
cu=bpy.data.hair_curves.new('LongHair');cu.add_curves([K]*N);cu.set_types(type='POLY')   # straight segments: Unreal's importer rejects smooth curves without knots
cu.attributes['position'].data.foreach_set('vector',A.astype('f4').ravel())
def at(nm,ty,dom,v,key='value'):
    a=cu.attributes.get(nm) or cu.attributes.new(nm,ty,dom);a.data.foreach_set(key,v.ravel())
at('radius','FLOAT','POINT',(AW/2).astype('f4'));at('groom_width','FLOAT','POINT',AW.astype('f4'))
at('groom_guide','INT','CURVE',gd);at('groom_group_id','INT','CURVE',np.r_[gid,gg]);at('groom_id','INT','CURVE',np.arange(N,dtype='i4'))
at('groom_root_uv','FLOAT2','CURVE',uv,'vector')
o=bpy.data.objects.new('LongHair',cu);bpy.context.scene.collection.objects.link(o)
bpy.ops.wm.alembic_export(filepath=dst,start=1,end=1,global_scale=1)
if parts:print('groups: strands',np.bincount(gid),'guides',np.bincount(gg))
print('wrote',dst,n,'strands',len(PG),'guides',K,'points; bounds cm',A.min((0,1)).round(1),A.max((0,1)).round(1))
