"""Write the strands as an Alembic groom that Unreal's Groom importer reads. Usage: export_abc.py hair.npz out.abc [points] [guides] [--bust fitted_bust.npz]"""
import bpy,numpy as np,sys
bust=sys.argv.pop(sys.argv.index('--bust')+1) if '--bust' in sys.argv else None
if bust:sys.argv.remove('--bust')
src,dst=sys.argv[1:3];K=int(sys.argv[3]) if len(sys.argv)>3 else 40;NGD=int(sys.argv[4]) if len(sys.argv)>4 else 1200
h=np.load(src);P=h['P'];W=h['W'];n,k,_=P.shape
t=np.linspace(0,k-1,K);i=np.minimum(t.astype(int),k-2);f=(t-i)[None,:,None].astype('f4')
P=P[:,i]*(1-f)+P[:,i+1]*f;W=W[:,i]*(1-f[...,0])+W[:,i+1]*f[...,0]
L=np.linalg.norm(np.diff(P,axis=1),axis=2).sum(1)
r=np.random.default_rng(0);c=r.choice(np.flatnonzero(L>np.percentile(L,45)),8000,replace=False);root=P[c,0]
D=np.full(len(c),1e9);g=[0]
for _ in range(NGD-1):D=np.minimum(D,((root-root[g[-1]])**2).sum(1));g.append(int(D.argmax()))
g=c[g]
A=np.concatenate([P,P[g]]);AW=np.concatenate([W,W[g]]);N=len(A);gd=np.r_[np.zeros(n,'i4'),np.ones(len(g),'i4')]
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
at('groom_guide','INT','CURVE',gd);at('groom_group_id','INT','CURVE',np.zeros(N,'i4'));at('groom_id','INT','CURVE',np.arange(N,dtype='i4'))
at('groom_root_uv','FLOAT2','CURVE',uv,'vector')
o=bpy.data.objects.new('LongHair',cu);bpy.context.scene.collection.objects.link(o)
bpy.ops.wm.alembic_export(filepath=dst,start=1,end=1,global_scale=1)
print('wrote',dst,n,'strands',len(g),'guides',K,'points; bounds cm',A.min((0,1)).round(1),A.max((0,1)).round(1))
