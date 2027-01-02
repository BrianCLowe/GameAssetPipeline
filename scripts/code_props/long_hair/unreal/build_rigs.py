"""build_rigs.py 2|3|4: bone chain for one braid (2 over the shoulder, 3 and 4 at the back): a skinned tube (never shown) whose weights the hair copies. Each cuff sits on the stiff middle of one bone."""
import work
import bpy,numpy as np,json,sys
from mathutils import Vector
from fit import backward
I=int(sys.argv[1]);g='out/gold4/';h=np.load(g+'tina.npz');q=np.load('out/tina_bust.npz')['q'];s,p,T,O,B=[h[f'ax{I}_{k}'] for k in('s','p','T','O','B')];bw=lambda P:backward(np.asarray(P,'f8').reshape(-1,3),q).reshape(np.shape(P))
f=lambda a,x:np.stack([np.interp(x,s,a[:,i]) for i in range(3)],-1)
P=h['P'][h['group']==I];from scipy.spatial import cKDTree
D,k=cKDTree(p).query(P);S=s[k];on=(D<2.6);tip=P[:,-1];over=((tip-p[-1])@T[-1]);print('axis length',s[-1].round(1),'tips past it',np.percentile(over,[5,50,95]).round(1))
cuffs=[*h[f'ax{I}_cuffs'],float(h[f'ax{I}_end'])+.1];M=len(cuffs)-1;HL={2:.8,3:.675,4:.6}[I];half=[HL+.05]*M+[.6];E=HL+.55
J=[0,3.];kind=['root']
def fill(a,b):
    n=max(1,round((b-a)/2.7));[(J.append(x),kind.append('')) for x in np.linspace(a,b,n+1)[1:]]
for i,c in enumerate(cuffs):
    a,b=c-E,min(c+E,s[-1]+4);fill(J[-1],a);J.append(b);kind.append(f'cuff{i}' if i<M else 'end')
if s[-1]-J[-1]>1:fill(J[-1],s[-1]+1)
J=np.array(J);n=len(J)-1;names=['rb_root']+[f'rb_{i:02d}' for i in range(1,n)];print(n,'bones',J.round(1),kind)
# blend zone each side of a joint: narrow beside a cuff so the cuff's own hair stays with its bone
def zone(i):
    L=J[i+1]-J[i];return next((L/2-half[m] for m in range(M+1) if kind[i]==(f'cuff{m}' if m<M else 'end')),L/2) 
def weights(x):
    w=np.zeros((len(x),n));i=np.clip(np.searchsorted(J,x,'right')-1,0,n-1);w[np.arange(len(x)),i]=1
    for j in range(1,n):
        a,b=zone(j-1),zone(j);m=(x>J[j]-a)&(x<J[j]+b);t=np.clip((x[m]-J[j]+a)/(a+b),0,1);t=t*t*(3-2*t);w[m]=0;w[m,j-1]=1-t;w[m,j]=t
    return w
def rad(x):
    m=on&(np.abs(S-x)<.7);v=P[m]-f(p,S[m]);return np.percentile(np.hypot((v*f(B,S[m])).sum(-1),(v*f(O,S[m])).sum(-1)),88)
R=np.array([rad(min(x,s[-1]-.5)) for x in (J[:-1]+J[1:])/2]);print('radius per bone',R.round(2))
ext=lambda x:f(p,x)+np.maximum(x-s[-1],0)[:,None]*T[-1]
xs=np.arange(0,J[-1]+.01,.25);th=np.linspace(0,2*np.pi,12,endpoint=False);c=ext(xs);V=c[:,None]+1.2*(np.cos(th)[None,:,None]*f(B,xs)[:,None]+np.sin(th)[None,:,None]*f(O,xs)[:,None]);m=len(xs)
V=bw(V.reshape(-1,3));i,j=np.meshgrid(np.arange(m-1),np.arange(12),indexing='ij');k=(j+1)%12;F=np.stack([i*12+j,i*12+k,(i+1)*12+k,(i+1)*12+j],-1).reshape(-1,4)
Jw=bw(ext(J));W=np.repeat(weights(xs),12,0)
fr=np.load(g+f'b{I}_pieces.npz');fn=list(fr['names']);FR=fr['frames'];ch=FR[fn.index('chain')];v=np.load(g+f'b{I}_chain.npz')['v'];cw=bw(np.stack([ch[0],v[v[:,2].argmin()]]))
bpy.ops.wm.read_factory_settings(use_empty=True);ar=bpy.data.armatures.new('RopeRig');A=bpy.data.objects.new('RopeRig',ar);bpy.context.scene.collection.objects.link(A);bpy.context.view_layer.objects.active=A;bpy.ops.object.mode_set(mode='EDIT')
ref=Vector(bw(p[:1]+O[:1])[0]-bw(p[:1])[0])
for i,nm in enumerate(names+['rb_chain']):
    e=ar.edit_bones.new(nm);a,b=(Jw[i],Jw[i+1]) if i<n else cw;e.head,e.tail=Vector(a*.01),Vector(b*.01);e.align_roll(ref)
    e.parent=ar.edit_bones[names[i-1]] if 0<i<n else (ar.edit_bones[names[kind.index('cuff0')]] if i==n else None)
bpy.ops.object.mode_set(mode='OBJECT')
tri=len(V);V=np.r_[V,cw,cw[:1]+[.3,0,0]];F=[*map(tuple,F.tolist()),(tri,tri+1,tri+2)]
me=bpy.data.meshes.new('RopeRig');me.from_pydata((V*.01).tolist(),[],F);o=bpy.data.objects.new('RopeRigMesh',me);bpy.context.scene.collection.objects.link(o);o.parent=A
for i,nm in enumerate(names):
    vg=o.vertex_groups.new(name=nm)
    for w in np.unique(W[:,i][W[:,i]>1e-4]):vg.add(np.flatnonzero(W[:,i]==w).tolist(),float(w),'REPLACE')
o.vertex_groups.new(name='rb_chain').add([tri,tri+1,tri+2],1.,'REPLACE');o.modifiers.new('a','ARMATURE').object=A
bpy.ops.export_scene.gltf(filepath=g+f'rig{I}.glb',export_skins=True,export_animations=False,export_def_bones=False)
U=np.array([1,-1,1.])
json.dump(dict(names=names,kind=kind,J=J.tolist(),radius=R.tolist(),joints=(Jw*U).tolist(),chain=(cw*U).tolist(),cuff_half=half,bone={**{k:names[kind.index(k)] for k in [*(f'cuff{x}' for x in range(M)),'end']},'chain':'rb_chain'}),open(g+f'rig{I}.json','w'),allow_nan=False)
