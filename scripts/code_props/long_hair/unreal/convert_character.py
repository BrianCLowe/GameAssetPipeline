"""tina/*.glb -> tina/tina_raw.npz : cm, Unreal component space (x left/right, y front/back, z up), welded."""
import work
import numpy as np,json,struct
from scipy.spatial import cKDTree
T="tina/";D={0:'u1',5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'};NC=dict(SCALAR=1,VEC2=2,VEC3=3,VEC4=4,MAT4=16)
def glb(p):
    b=open(p,'rb').read();n=struct.unpack('<I',b[12:16])[0];return json.loads(b[20:20+n]),b[20+n+8:]
def acc(j,b,i):
    a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];t=np.dtype(D[a['componentType']]);c=NC[a['type']];o=v.get('byteOffset',0)+a.get('byteOffset',0);st=v.get('byteStride',t.itemsize*c)
    if st==t.itemsize*c:return np.frombuffer(b,t,a['count']*c,o).reshape(-1,c)
    return np.stack([np.frombuffer(b,t,c,o+k*st) for k in range(a['count'])])
UE=lambda p:p[:,[0,2,1]].astype('f8')*100
E=json.load(open(T+'export.json'));out={};bones={}
for k in('face','body','tunic'):
    j,b=glb(T+k+'.glb');V=[];F=[];S=[];o=0
    for m in j['meshes']:
        for pr in m['primitives']:
            v=UE(acc(j,b,pr['attributes']['POSITION']));f=acc(j,b,pr['indices']).reshape(-1,3).astype('i8');V.append(v);F.append(f+o);o+=len(v)
            nm=j['materials'][pr['material']].get('name','?') if 'material' in pr else '?';S.append((nm,np.full(len(f),len(S))))
            print(k,'section',len(S)-1,nm,len(v),'v',len(f),'t',v.min(0).round(1),v.max(0).round(1))
    V=np.concatenate(V);F=np.concatenate(F);s=np.concatenate([x[1] for x in S])
    q,ix,inv=np.unique(np.round(V,4),axis=0,return_index=True,return_inverse=True);W=V[ix];f=inv.reshape(-1)[F];g=(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2]);f=f[g];s=s[g]
    out|={k+'_v':W,k+'_f':f,k+'_sec':s,k+'_secnames':np.array([x[0] for x in S])}
    print(k,'raw',len(V),'welded',len(W),'tris',len(f),'box',W.min(0).round(2),W.max(0).round(2),'| Unreal box',np.round(E[k].get('ue_min',[0]),2),np.round(E[k].get('ue_max',[0]),2))
    for sk in j.get('skins',[]):
        M=acc(j,b,sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
        for n,m in zip(sk['joints'],M):
            nm=j['nodes'][n].get('name')
            if nm in('head','neck_01','neck_02','spine_05','clavicle_l','clavicle_r','FACIAL_L_Eye','FACIAL_R_Eye'):bones.setdefault(k,{})[nm]=(np.linalg.inv(m)[:3,3][[0,2,1]]*100).round(3).tolist()
np.savez(T+'tina_raw.npz',**out);print('bones',json.dumps(bones))
fv,bv,tv=out['face_v'],out['body_v'],out['tunic_v']
d=cKDTree(bv).query(fv[fv[:,2]<fv[:,2].min()+1])[0];print('face lower rim to nearest body vertex: median %.3f max %.3f cm'%(np.median(d),d.max()))
near=bv[(bv[:,2]>tv[:,2].min())&(bv[:,2]<tv[:,2].max())];d=cKDTree(bv).query(tv)[0];print('tunic to nearest body vertex: median %.2f p95 %.2f'%(np.median(d),np.percentile(d,95)))
