"""The collision shapes and the tunic in Unreal space (cm), for clothm.py. Needs out/coll/shapes.json from ue_colliders.py and out/tina_bust.npz."""
import work
import numpy as np,json
R=json.load(open('out/coll/shapes.json'))
KEEP=[l for l in '''spine_03 spine_04 spine_05 clavicle_l clavicle_r upperarm_l upperarm_r pp_LeftBreast pp_RightBreast pp_muscle_DeltoidL pp_muscle_DeltoidR pp_UnderarmTricepL pp_UnderarmTricepR pp_muscle_LatissimusL pp_muscle_LatissimusR pp_muscle_SerratusL pp_muscle_SerratusR'''.split()]
def caps(n,keep=None,extra={}):
    o=[]
    for s in R[n]['shapes']:
        if s['enabled'].find('PHYSICS')<0 or (keep and s['bone'] not in keep):continue
        c=np.array(s['center']);a=np.array(s['axes'][2])*s.get('len',0)/2 if s['kind']=='sphyl' else np.zeros(3);o.append((c-a,c+a,s['r']+extra.get(s['bone'],0)))
    return o
def dist(P,C):
    D=np.full(len(P),1e9)
    for a,b,r in C:
        d=b-a;t=np.clip(((P-a)@d)/max(d@d,1e-9),0,1)[:,None];D=np.minimum(D,np.linalg.norm(P-(a+t*d),axis=1)-r)
    return D
from fit import backward
d=np.load('out/tina_bust.npz')
def ue(P):
    s=P.shape;return backward(P.reshape(-1,3).astype('f8'),d['q']).reshape(s)*np.array([1,-1,1.])
T=ue(d['cv']);B=ue(d['bv'][np.unique(d['bf'])])
