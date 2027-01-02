"""tina_raw.npz -> character.npz for fit.py (face skin only, winding made outward) plus head measurements"""
import work
import numpy as np
d=np.load('tina/tina_raw.npz')
def keep(v,f):u,i=np.unique(f,return_inverse=True);return v[u],i.reshape(-1,3)
fv,ff=keep(d['face_v'],d['face_f'][d['face_sec']==0]);out=dict(face_v=fv,face_f=ff,body_v=d['body_v'],body_f=d['body_f'],tunic_v=d['tunic_v'],tunic_f=d['tunic_f'])
def vol(v,f):q=v-v.mean(0);return np.einsum('ij,ij->i',q[f[:,0]],np.cross(q[f[:,1]],q[f[:,2]])).sum()/6
for k in('face','body','tunic'):
    s=vol(out[k+'_v'],out[k+'_f']);print(k,'signed volume',round(s),'-> flipped' if s<0 else '')
    if s<0:out[k+'_f']=out[k+'_f'][:,::-1]
np.savez('tina/character.npz',**out)
c=fv[fv[:,2].argmax()];print('crown',c.round(2),'nose tip',fv[(fv[:,2]>150)][fv[fv[:,2]>150][:,1].argmax()].round(2),'back of skull y',fv[fv[:,2]>152][:,1].min().round(2))
for n,s in(('left',1),('right',-1)):
    e=fv[(s*fv[:,0]>6.0)&(fv[:,2]>150)&(fv[:,2]<164)];o=e[(s*e[:,0]).argmax()];print(n,'ear: outermost',o.round(2))
    m=(s*fv[:,0]>s*o[0]-1.2)&(np.abs(fv[:,1]-o[1])<3.5)&(np.abs(fv[:,2]-o[2])<5);e=fv[m];print('   within 1.2 cm of outermost: z',e[:,2].min().round(2),e[:,2].max().round(2),'y',e[:,1].min().round(2),e[:,1].max().round(2),'top',e[e[:,2].argmax()].round(2))
for k in(3,4):
    q=d['face_v'][np.unique(d['face_f'][d['face_sec']==k])];print('eyeball',k,((q.min(0)+q.max(0))/2).round(2))
