"""Prepare any character for the styles, by lining its head up with the stand-in head they were written on.

fit.py stand_in_bust.npz character.npz out_bust.npz
character.npz holds face_v, face_f, body_v, body_f and optionally tunic_v, tunic_f: cm, Unreal component space (Z up, face along +Y).
Then run groom.py and tied.py with bust=out_bust.npz, and export_abc.py with --bust out_bust.npz: it puts the strands back
on the character, so the groom lines up when imported with rotation (90, 0, 0) and scale (1, -1, 1)."""
import sys
import igl,numpy as np
from scipy.optimize import least_squares
from head import hairline
def forward(p,q):
    """character space (Y already flipped) to stand-in space: small nod, stretch per axis, shift"""
    c,s=np.cos(q[6]),np.sin(q[6]);R=np.array([[1,0,0],[0,c,-s],[0,s,c]]);return (p-q[7:10])@R.T*np.exp(q[:3])+q[3:6]
def backward(p,q):
    c,s=np.cos(q[6]),np.sin(q[6]);R=np.array([[1,0,0],[0,c,-s],[0,s,c]]);return ((p-q[3:6])/np.exp(q[:3]))@R+q[7:10]
def main():
    ref=np.load(sys.argv[1]);ch=np.load(sys.argv[2]);flip=np.array([1,-1,1.])
    get=lambda n:(ch[n+'_v'].astype('f8')*flip,ch[n+'_f'].astype('i8')[:,::-1]) if n+'_v' in ch else (np.zeros((0,3)),np.zeros((0,3),'i8'))
    fv,ff=get('face');bv,bf=get('body');cv,cf=get('tunic')
    crown=fv[fv[:,2].argmax()];top=fv[fv[:,2]>crown[2]-20];mid=np.array([0,(top[:,1].min()+top[:,1].max())/2,crown[2]])
    rv=ref['bv'];rtop=rv[rv[:,2]>-20];rmid=np.array([0,(rtop[:,1].min()+rtop[:,1].max())/2,0.])
    src=rv[(rv[:,2]>-17)];skull=src[:,2]>hairline(src);w=np.where(skull,1.,.35)
    dist=lambda q:np.sqrt(np.maximum(igl.point_mesh_squared_distance(backward(src,np.r_[q,mid]),fv,ff)[0],0))
    fit=least_squares(lambda q:np.r_[w*dist(q),6*q[:3],3*q[6:7]*4],np.r_[0,0,0,rmid,0],loss='soft_l1',x_scale=np.r_[.05,.05,.05,1,1,1,.05],diff_step=1e-3)
    q=np.r_[fit.x,mid];e=dist(fit.x)
    print('stretch x,y,z',np.exp(-q[:3]).round(3),'nod',np.degrees(q[6]).round(1),'deg; scalp gap median',np.median(e[skull]).round(2),'95%',np.percentile(e[skull],95).round(2),'cm')
    v=[forward(x,q) for x in (fv,bv,cv)]
    low=lambda v,f:f[v[f][:,:,2].min(1)>-66] if len(f) else f
    ff,bf,cf=low(v[0],ff),low(v[1],bf),low(v[2],cf)
    np.savez(sys.argv[3],bv=np.r_[v[0],v[1]],bf=np.r_[ff,bf+len(fv)],ev=np.zeros((0,3)),ef=np.zeros((0,3),'i8'),cv=v[2],cf=cf,q=q)
if __name__=='__main__':main()
