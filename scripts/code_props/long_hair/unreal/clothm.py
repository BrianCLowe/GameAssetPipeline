"""clothm.py TAG...: where the guide points are against the tunic (front-view method + signed distance), and sudden jumps"""
import work
import json,sys
A=sys.argv[1:];sys.argv=sys.argv[:1]
from cover import *
import grav
from scipy.spatial import cKDTree
S=json.load(open('out/coll/shapes.json'));b0=np.array(S['face']['bones']['spine_05']);A0=np.array([[0,-.187797,.982208],[0,.982208,.187797],[-1,0,0]]).T   # axes of spine_05 in the reference pose, columns
F_=d['cf'];V=ue(d['cv']).astype(float);N_=np.zeros_like(V);fn=np.cross(V[F_[:,1]]-V[F_[:,0]],V[F_[:,2]]-V[F_[:,0]])
tc=V[F_].mean(1);mid=V.mean(0)
fn/=np.linalg.norm(fn,axis=1,keepdims=True)+1e-9
# outside layer only: garments have an inner face too. Keep, of triangles within 1 cm that look opposite ways, those pointing away from the body axis
ax=np.c_[np.zeros(len(tc)),np.full(len(tc),np.median(V[:,1])),tc[:,2]];torso=abs(tc[:,0])<16
s_=np.sign(np.median(np.einsum('ij,ij->i',fn,tc-ax)[torso]));o=np.einsum('ij,ij->i',fn*s_,tc-ax)>0;k=cKDTree(tc[o&torso]);fo=(fn*s_)[o&torso];to=tc[o&torso]
def sd(q):
    dd,ix=k.query(q,8);v=q[:,None]-to[ix];h=np.einsum('ijk,ijk->ij',v,fo[ix]);i=np.argmin(np.linalg.norm(v,axis=2)+.3*abs(h)*0,1);r=np.arange(len(q));return h[r,i],dd[:,0]
T2=T[T[:,1]>0];k2=cKDTree(T2[:,[0,2]])
for tag in A:
    for nm,t_ in json.load(open(f'shots/{tag}/report.json'))['trials'].items():
        Fr=t_['frames'];Q,N,G=grav.frames(f'shots/{tag}/{nm}.bin');f=np.r_[0,np.cumsum(N)[:-1]];t=np.array([x[0] for x in Fr]);c=np.array([x[2][:3] for x in Fr]);sp=np.array([x[3][:3] for x in Fr]);SR=np.array([grav.quat(x[3][3:])@A0.T for x in Fr]);print('chest tilt against the reference pose',np.degrees(np.arccos((np.trace(SR[0])-1)/2)).round(1),SR[0].round(2).tolist());print('==',tag,nm,Q.shape,'guides',len(N),'groups',np.unique(G))
        for g in np.unique(G):
            m=np.where(G==g)[0];X=np.stack([Q[:,f[i]:f[i]+N[i]] for i in m],1)
            for lab,a in(('start',t[0]),('hold1',3.8),('hold2',7.5)):
                i=int(np.argmin(abs(t-a)));Y=((X[i]-sp[i])@SR[i]+b0).reshape(-1,3);hc=(c[i]-sp[i])@SR[i]+b0;z=(Y[:,2]>100)&(Y[:,2]<134)&(abs(Y[:,0])<15)
                fr=Y[z&(Y[:,2]>114)&(Y[:,2]<132)&(Y[:,1]>hc[1]+3)];bk=Y[z&(Y[:,1]<hc[1]-3)];o_=[]
                if len(fr)>20:
                    _,j=k2.query(fr[:,[0,2]],6);dep=fr[:,1]-T2[j,1].max(1);h,dn=sd(fr);o_.append('front n%d behind tunic %.0f%% (more than 1 cm %.0f%%) | signed: under %.0f%%, >.5cm under %.0f%%, median %.1f'%(len(fr),100*np.mean(dep<0),100*np.mean(dep<-1),100*np.mean((h<0)&(dn<5)),100*np.mean((h<-.5)&(dn<5)),np.median(h)))
                if len(bk)>20:h,dn=sd(bk);o_.append('back n%d under %.0f%%, >.5 %.0f%%, median %.1f'%(len(bk),100*np.mean((h<0)&(dn<5)),100*np.mean((h<-.5)&(dn<5)),np.median(h)))
                print('  g%d %s'%(g,lab),' || '.join(o_))
            dt=np.diff(t).mean();ac=np.linalg.norm(X[2:]-2*X[1:-1]+X[:-2],axis=-1);tip=ac[:,:,::max(1,ac.shape[2]//20)];w=tip.reshape(len(tip),-1);p=np.percentile(w,99.5,axis=1);j=np.argsort(-w.max(1))[:4]
            print('  g%d jumps per %.3f s: 99.5%% of points, median/max over time %.2f/%.2f cm; worst point %s'%(g,dt,np.median(p),p.max(),[(round(float(t[x+1]),2),round(float(w[x].max()),1)) for x in j]),'still (first 1 s) %.3f'%np.median(p[t[1:-1]<.95]) if (t[1:-1]<.95).any() else '')
