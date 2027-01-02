"""grav.py TAG '[["front",[2],true],["back",[1],false]]': how far the hair goes round with the head, 1 = with it, 0 = hangs still.
Each entry: label, groom groups, true for strands in front of the head. Also the reader for film.bin, used by the other scripts."""
import work
import json,sys,numpy as np
def quat(q):
    x,y,z,w=q;return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def frames(f):
    b=open(f,'rb').read();o=0;P=[];G=None
    while o<len(b):
        n,c=np.frombuffer(b,'i4',2,o);o+=8;k=np.frombuffer(b,'i4',c,o);o+=4*c;P.append(np.frombuffer(b,'f4',3*n,o).reshape(-1,3).astype(float));o+=12*n;G=k
    return np.array(P),G&0xffff,G>>16
def unwrap(a):return np.degrees(np.unwrap(a,axis=0))
def main(tag,groups,only=None):
    R=json.load(open(f'shots/{tag}/report.json'));ref=None
    for nm,T in R['trials'].items():
        if only and not any(nm.startswith(o) for o in only):continue
        P,N,Gr=frames(f'shots/{tag}/{nm}.bin');F=T['frames'];t=np.array([f[0] for f in F]);H=[(np.array(f[2][:3]),quat(f[2][3:])) for f in F]
        first=np.r_[0,np.cumsum(N)[:-1]];last=first+N-1
        # head yaw from any head axis that is not vertical
        ax=min(range(3),key=lambda a:abs(H[0][1][2,a]));yaw=np.degrees(np.unwrap([np.arctan2(h[1][1,ax],h[1][0,ax]) for h in H]));yaw-=yaw[0]
        up=max(range(3),key=lambda a:abs(H[0][1][2,a]));tilt=[np.degrees(np.arccos(min(1,abs(h[1][2,up])))) for h in H]
        c=np.array([h[0][:2] for h in H]);root=P[:,first];tip=P[:,last]
        if ref is None:
            p0=P[0];r0,t0=p0[first],p0[last];L=np.array([np.linalg.norm(np.diff(p0[a:b+1],axis=0),axis=1).sum() for a,b in zip(first,last)])
            ref={}
            for lab,gs,fr in groups:
                m=np.isin(Gr,gs)&(t0[:,1]-c[0,1]>3 if fr else t0[:,1]-c[0,1]<-3)&(L>25)&(t0[:,2]<r0[:,2]-15)
                ref[lab]=np.where(m)[0]
            # material points: the point of each strand that starts nearest each height
        i1=(t>2.6)&(t<3.85);i2=(t>6.3)&(t<7.55)                      # settled part of each hold
        mv=(t>1)&(t<7.6)
        line=[]
        for lab,ii in ref.items():
            if not len(ii):line.append((lab,0));continue
            out=[]
            for hn,z in (("collarbone",126),("chest",113),("tip",None)):
                idx=[]
                for k in ii:
                    s=ref_z(P,first[k],last[k])
                    j=last[k] if z is None else first[k]+int(np.argmin(abs(s-z)))
                    if z is None or abs(s-z).min()<2:idx.append(j)
                if len(idx)<3:out.append((hn,len(idx)));continue
                Q=P[:,idx];a=unwrap(np.arctan2(Q[...,1]-c[:,None,1],Q[...,0]-c[:,None,0]));a=a-a[0]
                fo=[np.median(a[i].mean(0))/yaw[i].mean() if abs(yaw[i].mean())>5 else 0 for i in (i1,i2)]
                dyn=np.median((a[mv]*yaw[mv,None]).sum(0)/max((yaw[mv]**2).sum(),1e-9))
                dz=[np.median((Q[i]-Q[0])[...,2].mean(0)) for i in (i1,i2)];mz=np.median((Q[mv]-Q[0])[...,2].max(0))
                lat=np.median(np.linalg.norm((Q-Q[0])[...,:2],axis=-1)[mv].max(0))
                out.append((hn,len(idx),'follow hold %.2f %.2f moving %.2f'%(*fo,dyn),'up %.1f %.1f max %.1f'%(*dz,mz),'sideways %.1f'%lat))
            d=[]
            for k in ii:
                n=max(2,(last[k]-first[k])//3);v=P[:,last[k]]-P[:,last[k]-n];d.append(np.degrees(np.arccos(np.clip(-v[:,2]/np.linalg.norm(v,axis=1),-1,1))))
            d=np.array(d).T;line.append((lab,len(ii),out,'from plumb start %.0f held %.0f %.0f (p90 %.0f)'%(np.median(d[0]),np.median(d[i1].mean(0)),np.median(d[i2].mean(0)),np.percentile(d[i1].mean(0),90))))
        lo=np.array([(root[i]-H[i][0])@H[i][1] for i in range(len(t))]);det=np.linalg.norm(lo-lo[0],axis=-1)
        print(f"\n{nm}  yaw {yaw.min():.0f}..{yaw.max():.0f} tilt {max(tilt)-tilt[0]:.0f}  roots off scalp max {det.max():.2f} cm  bone {F[0][4]}")
        for l in line:
            print('  ',l[0],l[1]);[print('      ',*o) for o in (l[2] if len(l)>2 else [])];print('      ',l[3] if len(l)>3 else '')
def ref_z(P,a,b):return P[0,a:b+1,2]
if __name__=='__main__':
    R=json.load(open(f'shots/{sys.argv[1]}/report.json'))
    main(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3].split(',') if len(sys.argv)>3 else None)
