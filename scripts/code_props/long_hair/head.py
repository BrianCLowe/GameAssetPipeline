"""Shared by every style: the head as a distance field, the hairline, and evenly scattered roots."""
import igl,numba as nb,numpy as np
H=.45;lo=np.array([-25,-25,-64.]);dim=np.array([112,92,156])
def field(d):
    """signed distance to head, body and tunic, in cm"""
    g=np.stack(np.meshgrid(*[lo[i]+H*np.arange(dim[i]) for i in range(3)],indexing='ij'),-1).reshape(-1,3)
    S=igl.signed_distance(g,d['bv'].astype('f8'),d['bf'].astype('i8'),sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
    if not len(d['cf']):return S.reshape(dim)
    C=igl.signed_distance(g,d['cv'].astype('f8'),d['cf'].astype('i8'),sign_type=igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]-.18
    return np.minimum(S,C).reshape(dim)
@nb.njit(cache=True,fastmath=True)
def sd(S,x,y,z):
    u=(x-lo_[0])/H_;v=(y-lo_[1])/H_;w=(z-lo_[2])/H_
    u=min(max(u,0.),S.shape[0]-1.001);v=min(max(v,0.),S.shape[1]-1.001);w=min(max(w,0.),S.shape[2]-1.001)
    i=int(u);j=int(v);k=int(w);u-=i;v-=j;w-=k
    a=(S[i,j,k]*(1-w)+S[i,j,k+1]*w)*(1-v)+(S[i,j+1,k]*(1-w)+S[i,j+1,k+1]*w)*v
    b=(S[i+1,j,k]*(1-w)+S[i+1,j,k+1]*w)*(1-v)+(S[i+1,j+1,k]*(1-w)+S[i+1,j+1,k+1]*w)*v
    return a*(1-u)+b*u
lo_=(float(lo[0]),float(lo[1]),float(lo[2]));H_=H
@nb.njit(cache=True,fastmath=True)
def grad(S,x,y,z):
    e=.4;a=sd(S,x+e,y,z)-sd(S,x-e,y,z);b=sd(S,x,y+e,z)-sd(S,x,y-e,z);c=sd(S,x,y,z+e)-sd(S,x,y,z-e)
    q=1/(np.sqrt(a*a+b*b+c*c)+1e-9);return a*q,b*q,c*q
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def hairline(p):
    """height of the hairline at this azimuth (0 = front, 180 = back)"""
    az=np.degrees(np.arctan2(np.abs(p[:,0]),-(p[:,1]+4.5)))
    w=.10*np.sin(p[:,0]*2.1)+.10*np.sin(p[:,0]*5.3+1)
    return np.interp(az,[0,12,28,40,52,62,70,80,92,104,116,130,150,180],[-3.4,-3.4,-3.5,-4.4,-5.7,-7.2,-9.6,-10.6,-8.0,-8.2,-12.5,-15.6,-17.3,-17.6])+w*(az<75)
PART=lambda y:1.5+.12*np.sin(y*2.3)+.10*np.sin(y*5.1+.7)       # x of the parting, slightly off centre
def scalp(d,n,seed,close=False):
    """roots inside the hairline; close=True adds the short hair right above the ears and a softer nape, for tied-up styles"""
    r=np.random.default_rng(seed);v,f=d['bv'],d['bf'];c=v[f].mean(1);f=f[(c[:,2]>-19)&(c[:,1]>-15)]
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]];ar=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    i=r.choice(len(f),n*6,p=ar/ar.sum());u=np.sqrt(r.random((n*6,1)));w=r.random((n*6,1))
    p=a[i]*(1-u)+b[i]*u*(1-w)+c[i]*u*w
    m=p[:,2]-hairline(p)
    if close:
        az=np.degrees(np.arctan2(np.abs(p[:,0]),-(p[:,1]+4.5)))
        m+=1.3*np.exp(-((az-96)/16)**2)+(az>125)*(.45*np.sin(p[:,0]*3.1)+.3*np.sin(p[:,0]*7.7+2)+.4)
    ear=(np.abs(p[:,0])>6.9)&(p[:,1]>-6.2)&(p[:,1]<-.6)&(p[:,2]<(-9.1 if close else -8))&(p[:,2]>-15)
    keep=(m>0)&~ear&(r.random(len(p))<(.08+.92*ss(0,1.6,m) if close else .06+.94*ss(0,1.5,m)))
    return p[keep][:n],m[keep][:n]
def babies(d,n,seed,K,S,close=False):
    """fine short hairs along the hairline, so it fades instead of ending in an edge; returns strands and widths"""
    r=np.random.default_rng(seed);p,m=scalp(d,n*14,seed,close);k=np.flatnonzero(m<1.1*r.random(len(p))+.15)[:n];p=p[k];n=len(p)
    az=np.degrees(np.arctan2(np.abs(p[:,0]),-(p[:,1]+4.5)));sg=np.sign(p[:,0]-1.5);f=1-ss(50,80,az)
    # front hairs lie back and to the side; the nape's hang down
    D=np.stack([sg*(.9*f+.1),.75*f+.25*(1-f),-.35*f-1.*(1-f)],1)+r.normal(0,.28,(n,3));L=r.uniform(1.2,4.2,n);out=np.empty((n,K,3));grow_short(p,D,L,S,out)
    c=np.random.default_rng(seed+1).normal(0,1,(n,2,3));t=np.linspace(0,1,K)[None,:,None];out+=(c[:,:1]*t**2*.35+c[:,1:]*np.sin(t*5)*t*.12)
    return out,np.repeat((.0055*(1-.6*np.linspace(0,1,K)**2))[None],n,0)
@nb.njit(cache=True)
def grow_short(p,D,L,S,out):
    K=out.shape[1]
    for a in range(len(p)):
        x,y,z=p[a];h=L[a]/(K-1);dx,dy,dz=D[a]
        for i in range(K):
            out[a,i,0]=x;out[a,i,1]=y;out[a,i,2]=z
            nx,ny,nz=grad(S,x,y,z);q=dx*nx+dy*ny+dz*nz-.12;ux=dx-q*nx;uy=dy-q*ny;uz=dz-q*nz;q=h/(np.sqrt(ux*ux+uy*uy+uz*uz)+1e-6)
            x+=ux*q;y+=uy*q;z+=uz*q
            e=.05-sd(S,x,y,z)
            if e>0:
                nx,ny,nz=grad(S,x,y,z);x+=nx*e;y+=ny*e;z+=nz*e
