"""Step 6. Straight-on maps of Tripo's nose and tail: depth, colour, gold."""
import bpy,numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
from PIL import Image,ImageDraw
S=np.load('smooth.npz');d=np.load('mesh.npz');T=d['T'];uv=d['uv'].reshape(-1,3,2);V=S['V']*[-1,-1,1]+[2.4,.0098,0];body=~S['wheel']&~S['cut'];gold=np.load('goldmask.npy')
b=np.asarray(Image.open('base.png').convert('RGB'))[::-1];F=T[body];U=uv[body];bv=BVHTree.FromPolygons(V.tolist(),F.tolist());st=.003
ys=np.arange(-1.08,1.08,st);zs=np.arange(.03,1.15,st)
for n,s in(('nose',1),('tail',-1)):
    D=np.full((len(ys),len(zs)),np.nan);C=np.zeros((len(ys),len(zs),3));M=np.zeros((len(ys),len(zs)),bool)
    for i,y in enumerate(ys):
        for j,z in enumerate(zs):
            p,nn,k,_=bv.ray_cast(Vector((2.4-s*3.5,y,z)),Vector((s,0,0)))
            if p is None or (p[0]-2.4)*s>-1.2 and z<.85:continue
            q=V[F[k]];e1,e2,e=q[1]-q[0],q[2]-q[0],np.array(p)-q[0];A=np.array([[e1@e1,e1@e2],[e1@e2,e2@e2]]);w=np.linalg.lstsq(A,[e1@e,e2@e],rcond=None)[0];t=U[k][0]*(1-w.sum())+U[k][1]*w[0]+U[k][2]*w[1];tx=(t*4096).astype(int).clip(0,4095);D[i,j]=p[0];C[i,j]=b[tx[1],tx[0]];M[i,j]=gold[tx[1],tx[0]]
    np.savez(f'end_{n}.npz',D=D,M=M,ys=ys,zs=zs);g=np.nan_to_num(np.gradient(D,axis=0)*.5+np.gradient(D,axis=1)*.5)/st;sh=(.6+.5*g*(1 if s>0 else -1)).clip(.1,1.2)[...,None];im=(np.minimum(C*1.6+25,255)*sh).clip(0,255).astype('uint8').transpose(1,0,2)[::-1]
    im=Image.fromarray(im).resize((1440*1,int(1440*im.shape[0]/im.shape[1])));dr=ImageDraw.Draw(im);k=1440/(len(ys)*st)
    for y in np.arange(-1,1.01,.1):dr.line([((y+1.08)*k,0),((y+1.08)*k,im.height)],fill=(90,90,90));dr.text(((y+1.08)*k+2,2),f'{y:.1f}',fill='white')
    for z in np.arange(.1,1.15,.1):dr.line([(0,im.height-(z-.03)*k),(1440,im.height-(z-.03)*k)],fill=(90,90,90));dr.text((2,im.height-(z-.03)*k),f'{z:.1f}',fill='white')
    im.save(f'end_{n}.png');print(n,np.nanmin(D),np.nanmax(D))
