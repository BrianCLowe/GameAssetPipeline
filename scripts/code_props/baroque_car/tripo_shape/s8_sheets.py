"""Step 8. Texture for the parts of Tripo's car that stay: real gold where gold belongs, plain paint where Tripo smeared it."""
import numpy as np;from PIL import Image,ImageDraw;from scipy.ndimage import gaussian_filter,binary_dilation
b=np.asarray(Image.open('base.png').convert('RGB')).astype(np.float32)/255;g=np.load('goldmask.npy')[::-1];orm=np.asarray(Image.open('orm.png').convert('RGB')).astype(np.float32)/255;nm=np.asarray(Image.open('normal.png').convert('RGB')).astype(np.float32)
S=np.load('smooth.npz');d=np.load('mesh.npz');T=d['T'];uv=d['uv'].reshape(-1,3,2);V=S['V']*[-1,-1,1]+[2.4,.0098,0];C=V[T].mean(1);x,ay,z=C[:,0],abs(C[:,1]),C[:,2]
nose,tail=x<.35,x>4.3
ok=(nose&((z<.155)|(ay>.80)&(z<.40)|(ay<.50)&(z>.28)&(z<.335)))|((x<.62)&(x>=.2)&(z<.39))|(tail&((z<.50)|(ay<.34)&(z>.82)|(ay<.10)&(z>.66)&(z<.80)))|((x>4)&(z<.38))
bad=(nose|tail|(x>4)|(x<.62))&~ok
def atlas(m):
    im=Image.new('L',(4096,4096));dr=ImageDraw.Draw(im)
    for q in uv[m]*4096:dr.polygon([(p[0],4096-p[1]) for p in q],fill=255,outline=255)
    return np.asarray(im)>0
plain=atlas(((x<.40)&(z>.735))|((x>4.3)&(z>.855)&(ay>.33)));unlit=atlas((nose&((z<.27)|(z>.74)))|(tail&((z<.62)|(z>.85)))|((x>.4)&(x<4.3)))
im=Image.new('L',(4096,4096));dr=ImageDraw.Draw(im)
for q in uv[bad]*4096:dr.polygon([(p[0],4096-p[1]) for p in q],fill=255,outline=255)
bad=np.asarray(im)>0
lin=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);srgb=lambda x:np.where((x:=np.clip(x,0,1))<=.0031308,x*12.92,1.055*x**(1/2.4)-.055)
L=b.max(-1);q=np.clip((L-.12)/.38,0,1);q=q*q*(3-2*q);G=np.array([.085,.040,.014])*(1-q[...,None])+np.array([.62,.37,.145])*q[...,None]
sm=lambda m,k=1.4:np.clip(gaussian_filter(m.astype(np.float32),1.2)*k-.2*(k>1),0,1)[...,None];k=sm(g&~bad)
R_,G_,B_=b[...,0],b[...,1],b[...,2];brown=(R_>.17)&(G_>R_*.42)&(R_>B_*1.15);p=sm(binary_dilation((g|brown)&bad,iterations=3)|plain,1.3);n=gaussian_filter(np.random.default_rng(1).standard_normal(L.shape).astype(np.float32),9);n/=n.std()
P=np.array([.036,.0062,.0066])*(1+.22*n[...,None])
B=lin(b);B=B*(1-p)+P*p;B=B*(1-k)+G*k
for c,(vg,vp) in((1,(.34-.06*q,.27)),(2,(1,.35))):orm[...,c]=(orm[...,c]*(1-p[...,0])+vp*p[...,0])*(1-k[...,0])+vg*k[...,0]
nm=nm*(1-p)+np.array([127.5,127.5,255])*p
s=lambda a,f:Image.fromarray((np.clip(a,0,1)*255+.5).astype('uint8')).save('tripo_'+f+'.png');s(srgb(B),'base');s(orm,'orm');s(nm/255,'normal')
e=np.asarray(Image.open('emit.png').convert('RGB')).copy();e[unlit]=0;Image.fromarray(e).save('tripo_emit.png')

for k in('base','orm','normal','emit'):f=f'tripo_{k}.png';Image.open(f).resize((2048,2048),Image.LANCZOS).save(f)      # only the lip, mirrors and tail pipes still use this sheet
