"""Step 3. Which texels are gold, so that the body can be measured on the paint alone."""
import numpy as np,time
from PIL import Image
from scipy.ndimage import gaussian_filter,binary_dilation
t0=time.time();log=lambda *a:print('CL',round(time.time()-t0,1),*a,flush=True)

b=np.asarray(Image.open('base.png').convert('RGB'))[::-1].astype(np.float32);R,G,B=b[...,0],b[...,1],b[...,2];L=b.max(-1)
gold=((R>100)&(G>R*.45)&(R>B*1.3));dk=(R>40)&(G>R*.50)&(R>B*1.2);den=gaussian_filter(dk.astype(np.float32),5);gold|=dk&(den>.35);gold=gaussian_filter(gold.astype(np.float32),2)>.35
emi=np.asarray(Image.open('emit.png').convert('L'))[::-1]>25
gold&=~binary_dilation(emi,iterations=6)
np.save('goldmask.npy',gold);log('gold texels',gold.mean())
