"""lean.py TAG film GROUP [back]: lean of each tenth of the strand, settling, touching"""
import work
import json,grav,sys,numpy as np
ang=lambda v:np.degrees(np.arccos(np.clip(-v[...,2]/np.linalg.norm(v,axis=-1),-1,1)))
def go(tag,nm,g,back=False):
    F=json.load(open(f'shots/{tag}/report.json'))['trials'][nm]['frames'];P,N,G=grav.frames(f'shots/{tag}/{nm}.bin');t=np.array([f[0] for f in F]);f=np.r_[0,np.cumsum(N)[:-1]]
    c=np.array([x[2][:3] for x in F]);m=np.where(G==g)[0];X=np.stack([P[:,f[k]:f[k]+N[k]] for k in m],1);L=np.linalg.norm(np.diff(X[0],axis=1),axis=-1).sum(-1)
    s=X[0,:,-1,1]>c[0,1]+3;s=~s if back else s;s&=L>25;X=X[:,s];L=L[s];J=np.linspace(0,N[0]-1,11).round().astype(int);print(f'{tag} {nm} g{g} n {s.sum()} len',np.percentile(L,[5,50,95]).round(0))
    left=X[0,:,0,0]>c[0,0];T=t.max()
    for lab,a,b in(('start',t[0],t[0]),('hold1',3.4,3.85),('hold2',7.1,7.55)):
        i=(t>=a)&(t<=b);A=ang(np.diff(X[i][:,:,J],axis=2)).mean(0)
        for sl,w in(('L',left),('R',~left)):print('  ',lab,sl,np.median(A[w],0).round(0).astype(int),'last third med/p90',np.percentile(ang((X[i][:,w,-1]-X[i][:,w,-(N[0]//3)])).mean(0),[50,90]).round(0))
    for a in((2,2.6,3.2,5.7,6.3,6.9) if T<10 else (2,3.2,5.2,7.2,9.7,11.2,13.2,14.9)):
        i=(t>=a)&(t<a+.6);print('   t%.1f %.1f'%(a,np.median(ang(X[i][:,:,-1]-X[i][:,:,-(N[0]//3)]).mean(0))),end='')
    print();return X,t,c,left
if __name__=='__main__':go(sys.argv[1],sys.argv[2],int(sys.argv[3]),len(sys.argv)>4)
