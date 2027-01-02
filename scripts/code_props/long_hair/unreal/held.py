"""held.py TAG...: the ties and buns Physics Director found in the hairdo, and which of them are near enough to the scalp to hold hair"""
import work
import json,re,sys,numpy as np
def ties(t):
    s=json.load(open(f'shots/{t}/report.json'))['reach'];v=lambda m:np.array([float(x) for x in re.findall(r'=(-?[\d.]+)',m)])
    sc=v(re.search(r'ScalpCentre=\(([^)]*)\)',s)[1]);r=float(re.search(r'MedianScalpRadiusCm=([\d.]+)',s)[1]);o=[]
    for m in re.finditer(r'\(Centre=\(([^)]*)\),RadiusCm=([\d.]+),MemberRadiusCm=([\d.]+),(bBun=False)?',s):
        c=v(m[1]);o.append((c,float(m[3]),not m[4],np.linalg.norm(c-sc)<r+8,round(float(np.linalg.norm(c-sc)),1)))
    return o
if __name__=='__main__':
    for t in sys.argv[1:]:
        T=ties(t);print(t,[(x[0].round(1).tolist(),round(x[1],1),'bun' if x[2] else 'tie','used' if x[3] else 'too far from scalp',x[4]) for x in T])
