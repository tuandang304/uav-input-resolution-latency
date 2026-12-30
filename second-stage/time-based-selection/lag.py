import numpy as np,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
N=Path(__file__).parent; CLASSES=10; limits=np.linspace(.5,.95,10,dtype=np.float32); grid=np.linspace(0,1,101)
exec((N/"scorer_body.py").read_text())
IN=["s768","640","s896","768","s960","s1024","896","s1152"]; STRIDE=5; LAGS=(0,1,2,3,5)
def job(p):
    items={l:[] for l in LAGS}
    for f in sorted((N/"early").glob("boxes*.npz")):
        q=f.stem.split("-")[2]; z=np.load(f); n=z[p+"_n"]; o=np.r_[0,n.cumsum()]; b,c,k=z[p]/16.,z[p+"_conf"],z[p+"_cls"]
        a=np.loadtxt(N/"early"/f"{q}.txt",delimiter=",",dtype=int); 
        for i in range(5,len(n),STRIDE):
            r=a[a[:,0]==i+1]; g=dict(boxes=[[*v[2:6],v[7]] for v in r if 1<=v[7]<=10],ignore=[v[2:6] for v in r if v[7]==0])
            for l in LAGS:
                s=slice(o[i-l],o[i-l+1]); items[l].append(match(g,np.c_[b[s],c[s],k[s]]))
    return p,[100*compute(items[l])["masked"] for l in LAGS],len(items[0])
if __name__=="__main__":
    with ProcessPoolExecutor(4) as e:
        print("input AP at lag",LAGS)
        for p,v,n in e.map(job,IN): print(p,np.round(v,2),n,flush=True)
