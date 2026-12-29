# gain selector on Jetson: session-4 bootstrap by filename group
import numpy as np
from pathlib import Path
d=Path.home()/".cache/uav-jetson-s4/2e45fda3"; rng=np.random.default_rng(0)
for m in("ap","deploy"):
    Z=[np.load(d/f"timing-{s}-{m}.npz") for s in(42,137,2027)]; X=np.stack([z["data"] for z in Z]); P=Z[0]["policies"].tolist(); i=P.index
    g=np.array([n.split("_")[0] for n in Z[0]["names"].tolist()]); idx=[np.where(g==u)[0] for u in np.unique(g)]
    F={"gain_square":("640","768","800","832","864","896"),"gain_wide":("s768","s896","s960","s1024","s1152")}; F["rule"]=F["gain_square"];F["wide_rule"]=F["gain_wide"]
    def stat(ix,T,free):
        t=T[:,ix].copy()
        if free:
            for k in F: t[:,:,i(k)]-=X[:,ix][:,:,i(k),3]
        me=t.mean(1).mean(0);p=np.percentile(t,95,axis=1).mean(0);o=[]
        for k,f in F.items():
            f=[i(x) for x in f]; o+=[p[i(k)]-np.interp(me[i(k)],me[f],p[f]), me[i(k)]-me[i("896" if "wide" not in k else "s1024")], p[i(k)]-p[i("896" if "wide" not in k else "s1024")]]
        return o
    for lab,T,free in(("total",X[...,0],0),("total, free select",X[...,0],1),("no decode, free",X[...,0]-X[...,2],1)):
        if m=="deploy" and lab!="total": continue
        a=stat(np.arange(len(g)),T,free); B=np.array([stat(np.concatenate([idx[j] for j in rng.integers(len(idx),size=len(idx))]),T,free) for _ in range(1000)]); lo,hi=np.percentile(B,[2.5,97.5],axis=0)
        for n,x,l,h in zip([f"{k} {q}" for k in F for q in("excess@mean(clipped)","mean-big","p95-big")],a,lo,hi): print(m,lab,n,f"{x:.2f} [{l:.2f},{h:.2f}]")
