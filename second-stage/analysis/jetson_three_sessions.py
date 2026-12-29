import numpy as np,glob,os
D=sorted(glob.glob(os.path.expanduser("~/.cache/uav-jetson/*/")))
rng=np.random.default_rng(0)
for m in("ap","deploy"):
    Z=[[np.load(f"{d}timing-{s}-{m}.npz") for s in(42,137,2027)] for d in D]
    P=list(Z[0][0]["policies"]); names=Z[0][0]["names"]; print(len(names),P,Z[0][0]["conf"],Z[0][0]["max_det"])
    assert all((z["names"]==names).all() for d in Z for z in d)
    X=np.stack([[z["data"] for z in d] for d in Z]).reshape(-1,len(names),len(P),7)
    g=np.array([n.split("_")[0] for n in names]); idx=[np.where(g==u)[0] for u in np.unique(g)]; i=P.index
    def stat(ix,T):
        t=T[:,ix]; me=t.mean(1).mean(0); p=np.percentile(t,95,axis=1).mean(0); o=[]
        for r,F in(("rule",("640","768","800","832","864","896")),("wide_rule",("s768","s896","s960","s1024","s1152"))):
            f=[i(x) for x in F]
            o+=[me[i(r)]-me[i("s1024")],p[i(r)]-p[i("s1024")],p[i(r)]-np.interp(me[i(r)],me[f],p[f])]
        o+=[me[i("s1024")]-me[i("768")],p[i("s1024")]-p[i("768")]]
        return o
    for lab,T in(("total",X[...,0]),("no decode",X[...,0]-X[...,2])):
        a=stat(np.arange(len(names)),T); B=np.array([stat(np.concatenate([idx[k] for k in rng.integers(len(idx),size=len(idx))]),T) for _ in range(1000)])
        lo,hi=np.percentile(B,[2.5,97.5],axis=0)
        for n,x,l,h in zip(["rule-s1024 mean","p95","excess","wide-s1024 mean","p95","excess","s1024-768 mean","p95"],a,lo,hi): print(m,lab,n,f"{x:.2f} [{l:.2f},{h:.2f}]")
    for p in P: k=i(p); print(m,p,"mean %.2f p95 %.2f feat %.2f nodec mean %.2f p95 %.2f"%(X[:,:,k,0].mean(),np.percentile(X[:,:,k,0],95,axis=1).mean(),X[:,:,k,3].mean(),(X[:,:,k,0]-X[:,:,k,2]).mean(),np.percentile(X[:,:,k,0]-X[:,:,k,2],95,axis=1).mean()))
    w=X[...,2]; hi=X[0,0,:,i("rule"),1] if 0 else None
