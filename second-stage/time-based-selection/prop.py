import numpy as np
exec(open(__file__.replace("prop.py","lag.py")).read().split("def job")[0].replace("Path(__file__).parent","Path(__file__).parent"))
def track(b0,c0,k0,b1,c1,k1,dt,steps):
    """Move boxes b1 (time 1) forward by steps, from their motion since b0 (dt frames earlier)."""
    u,v=c0>.15,c1>.15; A,B=b0[u],b1[v]
    if len(A)<3 or len(B)<3: return b1
    ca,cb=(A[:,:2]+A[:,2:])/2,(B[:,:2]+B[:,2:])/2
    size=np.sqrt((B[:,2:]-B[:,:2]).prod(1))
    d=np.linalg.norm(cb[:,None]-ca[None],axis=2)+1e6*(k1[v][:,None]!=k0[u][None])
    i=d.argmin(1); ok=(d.argmin(0)[i]==np.arange(len(B)))&(d[np.arange(len(B)),i]<np.maximum(size,8))
    if ok.sum()<3: return b1
    m=(cb-ca[i])[ok]; med=np.median(m,0)
    # each box takes the motion of the nearest matched box; far ones are close to the camera motion
    ctr=(b1[:,:2]+b1[:,2:])/2; near=np.linalg.norm(ctr[:,None]-cb[ok][None],axis=2); w=np.exp(-near/60)+1e-9
    mv=(w@m+.05*med)/(w.sum(1,keepdims=True)+.05)
    return b1+np.tile(mv*steps/dt,2)
def job(p):
    names=[(1,"stale"),(1,"moved"),(2,"stale"),(2,"moved"),(3,"moved")]; items={n:[] for n in [(0,"fresh"),*names]}
    for f in sorted((N/"early").glob("boxes*.npz")):
        q=f.stem.split("-")[2]; z=np.load(f); n=z[p+"_n"]; o=np.r_[0,n.cumsum()]; b,c,k=z[p]/16.,z[p+"_conf"],z[p+"_cls"]
        a=np.loadtxt(N/"early"/f"{q}.txt",delimiter=",",dtype=int); S=lambda i:slice(o[i],o[i+1])
        for i in range(10,len(n),STRIDE):
            r=a[a[:,0]==i+1]; g=dict(boxes=[[*v[2:6],v[7]] for v in r if 1<=v[7]<=10],ignore=[v[2:6] for v in r if v[7]==0])
            for l,m in items:
                j=S(i-l); x=b[j]
                if m=="moved": h=S(i-l-l-1+0); x=track(b[h],c[h],k[h],x,c[j],k[j],l+1,l) # outputs l+1 frames apart when l are skipped
                items[l,m].append(match(g,np.c_[x,c[j],k[j]]))
    return p,{f"{m}{l}":round(100*compute(v)["masked"],2) for (l,m),v in items.items()}
if __name__=="__main__":
    with ProcessPoolExecutor(4) as e:
        for r in e.map(job,IN): print(*r,flush=True)
