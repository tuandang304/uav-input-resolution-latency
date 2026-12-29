"""UAVDT playback on the Jetson: share of late frames against the camera interval, replayed from measured call times."""
import os,sys,json
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
D=os.path.expanduser("~/.cache/uav-jetson-play/46865633/"); SEEDS=(42,137,2027)
Z=[np.load(D+f"play-{s}.npz",allow_pickle=True) for s in SEEDS]
P=Z[0]["policies"].tolist(); q=Z[0]["sequence"]; u=np.unique(q); idx=[np.flatnonzero(q==k) for k in u]; n=np.array([len(i) for i in idx])
def late(t,h,groups):
    """Frames of a sequence arrive every h ms; late means done more than 2h after arrival. The queue empties between sequences."""
    out=np.empty(len(t),bool)
    for ix in groups:
        a=np.arange(len(ix))*h; c=np.cumsum(t[ix])
        out[ix]=c+np.maximum.accumulate(a-np.r_[0,c[:-1]])-a>2*h
    return out
# check the closed form against the plain recursion
x=np.random.default_rng(0).uniform(10,25,500); d=-1.; w=[]
for j,v in enumerate(x): d=max(d,j*17.)+v; w.append(d-j*17.>34)
assert (late(x,17.,[np.arange(500)])==np.array(w)).all()
T=np.stack([z["trace"][:,:,0] for z in Z]); T[T>1e3]=np.median(T[2][:,P.index("s1024")])
order=np.random.default_rng(718).permutation(len(q))
hs=np.r_[np.arange(14.5,22.01,.125),25,33.333]
R={p:np.array([[late(T[s,:,P.index(p)],h,idx).mean() for h in hs] for s in range(3)]).mean(0) for p in P}
R["shuffled"]=np.array([[late(T[s,order,P.index("rule")],h,idx).mean() for h in hs] for s in range(3)]).mean(0)
h=float(np.mean([z["interval"] for z in Z]))
print("at",round(h,2),{p:round(100*np.mean([late(T[s,:,P.index(p)],float(Z[s]["interval"]),idx).mean() for s in range(3)]),1) for p in P})
for p in R: print(p,"smallest interval with <1% late at it and above",next(hs[i] for i in range(len(hs)) if (R[p][i:]<.01).all()),"30fps",R[p][-1],"20 ms",round(R[p][np.argmin(abs(hs-20))],3))
c=Z[0]["paced_columns"].tolist(); rng=np.random.default_rng(718); W=rng.multinomial(20,np.full(20,.05),size=5000)
for j,p in enumerate(Z[0]["paced_policies"].tolist()):
    L=np.array([[(z["paced"][i,j,c.index("done_ms")]-z["paced"][i,j,c.index("arrival_ms")]>2*float(z["interval"])).mean() for i in idx] for z in Z]).mean(0)
    print("measured",p,round(100*(L@n)/n.sum(),2),"interval",np.percentile((W@(L*n))/(W@n),[2.5,97.5]).round(3) if p!="shuffled" else "", "sequences >10% late",int((L>.1).sum()), "longest s",[round(float((z["paced"][:,j,c.index("done_ms")]-z["paced"][:,j,c.index("arrival_ms")]).max()/1e3),2) for z in Z])
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import orx_figstyle as st
st.use_style()
fig,ax=plt.subplots(figsize=(st.TEXT*.72 if hasattr(st,"TEXT") else 4.6,2.35))
k=hs<=22
C=plt.rcParams["axes.prop_cycle"].by_key()["color"]
for p,lab,co,ls in (("800","Fixed 800","0.55","-"),("832","Fixed 832","0.35","--"),("896","Fixed 896","0.1",":"),("rule","Square rule, video order",C[1],"-"),("shuffled","Square rule, shuffled",C[1],"--"),("wide_rule","16:9 rule, video order",C[0],"-")):
    ax.plot(hs[k],100*R[p][k],ls,color=co,label=lab,lw=1.3)
ax.axvline(h,color="0.75",lw=.8,zorder=0); ax.set_xlabel("Time between frames (ms)"); ax.set_ylabel("Late frames (%)"); ax.set_xlim(14.5,22); ax.set_ylim(-2,102)
ax.legend(frameon=False,loc="center left",bbox_to_anchor=(1.01,.5))
for e in("pdf","svg","png"): fig.savefig(f"figs/playback.{e}",bbox_inches="tight",dpi=200)
