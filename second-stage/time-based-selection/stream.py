"""Streaming AP on VisDrone-VID val under a simulated time-varying slowdown. Never opens test-dev."""
import numpy as np,sys,json
from pathlib import Path
from functools import lru_cache
N=Path(__file__).parent; D=Path.home()/".cache/uav-jetson-vid/a548c34e"
CLASSES=10; limits=np.linspace(.5,.95,10,dtype=np.float32); grid=np.linspace(0,1,101)
exec((N/"scorer_body.py").read_text())
src=(N/"prop.py").read_text(); exec(src[src.index("def track"):src.rindex("def job")])
IN=["640","s896","s960","s1024","s1152"]; H=1000/30; STRIDE=5
class Data:
    def __init__(s,seed,split="val"):
        z=np.load(D/f"trace-{seed}.npz"); P=z["policies"].tolist(); m=z["split"]==split
        s.q=[str(v) for v in np.unique(z["sequence"][m])]; s.X={}; s.B={}; s.G={}
        for q in s.q:
            t=z["trace"][z["sequence"]==q]; s.X[q]={p:t[:,P.index(p),0]-t[:,P.index(p),1] for p in IN}
            f=np.load(D/f"boxes-{seed}-{q}.npz")
            for p in IN:
                n=f[p+"_n"]; s.B[q,p]=(np.r_[0,n.cumsum()],f[p]/16.,f[p+"_conf"],f[p+"_cls"])
            a=np.loadtxt(D/f"{q}.txt",delimiter=",",dtype=int)
            for i in range(10,len(t),STRIDE):
                r=a[a[:,0]==i+1]; s.G[q,i]=dict(boxes=[[*v[2:6],v[7]] for v in r if 1<=v[7]<=10],ignore=[v[2:6] for v in r if v[7]==0])
        s.med={p:np.median(np.concatenate([s.X[q][p] for q in s.q])) for p in IN}
        s.item=lru_cache(None)(s.item)
    def out(s,q,p,j):
        o,b,c,k=s.B[q,p]; v=slice(o[j],o[j+1]); return b[v],c[v],k[v]
    def item(s,q,i,p,j,pp,jp):
        "score at frame i the output (p,j), moved with the earlier output (pp,jp) when that is given"
        b,c,k=s.out(q,p,j)
        if pp: b=track(*s.out(q,pp,jp),b,c,k,j-jp,i-j)
        return match(s.G[q,i],np.c_[b,c,k])
def load(kind,hi,n,q):
    if kind=="flat": return np.full(n,hi)
    return np.where((np.arange(n)//{"slow":100,"fast":20}[kind])%2,hi,1.)
def sim(X,med,f,pol):
    """pol: (kind, inputs, theta). queue=every frame in order; latest=newest waiting frame; slack=biggest input
    expected to end by arrival+theta*h; rate=biggest input expected to take at most theta*h."""
    kind,L,th=pol; n=len(f); t=0.; j=-1; est=1.; log=[]
    while True:
        j2=j+1
        if j2>=n: break
        if kind!="queue": j2=min(n-1,max(j2,int(t//H)))
        a=j2*H; t=max(t,a); p=L[0]
        if kind=="slack":
            for c in L:
                if t+med[c]*est<=a+th*H: p=c
        if kind=="rate":
            for c in L:
                if med[c]*est<=th*H: p=c
        x=X[p][j2]*f[min(n-1,int(t//H))]; t+=x; log.append((t,p,j2)); est+=.5*(x/med[p]-est); j=j2
    return log
def evaluate(d,pol,ld,move):
    items=[];own=0;keys=[]
    for q in d.q:
        X=d.X[q]; n=len(X[IN[0]]); log=sim(X,d.med,load(*ld,n,q),pol); done=np.array([v[0] for v in log]); s_=np.array([v[2] for v in log])
        for i in range(10,n,STRIDE):
            # newest finished output at the deadline that is not from a later frame
            k=min(np.searchsorted(done,(i+2)*H,"right"),np.searchsorted(s_,i,"right"))-1
            if k<0: items.append(match(d.G[q,i],[])); keys.append(q); continue
            _,p,j=log[k]; own+=j==i
            pp,jp=(log[k-1][1:] if move and j<i and k>0 else (None,None))
            items.append(d.item(q,i,p,j,pp,jp)); keys.append(q)
    return 100*compute(items)["masked"],100*own/len(items),items,keys
if __name__=="__main__":
    seed=int(sys.argv[1]); d=Data(seed); A=("640","s896","s960","s1024","s1152"); B=("640","s960","s1152"); C=("s896","s960","s1152")
    fixed=[(k,(p,),0) for k in("queue","latest") for p in IN]
    ours=[("slack",L,th) for L in(A,C) for th in(1,1.5,2)]+[("rate",A,th) for th in(.9,1)]
    for ld in [("slow",2.5),("slow",3.),("slow",3.5),("fast",3.),("flat",3.)]:
        for mv in(0,1):
            r={x:evaluate(d,x,ld,mv)[:2] for x in fixed+ours}; b=max(fixed,key=lambda x:r[x][0])
            print(seed,ld,"moved" if mv else "stale","| fixed",*(f"{x[0][0]}{x[1][0]}:{r[x][0]:.2f}" for x in fixed if x[0]=="latest"),"| best",b[0],b[1][0],f"{r[b][0]:.2f} own {r[b][1]:.0f}%","| gain",
              *(f"{x[0]}{len(x[1])}@{x[2]}:{r[x][0]-r[b][0]:+.2f}({r[x][1]:.0f}%)" for x in ours),flush=True)
