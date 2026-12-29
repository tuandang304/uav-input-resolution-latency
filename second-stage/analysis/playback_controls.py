s=open("figs/playback.py").read().split("import matplotlib;")[0].replace("os.path.dirname(os.path.abspath(__file__))","'figs'")
s=s[:s.index("hs=np.r_")]; exec(s)
D_=np.stack([z["trace"][:,:,2] for z in Z]); N=T-D_
I=[float(z["interval"]) for z in Z]
print("policy | own mean 1.05: order shuffled nodec-order nodec-shuffled | common interval")
pi=P.index
for p in P:
    j=pi(p); r=[]
    for X in(T,N):
        for o in(np.arange(len(q)),order): r.append(100*np.mean([late(X[s,o,j],1.05*X[s,:,j].mean(),idx).mean() for s in range(3)]))
    print(p,np.round(r,1),round(100*np.mean([late(T[s,:,j],I[s],idx).mean() for s in range(3)]),1))
# fixed blend of 832 and 896 with the rule's mean, frame by frame
def blend(X,o,h):
    v=[]
    for s in range(3):
        a,b,m=X[s,:,pi("832")],X[s,:,pi("896")],X[s,:,pi("rule")].mean(); w=(m-a.mean())/(b.mean()-a.mean()); v.append(late((a+w*(b-a))[o],h[s],idx).mean())
    return round(100*np.mean(v),1),round(w,2)
print("blend at common",blend(T,np.arange(len(q)),I),"shuffled",blend(T,order,I),"nodec",blend(N,np.arange(len(q)),[1.05*N[s,:,pi("rule")].mean() for s in range(3)]))
W=np.random.default_rng(718).multinomial(20,np.full(20,.05),size=5000)
L=lambda p,X,h:np.mean([[late(X[s,:,pi(p)],h[s],idx)[i].mean() for i in idx] for s in range(3)],0)
hn=[1.05*N[s,:,pi("rule")].mean() for s in range(3)]; print("nodec interval",np.round(hn,2))
for nm,X,h in(("total",T,I),("nodec",N,hn)):
    d=L("rule",X,h)-L("896",X,h); print(nm,"rule-896",round(100*(d@n)/n.sum(),1),np.percentile(100*(W@(d*n))/(W@n),[2.5,97.5]).round(1),{p:round(100*(L(p,X,h)@n)/n.sum(),1) for p in P})
print("nodec means",dict(zip(P,N.mean((0,1)).round(2))))
