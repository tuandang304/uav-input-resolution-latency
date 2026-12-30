import sys; from stream import *
seed=int(sys.argv[1]); d=Data(seed); A=("640","s896","s960","s1024","s1152")
print(seed,"no load",*(f"{p}:{evaluate(d,('latest',(p,),0),('flat',1.),0)[0]:.2f}" for p in A))
ps=[("latest",("s896",),0),("latest",("s960",),0),("slack",("s896","s960","s1152"),1),("slack",A,1.5)]
rng=np.random.default_rng(0); W=np.array([np.bincount(rng.integers(0,7,7),minlength=7) for _ in range(300)])
R={}
for p in ps:
    _,_,it,k=evaluate(d,p,("slow",3.),1); g=np.unique(k,return_inverse=True)[1]; pk=prepare(it,g); R[p]=np.array([100*resample(pk,w) for w in W])
for p in ps[2:]:
    x=R[p]-R[ps[0]]; print(seed,p,"minus s896 sequence bootstrap 95%",np.nanpercentile(x,[2.5,50,97.5]).round(2))
