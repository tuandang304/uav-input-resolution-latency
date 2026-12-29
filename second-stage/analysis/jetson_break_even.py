import numpy as np
from pathlib import Path
d=Path.home()/".cache/uav-jetson-s4/2e45fda3"
Z=[np.load(d/f"timing-{s}-ap.npz") for s in(42,137,2027)];X=np.stack([z["data"] for z in Z]);P=Z[0]["policies"].tolist();i=P.index
AP={"square":(12.63,14.46,14.92,15.27,15.66,15.91),"wide":(13.75,15.27,15.94,16.31,16.98)}
F={"square":("640","768","800","832","864","896"),"wide":("s768","s896","s960","s1024","s1152")}
nd=X[...,0]-X[...,2]
for p,f,a in(("rule","square",14.77),("wide_rule","wide",16.01),("gain_square","square",14.05),("gain_wide","wide",15.81)):
    free=(nd[:,:,i(p)]-X[:,:,i(p),3]).mean(); print(p,"break-even",np.interp(a,AP[f],[nd[:,:,i(x)].mean() for x in F[f]])-free,"free nodec",free)
print("p95 all fixed",{x:round(float(np.percentile(X[:,:,i(x),0],95,axis=1).mean()),2) for x in P})
print("largest fixed mean",X[:,:,i("s1152"),0].mean())
x=X[:,:,i("gain_square"),3]; print("select share <9ms",(x<9).mean(),"corr decode",np.corrcoef(X[0,:,i("gain_square"),2],x[0])[0,1])
