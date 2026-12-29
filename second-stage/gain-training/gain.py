"""Predict the gain of a larger input from a thumbnail, and test it against a constant on held-out groups."""
import gzip, hashlib, json, os, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

SOURCE="9721eb7f" # run that saved out-of-fold true and false positives per image and input
PAIRS={"square":("square","640","896"),"wide":("wide","896","1024")}
FOLDS=5
EPOCHS=12
SEEDS=(42,137,2027)
B=2000
LIMIT=int(os.environ.get("LIMIT","0")) # smoke only
root=Path.home()/".local/share/openresearch/local-runs"
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
URL="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
TOTAL=1943564983

def setup():
    target=Path.cwd()/".audit-deps"
    subprocess.run(["uv","pip","install","--quiet","--no-progress","--python",sys.executable,
        "--target",str(target),"--torch-backend","cpu","numpy==2.4.2","torch==2.11.0","opencv-python-headless"],check=True)
    sys.path.insert(0,str(target))
    import torch,cv2
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    print(f"[env] commit={os.environ['ORX_COMMIT']} python={sys.version.split()[0]} numpy={np.__version__} torch={torch.__version__} cv2={cv2.__version__} device=cpu threads=6")
    print("[config]",json.dumps(dict(source=SOURCE,pairs=PAIRS,folds=FOLDS,epochs=EPOCHS,seeds=SEEDS,bootstrap=B,limit=LIMIT)))
    run.step(1)
    return torch,cv2

def archive(folders):
    """Fetch the byte range of some folders of the versioned archive into a sparse file on disk."""
    from urllib.request import Request,urlopen
    tmp=tempfile.TemporaryFile(dir=Path.cwd())
    def fetch(lo,hi):
        for part in range(lo,hi+1,1<<26):
            end=min(part+(1<<26)-1,hi)
            for attempt in range(6):
                try:
                    with urlopen(Request(URL,headers={"Range":f"bytes={part}-{end}"}),timeout=120) as resp:
                        if resp.headers["Content-Range"]!=f"bytes {part}-{end}/{TOTAL}":
                            raise OSError("wrong range")
                        data=resp.read()
                    if len(data)!=end-part+1:
                        raise OSError("short read")
                    break
                except OSError as exc:
                    print("[download] attempt",attempt+1,type(exc).__name__,exc)
                    if attempt==5:
                        raise
                    time.sleep(10*2**attempt)
            tmp.seek(part)
            tmp.write(data)
    fetch(TOTAL-4194304,TOTAL-1)
    z=zipfile.ZipFile(tmp)
    mine=[i for i in z.infolist() if i.filename.startswith(folders)]
    if LIMIT:
        mine=sorted(mine,key=lambda i:i.header_offset)[:LIMIT]
    lo=min(i.header_offset for i in mine)
    hi=min(max(i.header_offset+i.compress_size for i in mine)+65536,TOTAL-1)
    print("[data] fetching",hi-lo+1,"bytes")
    fetch(lo,hi)
    return z,{Path(i.filename).name:i.filename for i in mine if i.filename.endswith(".jpg")}

def gains():
    """Per-image change in TP - w FP. w makes a positive value raise the pooled F1 of the smaller input."""
    folder=next(root.glob(SOURCE+"*"))/"kaggle-output"
    rows=[json.loads(l) for i in (0,1) for l in gzip.open(folder/f"labels{i}.jsonl.gz","rt")]
    result={}
    for name,(family,a,b) in PAIRS.items():
        mine={r["image"]:r["sizes"] for r in rows if r["family"]==family}
        objects=sum(r["n_gt"] for r in rows if r["family"]==family)
        tp,fp=(sum(s[a][k] for s in mine.values()) for k in ("tp","fp"))
        f1=2*tp/(tp+fp+objects)
        w=f1/(2-f1)
        result[name]={n:s[b]["tp"]-s[a]["tp"]-w*(s[b]["fp"]-s[a]["fp"]) for n,s in mine.items()}
        print("[label]",name,json.dumps(dict(f1_small=f1,fp_weight=w,images=len(mine),mean=float(np.mean(list(result[name].values()))))))
    return result

def network(torch):
    """The architecture of the size regressor, with one output per input pair."""
    from torch import nn
    class Selector(nn.Module):
        def __init__(self):
            super().__init__()
            layers=[]
            c=3
            for k in (16,24,48,64):
                layers+=[nn.Conv2d(c,k,3,2,1,bias=False),nn.BatchNorm2d(k),nn.ReLU()]
                c=k
            self.stem=nn.Sequential(*layers)
            self.point=nn.Conv2d(c,32,1)
            self.patch=nn.Conv2d(c,32,3,padding=1)
            self.fc=nn.Linear(64,len(PAIRS))
        def forward(self,x):
            z=self.stem(x)
            return self.fc(torch.cat((self.point(z),self.patch(z)),1).relu().mean((2,3)))
    return Selector()

def predict(torch,net,x,idx):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x[i].float()/255) for i in torch.as_tensor(idx).split(128)]).numpy()

def fit(torch,x,y,train,seed,epochs,held=None):
    """Standardized targets, fixed epoch count; held-out error is only logged."""
    torch.manual_seed(seed)
    mean,sd=y[train].mean(0),y[train].std(0)
    target=torch.tensor((y-mean)/sd,dtype=torch.float32)
    net=network(torch)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-2)
    train=torch.as_tensor(train)
    steps=epochs*-(-len(train)//64)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps)
    for epoch in range(epochs):
        net.train()
        total=0.
        for i in train[torch.randperm(len(train))].split(64):
            batch=x[i].float()/255
            if torch.rand(())<.5:
                batch=batch.flip(3)
            loss=torch.nn.functional.smooth_l1_loss(net(batch),target[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            total+=loss.item()*len(i)
        assert np.isfinite(total)
        ticks[0]+=1
        run.step(ticks[0],loss=total/len(train))
        note=""
        if held is not None:
            p=predict(torch,net,x,held)
            note=" held_mse/constant="+json.dumps([round(float(v),4) for v in (((p-(y[held]-mean)/sd)**2).mean(0)/(((y[held]-mean)/sd)**2).mean(0))])
        print(f"[epoch {epoch+1}/{epochs}] seed={seed} loss={total/len(train):.5f}{note}")
    return net,mean,sd

ticks=[0]

def judge(name,y,p,base,g):
    """Held-out error against the training-fold mean, and the gain that the top half collects over a random half."""
    G=g.max()+1
    weights=np.vstack([np.ones(G,int),np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=B)])
    order=np.argsort(-p,kind="stable")
    y,sq,cs,g=y[order],((y-p)**2)[order],((y-base)**2)[order],g[order]
    r2,lift=[],[]
    for w in weights:
        k=w[g]
        r2.append(1-(k@sq)/(k@cs))
        n=k.cumsum()
        half=np.minimum(n,n[-1]/2)
        taken=np.diff(half,prepend=0)
        lift.append((taken@y-(k@y)/2)/n[-1])
    best=np.sort(y)[::-1][:len(y)//2].sum()/len(y)-y.mean()/2
    result=dict(r2=r2[0],r2_interval=np.percentile(r2[1:],[2.5,97.5]).tolist(),lift=lift[0],
        lift_interval=np.percentile(lift[1:],[2.5,97.5]).tolist(),lift_perfect=float(best),share_of_perfect=float(lift[0]/best))
    print("[held-out]",name,json.dumps(result))
    return result

def main():
    torch,cv2=setup()
    label=gains()
    run.phase("download",1,"archive")
    z,paths=archive(tuple(f"VisDrone2019-DET-{k}/VisDrone2019-DET-{k}/images/" for k in ("train","val")))
    run.step(1)
    names=sorted(n for n in paths if n in label["wide"])
    val=sorted(n for n,p in paths.items() if "-val/" in p)
    assert LIMIT or (len(names)==6471 and len(val)==548)
    run.phase("thumbnails",len(names)+len(val),"images")
    x=np.empty((len(names)+len(val),144,256,3),np.uint8)
    detail=np.empty(len(x))
    for i,n in enumerate([*names,*val]):
        img=cv2.imdecode(np.frombuffer(z.read(paths[n]),np.uint8),cv2.IMREAD_COLOR)
        x[i]=cv2.resize(img,(256,144),interpolation=cv2.INTER_AREA)[:,:,::-1]
        gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
        detail[i]=cv2.Laplacian(gray,cv2.CV_32F).var()
        if (i+1)%200==0 or i+1==len(x):
            run.step(i+1)
    x=torch.from_numpy(x).permute(0,3,1,2)
    y=np.array([[label[k][n] for k in PAIRS] for n in names])
    prefixes,g=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    # Whole video groups go to the lightest fold, largest group first.
    fold=np.empty(len(prefixes),int)
    load=np.zeros(FOLDS)
    for k in np.argsort(-np.bincount(g),kind="stable"):
        fold[k]=load.argmin()
        load[fold[k]]+=(g==k).sum()
    print("[split] images per fold",load.tolist(),"groups",len(prefixes),"train",len(names),"val",len(val))
    run.phase("training",EPOCHS*(FOLDS+len(SEEDS)),"epochs")
    p,base,line=np.empty_like(y),np.empty_like(y),np.empty_like(y)
    f=fold[g]
    logd=np.log(detail+1)
    for k in range(FOLDS):
        train,held=np.flatnonzero(f!=k),np.flatnonzero(f==k)
        net,mean,sd=fit(torch,x,y,train,42+k,EPOCHS,held)
        p[held]=predict(torch,net,x,held)*sd+mean
        base[held]=mean
        for j in range(len(PAIRS)):
            line[held,j]=np.polyval(np.polyfit(logd[train],y[train,j],1),logd[held])
    result={}
    for j,name in enumerate(PAIRS):
        result[name]=dict(network=judge(f"{name} network",y[:,j],p[:,j],base[:,j],g),
            laplacian=judge(f"{name} laplacian line",y[:,j],line[:,j],base[:,j],g),
            frozen_rule_order=judge(f"{name} laplacian order",y[:,j],logd[:len(y)],base[:,j],g)["lift"])
    wide=result["wide"]["network"]
    result["gate"]=bool(wide["r2"]>0 and wide["lift_interval"][0]>0)
    print("[gate]",result["gate"])
    np.savez_compressed(out/"crossfit.npz",y=y,network=p,constant=base,laplacian=line,groups=g,fold=f,names=names)
    everything=np.arange(len(names))
    for seed in SEEDS:
        net,mean,sd=fit(torch,x,y,everything,seed,EPOCHS)
        net.eval()
        path=out/f"gain-{seed}.torchscript"
        torch.jit.trace(net,x[:1].float()/255).save(str(path))
        again=torch.jit.load(str(path)).eval()
        v=predict(torch,again,x,np.arange(len(names),len(x)))*sd+mean
        (out/f"gain-{seed}.json").write_text(json.dumps(dict(mean=mean.tolist(),sd=sd.tolist(),pairs=list(PAIRS),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),val={n:r.tolist() for n,r in zip(val,v,strict=True)})))
        if val:
            print("[model]",seed,"validation quantiles",json.dumps(np.quantile(v,[0,.25,.5,.75,1],axis=0).T.round(3).tolist()))
    (out/"summary.json").write_text(json.dumps(result))
    run.phase("summary",1,"table")
    run.step(1,r2_wide=wide["r2"],lift_share=wide["share_of_perfect"])
    print("[result]",json.dumps(result),"seconds",round(time.monotonic()-start))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=train epoch=0 error={type(exc).__name__}: {exc}")
        raise
