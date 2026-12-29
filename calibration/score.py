"""Compare archived detections using the same match order at both sizes."""
import gzip, hashlib, json, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

sources={42:"f627652d-014f-4ccf-b339-3a54a1cf4e03",137:"0b811afc-c82b-443d-8a13-aec540dd158b",2027:"99a099ef-5202-4e90-9f68-791e572f119d"}
root=Path.home()/".local/share/openresearch/local-runs"
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
limits=np.linspace(.5,.95,10,dtype=np.float32)
grid=np.linspace(0,1,101)

def area(b):
    return (b[:,2:4]-b[:,:2]).clip(min=0).prod(axis=1)

def intersection(g,p):
    upper=np.minimum(g[:,None,2:4],p[None,:,2:4])
    lower=np.maximum(g[:,None,:2],p[None,:,:2])
    return (upper-lower).clip(min=0).prod(axis=2)

def match(raw,boxes):
    rows=np.array([list(map(float,x.split(",")[:6])) for x in raw.splitlines() if x.strip()],dtype=float).reshape(-1,6)
    rows[:,2:4]+=rows[:,:2]
    g=rows[(rows[:,4]==1)&(rows[:,5]>=1)&(rows[:,5]<=10)]
    ignore=rows[rows[:,4]==0]
    p=np.array(boxes,dtype=float).reshape(-1,6)
    assert np.isfinite(p).all() and (np.diff(p[:,4])<=0).all()
    ga,pa=area(g),area(p)
    inter=intersection(g,p)
    iou=inter/(ga[:,None]+pa-inter+1e-7)
    iou*=g[:,5,None]==p[None,:,5]+1
    masked=(intersection(ignore,p)/(pa+1e-7)>.5).any(axis=0)
    hits=np.zeros((len(p),10),dtype=bool)
    small=np.zeros_like(hits)
    for j,cut in enumerate(limits):
        r,c=np.nonzero(iou>=cut)
        idx=np.argsort(iou[r,c])[::-1]
        idx=idx[np.unique(c[idx],return_index=True)[1]]
        idx=idx[np.unique(r[idx],return_index=True)[1]]
        hits[c[idx],j]=True
        small[c[idx],j]=ga[r[idx]]<1024
    return p[:,4:6],hits,small,masked,pa<1024,g[:,5]-1,ga<1024

def compute(items):
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    result={}
    for name,hits,keep,labels in [
        ("replay",tp,np.ones_like(tp),c),
        ("masked",tp,tp|~mask[:,None],c),
        ("small",sm,sm|(~tp&(~mask&ps)[:,None]),c[gs])]:
        matrix=[]
        for k in range(10):
            n=(labels==k).sum()
            assert n>0
            ix=np.flatnonzero(pred[:,1]==k)
            ix=ix[np.argsort(-pred[ix,0],kind="stable")]
            aps=[]
            for j in range(10):
                selected=ix[keep[ix,j]]
                count=hits[selected,j].cumsum()
                recall=count/n
                precision=count/np.arange(1,len(count)+1)
                envelope=np.maximum.accumulate(np.r_[1.,precision,0.,0.][::-1])[::-1]
                curve=np.interp(grid,np.r_[0.,recall,recall[-1] if len(count) else 1.,1.],envelope)
                aps.append(np.trapezoid(curve,grid) if count.size and count[-1] else 0.)
            matrix.append(aps)
        result[name]=float(np.mean(matrix))
        result[name+"50"]=float(np.mean(np.array(matrix)[:,0]))
    return result

archive=root/"1081a217-c421-489f-a4cf-8fcf5f4052e4"/"repo"
B=500

def features(names):
    import io,zipfile,subprocess
    from urllib.request import Request,urlopen
    target=Path.cwd()/".cv"
    subprocess.run(["uv","pip","install","--quiet","--no-deps",
                    "--python",sys.executable,"--target",str(target),"opencv-python==5.1.0.95"],check=True)
    sys.path.insert(0,str(target))
    import cv2
    cv2.setNumThreads(1)
    url="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
    with urlopen(Request(url,headers={"Range":"bytes=1850000000-1943564982"}),timeout=120) as response:
        assert response.status==206
        z=zipfile.ZipFile(io.BytesIO(response.read()))
    folder="VisDrone2019-DET-val/VisDrone2019-DET-val/images/"
    mode={"fast":cv2.INTER_LINEAR,"area":cv2.INTER_AREA}
    scores={p:np.empty(548) for p in mode}
    costs={p:np.empty((2,548)) for p in mode}
    for rep in range(2):
        for j,i in enumerate(np.random.default_rng(7).permutation(548)):
            img=cv2.imdecode(np.frombuffer(z.read(folder+names[i]),dtype=np.uint8),cv2.IMREAD_COLOR)
            for p in (("area","fast") if (j+rep)%2 else ("fast","area")):
                t=time.perf_counter_ns()
                gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=mode[p]),cv2.COLOR_BGR2GRAY)
                value=float(cv2.Laplacian(gray,cv2.CV_32F).var())
                costs[p][rep,i]=(time.perf_counter_ns()-t)/1e6
                scores[p][i]=value
    print("[features] cv2",cv2.__version__,{k:float(v.mean()) for k,v in costs.items()})
    return scores,costs

def split_groups(groups):
    loads=np.zeros(5,int)
    folds=np.empty(len(groups),int)
    for group in np.argsort(-np.bincount(groups),kind="stable"):
        fold=loads.argmin()
        folds[groups==group]=fold
        loads[fold]+=(groups==group).sum()
    print("[folds]",loads.tolist())
    return folds

def assign(meta,signal,charge,folds,policy):
    times={int(k):np.array(v) for k,v in meta["times"].items()}
    extra=charge.copy()
    high=np.zeros(548,bool)
    for f in range(5):
        test=folds==f
        train=np.flatnonzero(~test)
        rank=train[np.argsort(-signal[train],kind="stable")]
        cost=(times[640][0,train]+extra[0,train]).sum()+np.r_[0.,np.cumsum((times[896][0]-times[640][0])[rank])]
        target=times[768][0,train].sum()
        allowed=np.flatnonzero(cost<=target)
        count=int(allowed[-1])
        assert 0<count<len(rank)
        threshold=(signal[rank[count-1]]+signal[rank[count]])/2
        high[test]=signal[test]>=threshold
        if policy in ("fast","area"):
            print("[threshold]",policy,f,float(threshold),float((target-cost[count])/len(train)),int(high[test].sum()))
    return np.where(high,896,640),np.where(high,times[896],times[640])+extra

def prepare(items,groups):
    # Preserve confidence order; replicate each ranked detection by group multiplicity.
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    gid=np.repeat(groups,[len(a[0]) for a in items])
    target=np.repeat(groups,[len(a[5]) for a in items])
    packed=[]
    for k in range(10):
        ix=np.flatnonzero(pred[:,1]==k)
        ix=ix[np.argsort(-pred[ix,0],kind="stable")]
        counts=np.bincount(target[c==k],minlength=groups.max()+1)
        for j in range(10):
            sel=ix[tp[ix,j]|~mask[ix]]
            packed.append((gid[sel],tp[sel,j],counts))
    return packed

def resample(packed,w):
    total=0.
    for gid,hit,counts in packed:
        n=counts@w
        if n==0:
            return np.nan
        hits=np.repeat(hit,w[gid])
        count=hits.cumsum()
        if not count.size or not count[-1]:
            continue
        rec=count/n
        prec=count/np.arange(1,len(count)+1)
        env=np.maximum.accumulate(np.r_[1.,prec,0.,0.][::-1])[::-1]
        total+=np.trapezoid(np.interp(grid,np.r_[0.,rec,rec[-1],1.],env),grid)
    return total/100

def main():
    print(f"[env] commit={os.environ['ORX_COMMIT']} python={sys.version.split()[0]} numpy={np.__version__} device=cpu")
    print("[config] parent=1081a217-c421-489f-a4cf-8fcf5f4052e4 primary=fast-minus-fixed folds=5 calibration=repeat0 timing=repeat1 bootstrap=500 paired_prefixes fixed_assignments random=20")
    names=json.loads((archive/"costs-42.json").read_text())["names"]
    _,groups=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    folds=split_groups(groups)
    signals,charges=features(names)
    np.savez(out/"features.npz",folds=folds,**signals)
    plans={}
    for seed in sources:
        meta=json.loads((archive/f"costs-{seed}.json").read_text())
        assert names==meta["names"]
        policies={"fixed":(np.full(548,768),np.array(meta["times"]["768"]))}
        for key in ["fast","area"]:
            policies[key]=assign(meta,signals[key],charges[key],folds,key)
        random=np.random.default_rng(785)
        for draw in range(20):
            key=f"random{draw}"
            policies[key]=assign(meta,random.random(548),np.zeros((2,548)),folds,key)
        plans[seed]=policies
        print("[allocation]",seed,int((policies["fast"][0]==896).sum()))
    np.savez(out/"decisions.npz",**{f"{s}_{p}":v[0] for s in plans for p,v in plans[s].items()})
    G=groups.max()+1
    weights=np.random.default_rng(716).multinomial(G,np.full(G,1/G),size=B)
    run.step(1)
    run.phase("score",69,"policies")
    rows=[]
    packed=[]
    for seed,rid in sources.items():
        truth=json.load(gzip.open(root/rid/"kaggle-output"/"val_raw.json.gz"))
        assert sorted(truth)==names==json.loads((archive/f"costs-{seed}.json").read_text())["names"]
        matched={k:{} for k in [640,768,896]}
        with gzip.open(archive/f"pred-{seed}.jsonl.gz") as f:
            for l in f:
                x=json.loads(l)
                n=x["image"]
                matched[x["size"]][n]=match(truth[n]["annotations"],x["boxes"])
        for policy,(choices,ms) in plans[seed].items():
            items=[matched[k][n] for k,n in zip(choices,names)]
            stats=compute(items)
            row=dict(seed=seed,policy=policy,high=int((choices==896).sum()),fit_ms=float(ms[0].mean()),
                     held_ms=float(ms[1].mean()),p95=float(np.percentile(ms[1],95)),**stats)
            if policy in ("fixed","fast"):
                table=prepare(items,groups)
                assert abs(resample(table,np.ones(G,dtype=int))-stats["masked"])<1e-9
                packed.append(table)
            print("[policy]",json.dumps(row))
            rows.append(row)
            run.step(len(rows),masked=stats["masked"],held_ms=row["held_ms"])
        del matched,items
    (out/"policies.json").write_text(json.dumps(rows))
    run.phase("bootstrap",B,"draws")
    diffs=[]
    for i,w in enumerate(weights,1):
        scores=np.array([resample(t,w) for t in packed]).reshape(3,2)
        diffs.append(float(np.mean(scores[:,1]-scores[:,0])))
        if i%10==0:
            run.step(i)
    finite=np.array(diffs)[np.isfinite(diffs)]
    avg={p:{k:float(np.mean([r[k] for r in rows if r["policy"].startswith(p)])) for k in ("masked","small","held_ms","p95","high")} for p in ("fixed","fast","area","random")}
    result=dict(means=avg,n=len(finite),interval=np.percentile(finite,[2.5,97.5]).tolist(),seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(result))
    np.save(out/"bootstrap.npy",diffs)
    print("[result]",json.dumps(result))
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
