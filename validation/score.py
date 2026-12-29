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

def main():
    import subprocess,io,zipfile
    from urllib.request import Request,urlopen
    target=Path.cwd()/".audit-deps"
    os.environ["YOLO_CONFIG_DIR"]=str(Path.cwd()/".yolo")
    subprocess.run(["uv","pip","install","--quiet","--no-progress",
        "--python",sys.executable,"--target",str(target),"--torch-backend","cpu",
        "numpy==2.4.2","torch==2.11.0","torchvision==0.26.0","ultralytics==8.4.40"],check=True)
    sys.path.insert(0,str(target))
    import torch,ultralytics,cv2
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    print(f"[env] commit={os.environ['ORX_COMMIT']} python={sys.version.split()[0]} numpy={np.__version__} torch={torch.__version__} ultralytics={ultralytics.__version__} cv2={cv2.__version__} device=cpu")
    cfg=dict(device='cpu',half=False,rect=False,conf=.001,iou=.7,max_det=1000,verbose=False)
    print("[config]",cfg,"single-label FP32 paired 640 768 896, 1000 cap, 3 seeds, Laplacian variance 320x180, offline half budget")
    run.step(1)
    run.phase("download",1,"archive")
    url="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
    with urlopen(Request(url,headers={"Range":"bytes=1850000000-1943564982"}),timeout=120) as response:
        assert response.status==206
        archive=zipfile.ZipFile(io.BytesIO(response.read()))
    folder="VisDrone2019-DET-val/VisDrone2019-DET-val/images/"
    names=sorted(n[len(folder):] for n in archive.namelist() if n.startswith(folder) and n.endswith(".jpg"))
    assert len(names)==548
    def read(n):
        return cv2.imdecode(np.frombuffer(archive.read(folder+n),dtype=np.uint8),cv2.IMREAD_COLOR)
    run.step(1)
    import itertools
    sizes=(640,768,896)
    orders=list(itertools.permutations(sizes))
    rows=[]
    done=0
    run.phase("inference",9864,"calls")
    for seed,rid in sources.items():
        d=root/rid/"kaggle-output"
        ckpt=d/"baseline/weights/last.pt"
        net=ultralytics.YOLO(str(ckpt))
        print("[model]",seed,rid,hashlib.sha256(ckpt.read_bytes()).hexdigest(),sum(p.numel() for p in net.model.parameters()))
        for n in names[:6]:
            img=read(n)
            for size in sizes:
                net.predict(img,imgsz=size,**cfg)
        rng=np.random.default_rng(seed)
        order=rng.permutation(len(names))
        times={size:np.empty((2,len(names))) for size in sizes}
        decode=np.empty((2,len(names)))
        routing=np.empty_like(decode)
        detail=np.empty(len(names))
        with gzip.open(out/f"pred-{seed}.jsonl.gz","wt",compresslevel=2) as f:
            for rep in range(2):
                for j,i in enumerate(order):
                    n=names[i]
                    encoded=np.frombuffer(archive.read(folder+n),dtype=np.uint8)
                    t=time.perf_counter()
                    img=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
                    decode[rep,i]=1000*(time.perf_counter()-t)
                    t=time.perf_counter()
                    gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                    detail[i]=cv2.Laplacian(gray,cv2.CV_32F).var()
                    routing[rep,i]=1000*(time.perf_counter()-t)
                    seq=orders[j%6]
                    for size in (seq if rep==0 else seq[::-1]):
                        t=time.perf_counter()
                        boxes=net.predict(img,imgsz=size,**cfg)[0].boxes.data.cpu().numpy()
                        times[size][rep,i]=1000*(time.perf_counter()-t)
                        if rep==0:
                            print(json.dumps(dict(image=n,size=size,boxes=boxes.tolist()),allow_nan=False),file=f)
                        done+=1
                    if j%40==0 or j==547:
                        run.step(done)
        del net
        t=time.perf_counter()
        rank=np.argsort(-detail,kind="stable")
        high=np.zeros(548,dtype=bool)
        high[rank[:274]]=True
        routing+=1000*(time.perf_counter()-t)/548
        costs=dict(names=names,detail=detail.tolist(),decode=decode.tolist(),routing=routing.tolist(),
                   times={k:v.tolist() for k,v in times.items()})
        (out/f"costs-{seed}.json").write_text(json.dumps(costs))
    run.phase("score",75,"policies")
    for seed,rid in sources.items():
        d=root/rid/"kaggle-output"
        truth=json.load(gzip.open(d/"val_raw.json.gz"))
        assert names==sorted(truth)
        train={n.split("_")[0] for n in json.loads((d/"split.json").read_text())["train"]}
        keep=[i for i,n in enumerate(names) if n.split("_")[0] not in train]
        meta=json.loads((out/f"costs-{seed}.json").read_text())
        rank=np.argsort(-np.array(meta["detail"]),kind="stable")
        high=np.zeros(548,dtype=bool)
        high[rank[:274]]=True
        times={int(k):np.array(v) for k,v in meta["times"].items()}
        matched={size:{} for size in sizes}
        with gzip.open(out/f"pred-{seed}.jsonl.gz") as f:
            for line in f:
                rec=json.loads(line)
                n=rec["image"]
                matched[rec["size"]][n]=match(truth[n]["annotations"],rec["boxes"])
        policies={str(k):np.full(548,k) for k in sizes}
        policies["detail"]=np.where(high,896,640)
        policies["reverse"]=np.where(high,640,896)
        rnd=np.random.default_rng(785)
        for j in range(20):
            policies[f"random{j}"]=rnd.permutation([640]*274+[896]*274)
        for policy,choices in policies.items():
            items=[matched[k][n] for n,k in zip(names,choices)]
            stats=compute(items)
            latency=np.stack([times[k][:,i] for i,k in enumerate(choices)],axis=1)
            if policy in ("detail","reverse"):
                latency+=np.array(meta["routing"])
            row=dict(seed=seed,policy=policy,mean_ms=float(latency.mean()),
                     median_ms=float(np.median(latency)),p95_ms=float(np.percentile(latency,95)),
                     with_decode_ms=float((latency+meta["decode"]).mean()),
                     subset_masked=compute([items[i] for i in keep])["masked"],**stats)
            print("[policy]",json.dumps(row))
            rows.append(row)
            run.step(len(rows),masked=stats["masked"],small=stats["small"],mean_ms=row["mean_ms"])
        del matched,items
    summary=dict(rows=rows,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(summary))
    print("[result]",json.dumps({k:float(np.mean([r["masked"] for r in rows if r["policy"].startswith(k)])) for k in ["640","768","896","detail","reverse","random"]}))
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
