"""Direct paired test-dev inference with the median of 15 validation thresholds."""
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
    threshold=4323.00048828125
    print("[config]",cfg,"batch=1 FP32 test-dev v1 seeds",list(sources),"threshold",threshold,"JPEG to boxes")
    run.step(1)
    run.phase("download",1,"archive")
    import tempfile,shutil
    url="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
    tmp=tempfile.TemporaryFile()
    # Sparse file retaining the original offsets of test-dev and ZIP directory.
    for lo,hi in [(0,311999999),(1943564983-4194304,1943564982)]:
        tmp.seek(lo)
        with urlopen(Request(url,headers={"Range":f"bytes={lo}-{hi}"}),timeout=180) as resp:
            assert resp.status==206 and resp.headers["Content-Range"]==f"bytes {lo}-{hi}/1943564983"
            shutil.copyfileobj(resp,tmp)
            assert tmp.tell()==hi+1
    z=zipfile.ZipFile(tmp)
    folder="VisDrone2019-DET-test-dev/"
    names=sorted(Path(n).name for n in z.namelist() if n.startswith(folder+"images/") and n.endswith(".jpg"))
    assert len(set(names))==len(names)==1610
    split=json.loads((root/sources[42]/"kaggle-output/split.json").read_text())
    assert set(names).isdisjoint(split["train"]+split["val"])
    truth={n:z.read(folder+"annotations/"+Path(n).stem+".txt").decode("utf-8-sig") for n in names}
    with gzip.open(out/"truth.json.gz","wt") as f:
        json.dump(truth,f)
    def encoded(n):
        return np.frombuffer(z.read(folder+"images/"+n),dtype=np.uint8)
    digest=hashlib.sha256()
    for n in names:
        digest.update(encoded(n))
        digest.update(truth[n].encode())
    print("[data] test-dev",len(names),digest.hexdigest(),"prefixes",len({n.split('_')[0] for n in names}))
    run.step(1)
    run.phase("inference",9660,"calls")
    done=0
    rows=[]
    for seed,rid in sources.items():
        ckpt=root/rid/"kaggle-output/baseline/weights/last.pt"
        net=ultralytics.YOLO(str(ckpt))
        print("[model]",seed,rid,hashlib.sha256(ckpt.read_bytes()).hexdigest(),sum(p.numel() for p in net.model.parameters()))
        for n in names[:6]:
            img=cv2.imdecode(encoded(n),cv2.IMREAD_COLOR)
            for size in (640,768,896):
                net.predict(img,imgsz=size,**cfg)
        order=np.random.default_rng(seed).permutation(len(names))
        policies=("fixed","fast")
        stats={p:{} for p in policies}
        with gzip.open(out/f"pred-{seed}.jsonl.gz","wt",compresslevel=1) as f:
            for j,i in enumerate(order):
                n=names[i]
                buf=encoded(n)
                for p in (policies if j%2==0 else policies[::-1]):
                    t=time.perf_counter_ns()
                    img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
                    size=768
                    if p=="fast":
                        gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
                        size=896 if cv2.Laplacian(gray,cv2.CV_32F).var()>=threshold else 640
                    boxes=net.predict(img,imgsz=size,**cfg)[0].boxes.data.cpu().numpy()
                    ms=(time.perf_counter_ns()-t)/1e6
                    stats[p][n]=(ms,size)
                    print(json.dumps(dict(image=n,policy=p,size=size,ms=ms,boxes=boxes.tolist()),allow_nan=False),file=f)
                    done+=1
                    if done%50==0 or done==9660:
                        run.step(done)
                    if done%1500==0:
                        print("[progress]",done,9660,time.monotonic()-start)
        for p in policies:
            ms,sizes=np.array(list(stats[p].values())).T
            items={}
            with gzip.open(out/f"pred-{seed}.jsonl.gz","rt") as f:
                for line in f:
                    x=json.loads(line)
                    if x["policy"]==p:
                        items[x["image"]]=match(truth[x["image"]],x["boxes"])
            row=dict(seed=seed,policy=p,high=int((sizes==896).sum()),mean_ms=float(ms.mean()),p95=float(np.percentile(ms,95)),**compute([items[n] for n in names]))
            del items
            rows.append(row)
            print("[policy]",json.dumps(row))
            (out/"policies.json").write_text(json.dumps(rows))
    run.phase("summary",1,"comparison")
    means={p:{k:float(np.mean([r[k] for r in rows if r["policy"]==p])) for k in ("masked","small","mean_ms","p95","high")} for p in policies}
    delta={k:means["fast"][k]-means["fixed"][k] for k in means["fixed"]}
    result=dict(means=means,delta=delta,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(result))
    run.step(1,ap_delta=100*delta["masked"],ms_delta=delta["mean_ms"],p95_delta=delta["p95"])
    print("[result]",json.dumps(result))
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
