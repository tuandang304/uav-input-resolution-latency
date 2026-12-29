"""Exploratory matched allocation cache and paired timing check."""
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
    run.phase("inference",6288,"calls")
    done=0
    rows=[]
    assert digest.hexdigest()=="5ae1de7a8021cf49244e6072fc6ee51e2aa2f22ef12bce6d274a0a7a5cb663f6"
    src=root/"c4602530-64ad-47db-919e-330750311300"/"repo"
    hashes={42:"230908ee9b65625b269c9269560b26388ddc050feb38ccd6ef9b4d9b2cf13784",
            137:"b96579152b9c52599f4bcdfdfb5cbd321f8cf60735d44b79c7e67c09de27b576",
            2027:"1c8b80153b8f0c91caa7b855b1c3f2596c40f35aa6380b1d25a30f57c00373a7"}
    import itertools
    orders=list(itertools.permutations(["fast","global","within"]))
    sample=np.random.default_rng(720).permutation(len(names))[:162]
    prefixes=np.array([n.split("_")[0] for n in names])
    print("[config] complementary sizes; rng=719 draws=100 per control; directly time draw 0 on 162 images sample seed 720, preassigned random, online fast")
    for seed,rid in sources.items():
        ckpt=root/rid/"kaggle-output/baseline/weights/last.pt"
        net=ultralytics.YOLO(str(ckpt))
        print("[model]",seed,rid,hashlib.sha256(ckpt.read_bytes()).hexdigest(),sum(p.numel() for p in net.model.parameters()))
        for n in names[:6]:
            img=cv2.imdecode(encoded(n),cv2.IMREAD_COLOR)
            for size in (640,768,896):
                net.predict(img,imgsz=size,**cfg)
        order=np.random.default_rng(seed).permutation(len(names))
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==hashes[seed]
        old={}
        check={}
        subset={names[i] for i in sample}
        with gzip.open(src/f"pred-{seed}.jsonl.gz","rt") as f:
            for line in f:
                x=json.loads(line)
                if x["policy"]=="fast":
                    old[x["image"]]=x["size"]
                    if x["image"] in subset:
                        check[x["image"]]=np.array(x["boxes"],dtype=np.float32).reshape(-1,6)
        actual=np.array([old[n] for n in names])
        assert (actual==896).sum()==825 and (actual==640).sum()==785
        if seed==42:
            rng=np.random.default_rng(719)
            plans={"global":np.stack([rng.permutation(actual) for _ in range(100)]),
                   "within":np.tile(actual,(100,1)),"fast":actual[None,:]}
            for row in plans["within"]:
                for g in np.unique(prefixes):
                    row[prefixes==g]=rng.permutation(actual[prefixes==g])
            np.savez(out/"plans.npz",names=names,**plans)
        assert np.array_equal(actual,plans["fast"][0])
        for j,i in enumerate(sample):
            n=names[i]
            buf=encoded(n)
            for p in orders[j%6]:
                t=time.perf_counter_ns()
                img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
                if p=="fast":
                    gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
                    size=896 if cv2.Laplacian(gray,cv2.CV_32F).var()>=threshold else 640
                else:
                    size=int(plans[p][0,i])
                boxes=net.predict(img,imgsz=size,**cfg)[0].boxes.data.cpu().numpy()
                ms=(time.perf_counter_ns()-t)/1e6
                assert size==plans[p][0,i]
                if p=="fast":
                    np.testing.assert_allclose(boxes,check[n],rtol=1e-5,atol=1e-5)
                rows.append(dict(seed=seed,image=n,policy=p,size=size,ms=ms))
                done+=1
                if done%50==0:
                    run.step(done)
        print("[verified]",seed,len(check),"routed predictions")
        (out/"sample.json").write_text(json.dumps(rows))
        with gzip.open(out/f"other-{seed}.jsonl.gz","wt",compresslevel=1) as f:
            for i in order:
                n=names[i]
                size=1536-old[n]
                img=cv2.imdecode(encoded(n),cv2.IMREAD_COLOR)
                boxes=net.predict(img,imgsz=size,**cfg)[0].boxes.data.cpu().numpy()
                print(json.dumps(dict(image=n,size=size,boxes=boxes.tolist()),allow_nan=False),file=f)
                done+=1
                if done%50==0 or done==6288:
                    run.step(done)
                if done%1000==0:
                    print("[progress]",done,6288,time.monotonic()-start)
    assert done==6288
    summary=dict(extra=4830,verified=486,seconds=time.monotonic()-start)
    for p in plans:
        values=[x for x in rows if x["policy"]==p]
        summary[p]=dict(mean_ms=float(np.mean([x["ms"] for x in values])),
                        high=sum(x["size"]==896 for x in values)//3)
    (out/"summary.json").write_text(json.dumps(summary))
    run.phase("summary",1,"cache")
    run.step(1,verified=486,extra=4830)
    print("[result]",json.dumps(summary))
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
