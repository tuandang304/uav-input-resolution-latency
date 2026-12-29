"""Score 864 px square and unpadded 896/1024 px inputs on VisDrone test-dev."""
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

def setup(note):
    """Install the frozen detector stack and return its modules."""
    import subprocess
    target=Path.cwd()/".audit-deps"
    os.environ["YOLO_CONFIG_DIR"]=str(Path.cwd()/".yolo")
    subprocess.run(["uv","pip","install","--quiet","--no-progress",
        "--python",sys.executable,"--target",str(target),"--torch-backend","cpu",
        "numpy==2.4.2","torch==2.11.0","torchvision==0.26.0","ultralytics==8.4.40"],check=True)
    sys.path.insert(0,str(target))
    import torch,ultralytics,cv2
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    print(f"[env] commit={os.environ['ORX_COMMIT']} python={sys.version.split()[0]} numpy={np.__version__} torch={torch.__version__} ultralytics={ultralytics.__version__} cv2={cv2.__version__} device=cpu threads=4")
    print("[config]",note)
    run.step(1)
    return torch,ultralytics,cv2

def archive(folder):
    """Fetch only one split of the versioned archive into a sparse file."""
    import tempfile,shutil,zipfile
    from urllib.request import Request,urlopen
    url="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
    total=1943564983
    tmp=tempfile.TemporaryFile()
    def fetch(lo,hi):
        # Kaggle's endpoint sometimes answers 404 or drops the connection for a moment.
        for attempt in range(5):
            try:
                tmp.seek(lo)
                with urlopen(Request(url,headers={"Range":f"bytes={lo}-{hi}"}),timeout=180) as resp:
                    assert resp.status==206 and resp.headers["Content-Range"]==f"bytes {lo}-{hi}/{total}"
                    shutil.copyfileobj(resp,tmp)
                if tmp.tell()!=hi+1:
                    raise OSError(f"short read {tmp.tell()}")
                return
            except OSError as exc:
                print("[download] attempt",attempt+1,type(exc).__name__,exc)
                if attempt==4:
                    raise
                time.sleep(30*(attempt+1))
    fetch(total-4194304,total-1)
    z=zipfile.ZipFile(tmp)
    mine=[i for i in z.infolist() if i.filename.startswith(folder)]
    lo=min(i.header_offset for i in mine)
    hi=min(max(i.header_offset+i.compress_size for i in mine)+65536,total-1)
    fetch(lo,hi)
    return z

def checkpoint(ultralytics,seed):
    path=root/sources[seed]/"kaggle-output/baseline/weights/last.pt"
    net=ultralytics.YOLO(str(path))
    print("[model]",seed,hashlib.sha256(path.read_bytes()).hexdigest(),sum(p.numel() for p in net.model.parameters()))
    return net

def testdev(z):
    folder="VisDrone2019-DET-test-dev/"
    names=sorted(Path(n).name for n in z.namelist() if n.startswith(folder+"images/") and n.endswith(".jpg"))
    assert len(names)==1610
    images={n:z.read(folder+"images/"+n) for n in names}
    truth={n:z.read(folder+"annotations/"+Path(n).stem+".txt").decode("utf-8-sig") for n in names}
    digest=hashlib.sha256()
    for n in names:
        digest.update(images[n])
        digest.update(truth[n].encode())
    assert digest.hexdigest()=="5ae1de7a8021cf49244e6072fc6ee51e2aa2f22ef12bce6d274a0a7a5cb663f6"
    return names,images,truth

cfg=dict(device='cpu',half=False,rect=False,conf=.001,iou=.7,max_det=1000,verbose=False)

def main():
    torch,ultralytics,cv2=setup(f"{cfg} batch=1 FP32, square 864; rect 896 and 1024")
    run.phase("download",1,"archive")
    names,images,truth=testdev(archive("VisDrone2019-DET-test-dev/"))
    import collections
    print("[data] test-dev shapes",collections.Counter(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR).shape[:2] for b in images.values()).most_common(12))
    run.step(1)
    run.phase("inference",3*3*1610,"images")
    rows=[]
    done=0
    for seed in sources:
        net=checkpoint(ultralytics,seed)
        with gzip.open(out/f"extra-{seed}.jsonl.gz","wt",compresslevel=1) as f:
            for n in names:
                img=cv2.imdecode(np.frombuffer(images[n],np.uint8),cv2.IMREAD_COLOR)
                for size,rect in ((864,False),(896,True),(1024,True)):
                    b=net.predict(img,imgsz=size,**dict(cfg,rect=rect))[0].boxes.data.numpy()
                    if n==names[0]:
                        print("[input]",size,rect,img.shape,net.predictor.pre_transform([img])[0].shape)
                    print(json.dumps(dict(image=n,size=("r" if rect else "")+str(size),boxes=b.tolist()),allow_nan=False),file=f)
                    done+=1
                if done%60==0:
                    run.step(done)
                if done%2000==0:
                    print("[progress]",done,14490,round(time.monotonic()-start))
        for policy in ("864","r896","r1024"):
            items={}
            with gzip.open(out/f"extra-{seed}.jsonl.gz","rt") as f:
                for line in f:
                    x=json.loads(line)
                    if x["size"]==policy:
                        items[x["image"]]=match(truth[x["image"]],x["boxes"])
            assert set(items)==set(names)
            row=dict(seed=seed,policy=str(policy),**{k:100*v for k,v in compute([items[n] for n in names]).items()})
            rows.append(row)
            print("[policy]",json.dumps(row))
            (out/"fixed.json").write_text(json.dumps(rows))
    run.phase("summary",1,"table")
    means={p:{k:float(np.mean([r[k] for r in rows if r["policy"]==p])) for k in ("masked","small")} for p in ("864","r896","r1024")}
    result=dict(means=means,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(result))
    run.step(1,ap_864=means["864"]["masked"],ap_r896=means["r896"]["masked"],ap_r1024=means["r1024"]["masked"])
    print("[result]",json.dumps(result))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
