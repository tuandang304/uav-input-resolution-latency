"""Independent replication of the VisDrone DET toolkit AP calculation."""
import gzip, hashlib, json, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

sources={42:"f627652d-014f-4ccf-b339-3a54a1cf4e03",137:"0b811afc-c82b-443d-8a13-aec540dd158b",2027:"99a099ef-5202-4e90-9f68-791e572f119d"}
root=Path.home()/".local/share/openresearch/local-runs"
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
# Independent port of VisDrone2018-DET-toolkit 005445782213e20cb91bc50a597db3dd949e749a.
# Raw floating point xywh detections; no result-file quantization.
import subprocess,zipfile,io
from urllib.request import Request,urlopen
def keep(boxes,ii):
    if ii is None:
        return np.ones(len(boxes),bool)
    x,y,w,h=np.maximum(1,np.floor(boxes[:,:4]+.5)).astype(int).T
    H,W=ii.shape
    a,b=x.clip(max=W)-1,y.clip(max=H)-1
    c,d=(a+w).clip(max=W-1),(b+h).clip(max=H-1)
    return (ii[b,a]+ii[d,c]-ii[d,a]-ii[b,c])*2<w*h

def ground(raw,wh):
    arr=np.array([[float(i) for i in row.split(',')[:6]] for row in raw.splitlines() if row.strip()]).reshape(-1,6)
    regions=arr[arr[:,5]==0]
    gt=arr[arr[:,5]!=0]
    ii=None
    if len(regions):
        W,H=wh
        ii=np.zeros((H,W),np.int32)
        for x,y,w,h in np.maximum(1,regions[:,:4].astype(int)):
            ii[y-1:y+h,x-1:x+w]=1
        ii.cumsum(0,out=ii)
        ii.cumsum(1,out=ii)
    return gt[keep(gt,ii)],ii

def greedy(dt,gt):
    # Rows are in descending score order. Prefer a free regular target,
    # then permit a reusable class-specific ignored target.
    status=np.zeros((len(dt),10),np.int8)
    if not len(gt) or not len(dt):
        return status
    left=np.maximum(dt[:,None,:2],gt[None,:,:2])
    right=np.minimum((dt[:,:2]+dt[:,2:4])[:,None],(gt[:,:2]+gt[:,2:4])[None])
    common=np.maximum(right-left,0).prod(axis=2)
    da=dt[:,2:4].prod(axis=1)[:,None]
    den=np.where(gt[:,4]==0,da,da+gt[:,2:4].prod(axis=1)-common)
    overlap=common/np.maximum(den,1e-20)
    for j in range(10):
        cut=(10+j)/20
        free=gt[:,4]==1
        ignored=gt[:,4]==0
        for i in np.flatnonzero(overlap.max(axis=1)>=cut):
            valid=np.flatnonzero(free & (overlap[i]>=cut))
            if valid.size:
                best=valid[::-1][np.argmax(overlap[i,valid[::-1]])]
                free[best]=False
                status[i,j]=1
            elif (ignored & (overlap[i]>=cut)).any():
                status[i,j]=-1
    return status

def ap(status,n):
    # Integral of the monotone precision envelope over recall jumps.
    hits=np.flatnonzero(status==1)
    if not len(hits):
        return 0.
    ranks=hits+1
    if (status<0).any():
        ranks=ranks-np.cumsum(status<0)[hits]
    precision=np.arange(1,len(hits)+1)/ranks
    return 100*np.maximum.accumulate(precision[::-1]).sum()/n

def checks():
    a=np.array([[0,0,10,10,1],[2,0,10,10,1]],float)
    assert greedy(a[[0,0]],a)[:,0].tolist()==[1,1]
    a[:,4]=0
    assert (greedy(a,a)==-1).all()
    assert abs(ap(np.array([0,1,-1,1]),2)-200/3)<1e-8
    _,ii=ground("1,1,5,10,0,0",(20,20))
    assert keep(np.array([[1,1,10,10],[2,1,10,10]]),ii).tolist()==[False,True]

def main():
    checks()
    src=root/"c4602530-64ad-47db-919e-330750311300"/"repo"
    extra=root/"6f91b4d4-f0d4-4395-a121-4061af44d323"/"repo"
    plans=np.load(extra/"plans.npz")
    truth=json.load(gzip.open(src/"truth.json.gz"))
    target=Path.cwd()/".pillow"
    subprocess.run(["uv","pip","install","--quiet","--python",sys.executable,"--target",str(target),"pillow==11.3.0"],check=True)
    sys.path.insert(0,str(target))
    from PIL import Image
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,Image.__version__,"cpu")
    print("[config] VisDrone DET toolkit Python port, raw xywh, cap 500 post-ignore, class occurrence and equal weighting, 100 within draws")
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
    assert names==sorted(truth)==list(plans["names"])
    dims={}
    digest=hashlib.sha256()
    for n in names:
        b=z.read(folder+"images/"+n)
        digest.update(b)
        digest.update(truth[n].encode())
        with Image.open(io.BytesIO(b)) as img:
            dims[n]=img.size
    assert digest.hexdigest()=="5ae1de7a8021cf49244e6072fc6ee51e2aa2f22ef12bce6d274a0a7a5cb663f6"
    tmp.close()
    (out/"dims.json").write_text(json.dumps(dims))
    run.step(1)
    run.phase("audit",3*1610+612,"steps")
    done=0
    results=[]
    masks=[np.ones(1610,bool),np.array([n.split('_')[0] not in ("9999938","9999952") for n in names])]
    schedules=np.vstack([np.full(1610,768),plans["fast"],plans["within"]])
    for seed in sources:
        cache={}
        for f in [src/f"pred-{seed}.jsonl.gz",extra/f"other-{seed}.jsonl.gz"]:
            with gzip.open(f,"rt") as stream:
                for line in stream:
                    row=json.loads(line)
                    key=row["image"],row["size"]
                    assert key not in cache
                    cache[key]=np.array(row["boxes"],float).reshape(-1,6)
        assert len(cache)==4830
        packed=[[] for _ in range(10)]
        counts=np.zeros((1610,10),int)
        for i,n in enumerate(names):
            gt,ii=ground(truth[n],dims[n])
            counts[i]=[(gt[:,5]==k).sum() for k in range(1,11)]
            for size in (640,768,896):
                dt=cache.pop((n,size))
                assert np.isfinite(dt).all() and (np.diff(dt[:,4])<=0).all()
                dt[:,2:4]-=dt[:,:2]
                dt=dt[keep(dt,ii)][:500]
                for k in np.unique(dt[:,5]).astype(int):
                    det=dt[dt[:,5]==k]
                    states=greedy(det,gt[gt[:,5]==k+1])
                    packed[k].append((det[:,4].copy(),states,np.full(len(det),i,np.int16),np.full(len(det),size,np.int16)))
            done+=1
            if done%50==0: run.step(done)
        for k,bins in enumerate(packed):
            scores,status,idx,r=[np.concatenate(a) for a in zip(*bins)]
            order=np.argsort(-scores,kind="stable")
            packed[k]=status[order],idx[order],r[order]
        for m,mask in enumerate(masks):
            weights=(counts[mask]>0).sum(axis=0)
            n_gt=counts[mask].sum(axis=0)
            assert (n_gt>0).all()
            matrix=np.empty((102,10,10))
            for j,sizes in enumerate(schedules):
                for k,(status,idx,r) in enumerate(packed):
                    selected=status[mask[idx]&(sizes[idx]==r)]
                    matrix[j,k]=[ap(v,n_gt[k]) for v in selected.T]
                done+=1
                if done%10==0: run.step(done)
            np.savez(out/f"ap-{seed}-{m}.npz",matrix=matrix,weights=weights,targets=n_gt)
            for label,w in [("toolkit",weights),("macro",np.ones(10))]:
                values=np.average(matrix,axis=1,weights=w).mean(axis=1)
                row=dict(seed=seed,subset=m,metric=label,fixed=values[0],fast=values[1],within=values[2:].mean(),vs_fixed=values[1]-values[0],vs_within=values[1]-values[2:].mean())
                results.append(row)
                print("[score]",json.dumps(row))
        (out/"rows.json").write_text(json.dumps(results))
    run.step(done)
    run.phase("summary",1,"audit")
    result={f"{k}-{m}":{v:float(np.mean([r[v] for r in results if r["subset"]==m and r["metric"]==k])) for v in ("fixed","fast","within","vs_fixed","vs_within")} for m in [0,1] for k in ["toolkit","macro"]}
    (out/"summary.json").write_text(json.dumps(result))
    run.step(1,vs_fixed=result["toolkit-0"]["vs_fixed"],vs_within=result["toolkit-0"]["vs_within"])
    print("[result]",json.dumps(result),time.monotonic()-start)
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
