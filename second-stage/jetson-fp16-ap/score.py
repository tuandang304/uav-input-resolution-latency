"""Accuracy of the Jetson TensorRT FP16 boxes against the FP32 boxes on VisDrone test-dev."""
import gzip, hashlib, json, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

SEEDS=(42,137,2027)
BOXES=Path.home()/".cache/uav-jetson/8c9c5883"
SHA={42:"aa3149f4f339eee59a6b1e567451b537d15ebecf0bb1f53b6ace6a84dbbcf854",137:"de6a91065c73776de84879b006ed1e1858ef955e7a2589f5ab362d78a2ca2598",2027:"bd4e2ea11cb093a39ad50519fae953e5f0eb250b4bdbf5e0bdab1b89782e0999"}
REFERENCE="1a6269fd" # FP32 scores of the same checkpoints and inputs
NAMES={"rule":"rule_square","wide_rule":"rule_wide"}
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
    print("[env]",os.environ["ORX_COMMIT"],sys.version.split()[0],np.__version__,"cpu")
    truth=json.load(gzip.open(next(root.glob("c4602530*"))/"repo/truth.json.gz"))
    reference=json.loads(next(p for p in next(root.glob(REFERENCE+"*")).rglob("summary.json")).read_text())["points"]
    names=sorted(truth)
    assert len(names)==1610
    run.step(1)
    run.phase("matching",len(SEEDS)*11*1610,"predictions")
    rows=[]
    done=0
    for seed in SEEDS:
        path=BOXES/f"boxes-{seed}.jsonl.gz"
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==SHA[seed]
        timing=np.load(BOXES/f"timing-{seed}-ap.npz")
        order=timing["policies"].tolist()
        where={n:i for i,n in enumerate(timing["names"].tolist())}
        matched={}
        with gzip.open(path,"rt") as f:
            for line in f:
                x=json.loads(line)
                assert x["name"] not in matched.setdefault(x["size"],{})
                matched[x["size"]][x["name"]]=match(truth[x["name"]],x["boxes"])
                done+=1
                if done%500==0:
                    run.step(done)
        assert len(matched)==11 and all(v.keys()==truth.keys() for v in matched.values())
        for policy in [*matched,"rule","wide_rule"]:
            if policy in matched:
                items=[matched[policy][n] for n in names]
            else: # the input the Jetson really used, read back from its timing record
                low,large=("640","896") if policy=="rule" else ("s896","s1024")
                width=timing["data"][:,order.index(policy),1]
                assert set(width)=={int(low.strip("s")),int(large.strip("s"))}
                items=[matched[large if width[where[n]]==width.max() else low][n] for n in names]
            score={k:100*v for k,v in compute(items).items()}
            old=reference[str(seed)][NAMES.get(policy,policy)]
            rows.append(dict(seed=seed,policy=policy,masked=score["masked"],small=score["small"],fp32=old["masked"],delta=score["masked"]-old["masked"]))
            print("[policy]",json.dumps(rows[-1]))
        del matched
    run.phase("summary",1,"table")
    means={p:{k:float(np.mean([r[k] for r in rows if r["policy"]==p])) for k in ("masked","small","fp32","delta")} for p in dict.fromkeys(r["policy"] for r in rows)}
    worst=max(abs(r["delta"]) for r in rows)
    (out/"summary.json").write_text(json.dumps(dict(means=means,rows=rows,worst=worst)))
    run.step(1,largest_change=worst,ap_s1024=means["s1024"]["masked"])
    print("[result]",json.dumps(dict(means=means,worst=worst,seconds=time.monotonic()-start)))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
