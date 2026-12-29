"""Score cached UAVDT boxes with ignore regions on six held-out training sequences."""
import gzip, json, multiprocessing as mp, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

RUNS={42:"4fcaef7a",137:"d179fc40",2027:"c7b5394b"}
INPUTS=("640","768","800","832","864","896","s768","s896","s1024","s1152")
CLASSES=3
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
    # Columns follow the VisDrone scorer: corners, then a placeholder, then class 1..3.
    g=np.array([[x,y,x+w,y+h,1,c] for x,y,w,h,c in raw["boxes"] if w>0 and h>0],dtype=float).reshape(-1,6)
    ignore=np.array([[x,y,x+w,y+h] for x,y,w,h in raw["ignore"]],dtype=float).reshape(-1,4)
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
        for k in range(CLASSES):
            n=(labels==k).sum()
            if n==0: # absent class or no small target of it
                continue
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
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,"cpu")
    print("[config]",json.dumps(dict(runs=RUNS,inputs=INPUTS,ignore="predictions with over half their area in an ignore region leave the ranking unless matched")))
    run.step(1)
    run.phase("scoring",len(RUNS)*len(INPUTS),"inputs")
    rows=[]
    reference=None
    for seed,run_id in RUNS.items():
        folder=next(root.glob(run_id+"*"))/"kaggle-output"
        truth=json.load(gzip.open(folder/"val_truth.json.gz"))
        reference=reference or truth
        assert truth==reference and len(truth)==840
        names=sorted(truth)
        for p in INPUTS:
            items={}
            with gzip.open(folder/f"val-{p}.jsonl.gz","rt") as f:
                for line in f:
                    x=json.loads(line)
                    items[x["image"]]=match(truth[x["image"]],x["boxes"])
            assert set(items)==set(names)
            row=dict(seed=seed,input=p,**{k:100*v for k,v in compute([items[n] for n in names]).items()})
            row["by_sequence"]={q:100*compute([items[n] for n in names if n.startswith(q)])["masked"] for q in sorted({n[:5] for n in names})}
            rows.append(row)
            print("[policy]",json.dumps(row))
            run.step(len(rows))
    (out/"scores.json").write_text(json.dumps(rows))
    run.phase("summary",1,"table")
    means={p:{k:float(np.mean([r[k] for r in rows if r["input"]==p])) for k in ("masked","masked50","small")} for p in INPUTS}
    for p in INPUTS:
        print("[mean]",p,json.dumps(means[p]),"by sequence",json.dumps({q:round(float(np.mean([r["by_sequence"][q] for r in rows if r["input"]==p])),2) for q in rows[0]["by_sequence"]}))
    (out/"summary.json").write_text(json.dumps(means))
    run.step(1,ap_768=means["768"]["masked"],ap_896=means["896"]["masked"],ap_s1024=means["s1024"]["masked"])
    print("[result]",json.dumps(means))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
