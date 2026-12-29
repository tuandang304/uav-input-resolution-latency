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
            packed.append((gid[sel].astype(np.uint8),tp[sel,j],counts))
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

def prepare_small(items,groups):
    # Preserve confidence order; replicate each ranked detection by group multiplicity.
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    gid=np.repeat(groups,[len(a[0]) for a in items])
    target=np.repeat(groups,[len(a[5]) for a in items])
    packed=[]
    for k in range(10):
        ix=np.flatnonzero(pred[:,1]==k)
        ix=ix[np.argsort(-pred[ix,0],kind="stable")]
        counts=np.bincount(target[(c==k)&gs],minlength=groups.max()+1)
        for j in range(10):
            sel=ix[sm[ix,j]|(~tp[ix,j]&~mask[ix]&ps[ix])]
            packed.append((gid[sel].astype(np.uint8),sm[sel,j],counts))
    return packed

def main():
    import csv
    src=root/"c4602530-64ad-47db-919e-330750311300"/"repo"
    truth=json.load(gzip.open(src/"truth.json.gz"))
    names=sorted(truth)
    prefixes,g=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    G=len(prefixes)
    assert G==61 and len(names)==1610
    B=500
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,"cpu")
    print("[config]",src,"paired bootstrap",B,"fixed assignments, seed 718, conditional on checkpoints")
    ones=np.ones(G,int)
    masks=[ones]+[(~np.isin(prefixes,v)).astype(int) for v in [["9999938"],["9999952"],["9999938","9999952"]]]
    weights=np.vstack([*masks,np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=B)])
    labels=["masked_points","small_points","mean_ms","p95_ms","over100_pct","high_pct"]
    results=np.empty((3,2,len(weights),len(labels)))
    ref=json.loads((src/"policies.json").read_text())
    run.step(1)
    run.phase("analysis",6*len(weights),"policy draws")
    bygroup=[]
    for si,seed in enumerate(sources):
        record={}
        with gzip.open(src/f"pred-{seed}.jsonl.gz","rt") as f:
            for line in f:
                x=json.loads(line)
                key=(x["policy"],x["image"])
                assert key not in record
                record[key]=(match(truth[key[1]],x["boxes"]),x["ms"],x["size"])
        assert len(record)==3220
        for pi,p in enumerate(["fixed","fast"]):
            items,t,sizes=zip(*(record[p,n] for n in names))
            t=np.asarray(t)
            high=np.asarray(sizes)==896
            assert high.sum()==825*pi and np.all(t>0)
            for i,prefix in enumerate(prefixes):
                v=t[g==i]
                bygroup.append([seed,p,prefix,len(v),high[g==i].mean(),v.mean(),np.percentile(v,95),(v>100).mean()])
            table=prepare(items,g)
            # Small-object scoring retains matched small targets and unmatched
            # small detections outside ignore regions at each IoU threshold.
            small=prepare_small(items,g)
            for b,w in enumerate(weights):
                a=np.repeat(t,w[g])
                row=results[si,pi,b]
                row[:]=[100*resample(table,w),100*resample(small,w),a.mean(),np.percentile(a,95),100*(a>100).mean(),100*np.average(high,weights=w[g])]
                if b==0:
                    base=next(v for v in ref if v["seed"]==seed and v["policy"]==p)
                    np.testing.assert_allclose(row[:4],[100*base["masked"],100*base["small"],base["mean_ms"],base["p95"]],atol=1e-8)
                    print("[verified]",seed,p,row.tolist())
                step=(si*2+pi)*len(weights)+b+1
                if step%25==0 or b==len(weights)-1:
                    run.step(step)
            del small,table,items
        del record
    with open(out/"groups.csv","w") as f:
        writer=csv.writer(f)
        writer.writerow(["seed","policy","prefix","n","high_fraction","mean_ms","p95_ms","over100_fraction"])
        writer.writerows(bygroup)
    np.savez_compressed(out/"paired.npz",results=results,weights=weights,prefixes=prefixes,labels=labels)
    means=results.mean(axis=0)
    diff=means[1]-means[0]
    summary={}
    for i,name in enumerate(["full","without_9999938","without_9999952","without_both"]):
        summary[name]=dict(n=int(weights[i,g].sum()),fixed=dict(zip(labels,means[0,i])),fast=dict(zip(labels,means[1,i])),delta=dict(zip(labels,diff[i])))
        print("[subset]",name,json.dumps(summary[name]))
    for j,k in enumerate(labels):
        vals=diff[4:,j]
        summary[k]=dict(valid=int(np.isfinite(vals).sum()),interval=np.nanpercentile(vals,[2.5,97.5]).tolist())
    (out/"summary.json").write_text(json.dumps(summary))
    run.phase("summary",1,"comparison")
    run.step(1,ap_delta=diff[0,0],ms_delta=diff[0,2],p95_delta=diff[0,3])
    print("[result]",json.dumps({k:summary[k] for k in labels}),time.monotonic()-start)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
