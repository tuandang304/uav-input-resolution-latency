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

def prepare(items):
    # Stable order: image name, then resolution (only one survives), then detector rank.
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    source=np.repeat(np.arange(len(items),dtype=np.int16),[len(a[0]) for a in items])
    target=np.repeat(np.arange(len(items)),[len(a[5]) for a in items])
    packed=[]
    for k in range(10):
        idx=np.flatnonzero(pred[:,1]==k)
        idx=idx[np.argsort(-pred[idx,0],kind='stable')]
        for small in [False,True]:
            labels=(c==k)&gs if small else c==k
            count=np.bincount(target[labels],minlength=len(items))
            for j in range(10):
                if small:
                    ix=idx[sm[idx,j]|(~tp[idx,j]&~mask[idx]&ps[idx])]
                    hit=sm[ix,j]
                else:
                    ix=idx[tp[idx,j]|~mask[idx]]
                    hit=tp[ix,j]
                packed.append((source[ix],np.flatnonzero(hit),count,small))
    return packed

def evaluate(packed,chosen):
    total=[0.,0.]
    for source,pos,count,small in packed:
        n=count@chosen
        assert n>0
        take=chosen[source]
        positions=pos[take[pos]>0]
        if not len(positions):
            continue
        # Only true positives increase recall. A run of false positives between
        # them needs one additional knot at the same recall, with the next envelope.
        rank=np.cumsum(take,dtype=np.int32)[positions]
        reps=take[positions]
        hits=np.arange(1,int(reps.sum())+1)
        rank=np.repeat(rank-reps.cumsum(),reps)+hits
        env=np.maximum.accumulate((hits/rank)[::-1])[::-1]
        gap=np.diff(rank,prepend=0)>1
        rec=np.repeat(hits,2).astype(float)
        rec[::2]-=gap
        precision=np.repeat(env,2)
        curve=np.interp(grid,np.r_[0.,rec/n,len(rank)/n,1.],np.r_[1.,precision,0.,0.])
        total[int(small)]+=np.trapezoid(curve,grid)
    return np.array(total) # sum over 100 class/IoU cells gives AP points

def main():
    src=root/"c4602530-64ad-47db-919e-330750311300"/"repo"
    extra=root/"6f91b4d4-f0d4-4395-a121-4061af44d323"/"repo"
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,"cpu")
    print("[config] matched 825, global and within 100 draws, shared schedules, post hoc accuracy only",src,extra)
    truth=json.load(gzip.open(src/"truth.json.gz"))
    assert truth==json.load(gzip.open(extra/"truth.json.gz"))
    names=sorted(truth)
    plans=np.load(extra/"plans.npz")
    assert list(plans["names"])==names and len(names)==1610
    prefix=np.array([n.split("_")[0] for n in names])
    sizes=np.vstack([plans[k] for k in ["fast","global","within"]])
    assert sizes.shape==(201,1610) and np.isin(sizes,[640,896]).all()
    assert ((sizes==896).sum(axis=1)==825).all() and len(np.unique(sizes,axis=0))==201
    mixed=0
    for g in np.unique(prefix):
        counts=(sizes[:,prefix==g]==896).sum(axis=1)
        assert (counts[101:]==counts[0]).all()
        mixed+=int(0<counts[0]<(prefix==g).sum())
    print("[groups]",len(np.unique(prefix)),mixed)
    parent=np.load(root/"e6a48d14-1b5d-4fee-b3fe-491f3da627f6/repo/paired.npz")
    labels,g=np.unique(prefix,return_inverse=True)
    assert np.array_equal(labels,parent["prefixes"])
    assert list(parent["labels"][:2])==["masked_points","small_points"]
    weights=parent["weights"][4:]
    actual=parent["results"][:,1,4:,:2]
    assert actual.shape==(3,500,2) and weights.shape==(500,61)
    rng=np.random.default_rng(721)
    controls=np.tile(sizes[0],(500,1))
    for k in range(61):
        members=g==k
        for row in controls:
            row[members]=rng.permutation(row[members])
        assert ((controls[:,members]==896).sum(axis=1)==(sizes[0,members]==896).sum()).all()
    output=np.empty_like(actual)
    print("[design] paired weights seed 718, 500 draws, one permutation per group per draw seed 721, repeat same allocation on repeated group")
    run.step(1)
    run.phase("score",1500,"comparisons")
    done=0
    for si,seed in enumerate(sources):
        cache={}
        for file in [src/f"pred-{seed}.jsonl.gz",extra/f"other-{seed}.jsonl.gz"]:
            seen=set()
            with gzip.open(file,"rt") as f:
                for line in f:
                    x=json.loads(line)
                    if x.get("policy")=="fixed":
                        continue
                    n=x["image"]
                    if "policy" in x:
                        assert x["policy"]=="fast" and x["ms"]>0
                        assert sizes[0,names.index(n)]==x["size"]
                    key=(n,x["size"])
                    assert n not in seen and key not in cache and x["size"] in (640,896)
                    seen.add(n)
                    cache[key]=match(truth[n],x["boxes"])
            assert seen==set(names)
        packed=prepare([cache[n,r] for n in names for r in (640,896)])
        for b,(w,plan) in enumerate(zip(weights,controls)):
            mult=w[g].astype(np.int32)
            def score(policy):
                return evaluate(packed,((policy[:,None]==[640,896])*mult[:,None]).ravel())
            output[si,b]=score(plan)
            if b<3 or b%100==0:
                np.testing.assert_allclose(score(sizes[0]),actual[si,b],atol=1e-8,rtol=0)
            if b==0:
                original=compute([cache[n,r] for n,r,m in zip(names,plan,mult) for _ in range(m)])
                np.testing.assert_allclose(output[si,b],[100*original[k] for k in ("masked","small")],atol=1e-8,rtol=0)
                print("[verified]",seed,output[si,b].tolist())
            done+=1
            if done%10==0:
                run.step(done)
        del cache,packed
        np.save(out/f"control-{seed}.npy",output[si])
    run.phase("summary",1,"comparison")
    delta=(actual-output).mean(axis=0)
    assert np.isfinite(delta).all()
    np.savez_compressed(out/"sensitivity.npz",actual=actual,random=output,controls=controls,weights=weights,names=names)
    result=dict(n=len(delta),mean=delta.mean(axis=0).tolist(),percentiles=np.percentile(delta,[2.5,50,97.5],axis=0).tolist(),nonpositive=(delta<=0).sum(axis=0).tolist(),seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(result))
    run.step(1,masked_median=result["percentiles"][1][0],small_median=result["percentiles"][1][1])
    print("[result]",json.dumps(result))
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
