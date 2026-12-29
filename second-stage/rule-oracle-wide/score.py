"""Frozen rule, random and ground-truth-ranked selection between 512x896 and 576x1024 on test-dev."""
import gzip, json, multiprocessing as mp, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

SEEDS=(42,137,2027)
B=500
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

def image_ap(item):
    """Mean AP over the classes in one image, and the same precision mass summed over objects. Ranks images only."""
    pred,tp,_,mask,_,c,_=item
    aps=[]
    mass=0.
    for k in np.unique(c):
        n=(c==k).sum()
        ix=np.flatnonzero(pred[:,1]==k)
        for j in range(10):
            hit=tp[ix[tp[ix,j]|~mask[ix]],j]
            count=hit.cumsum()
            prec=count/np.arange(1,len(hit)+1)
            env=np.maximum.accumulate(prec[::-1])[::-1]
            aps.append((env*hit).sum()/n)
            mass+=(env*hit).sum()
    return (float(np.mean(aps)) if aps else 0., float(mass))

def load(seed,truth):
    data={p:{} for p in FIXED}
    routed={}
    def add(run_id,file,choose):
        folder=next(root.glob(run_id+"*"))/"repo"
        with gzip.open(folder/f"{file}-{seed}.jsonl.gz","rt") as f:
            for line in f:
                x=json.loads(line)
                key=choose(x)
                if key is None:
                    continue
                assert x["image"] not in data[key]
                data[key][x["image"]]=match(truth[x["image"]],x["boxes"])
                if x.get("policy")=="fast":
                    routed[x["image"]]=x["size"]==896
    for run_id,file in (("c4602530","pred"),("6f91b4d4","other"),("ec94e339","extra"),("9a90789f","extra")):
        add(run_id,file,lambda x:str(x["size"]) if str(x["size"]) in FIXED else None)
    assert all(v.keys()==truth.keys() for v in data.values()) and len(routed)==1610
    return data,routed

FIXED=("640","896","s896","s1024","r1024")
ROUTED=("rule","wide_rule","wide_oracle_quota","wide_oracle_objects")
POLICIES=FIXED+ROUTED
SHUFFLES=20

def work(args):
    seed,truth,names,g,weights=args
    data,routed=load(seed,truth)
    high=np.array([routed[n] for n in names])
    gain,mass=np.array([np.subtract(image_ap(data["s1024"][n]),image_ap(data["s896"][n])) for n in names]).T
    def top(v):
        chosen=np.zeros(len(names),bool)
        chosen[np.argsort(-v,kind="stable")[:high.sum()]]=True
        return chosen
    def mix(small,large,chosen):
        return [data[large if c else small][n] for n,c in zip(names,chosen)]
    choice=dict(rule=("640","896",high),wide_rule=("s896","s1024",high),
                wide_oracle_quota=("s896","s1024",top(gain)),wide_oracle_objects=("s896","s1024",top(mass)))
    out_ap=np.empty((len(POLICIES),len(weights)))
    points={}
    for pi,p in enumerate(POLICIES):
        items=mix(*choice[p]) if p in choice else [data[p][n] for n in names]
        points[p]={k:100*v for k,v in compute(items).items()}
        points[p]["high"]=float(choice[p][2].mean()) if p in choice else None
        table=prepare(items,g)
        for b,w in enumerate(weights):
            out_ap[pi,b]=100*resample(table,w)
            with done.get_lock():
                done.value+=1
        assert abs(out_ap[pi,0]-points[p]["masked"])<1e-8
    rng=np.random.default_rng(722)
    shuffled=[100*compute(mix("s896","s1024",rng.permutation(high)))["masked"] for _ in range(SHUFFLES)]
    return seed,points,out_ap,shuffled

def tail(src,names):
    """Does the slow branch alone predict the rule's p95? High share q puts it at the 1-0.05/q quantile."""
    rows=[]
    for seed in SEEDS:
        with gzip.open(src/f"pred-{seed}.jsonl.gz","rt") as f:
            v=[(x["ms"],x["size"]) for x in map(json.loads,f) if x["policy"]=="fast"]
        t,size=np.array(v).T
        slow,fast=t[size==896],t[size==640]
        q=len(slow)/len(t)
        rows.append(dict(seed=seed,q=q,observed=np.percentile(t,95),predicted=np.quantile(slow,1-.05/q),slow_p95=np.percentile(slow,95),fast_above=float((fast>np.percentile(t,95)).mean())))
        print("[tail]",json.dumps(rows[-1]))
    return rows

def main():
    global done
    src=next(root.glob("c4602530*"))/"repo"
    truth=json.load(gzip.open(src/"truth.json.gz"))
    names=sorted(truth)
    prefixes,g=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    G=len(prefixes)
    assert G==61 and len(names)==1610
    ones=np.ones(G,int)
    subsets=["full","without_9999938","without_9999952","without_both"]
    masks=[ones]+[(~np.isin(prefixes,v)).astype(int) for v in [["9999938"],["9999952"],["9999938","9999952"]]]
    weights=np.vstack([*masks,np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=B)])
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,"cpu")
    print("[config]",json.dumps(dict(bootstrap=B,rng=718,groups=G,images=len(names),seeds=SEEDS,policies=POLICIES,conditional="checkpoints and assignments fixed")))
    run.step(1)
    total=len(SEEDS)*len(POLICIES)*len(weights)
    run.phase("analysis",total,"policy draws")
    ctx=mp.get_context("fork")
    done=ctx.Value("i",0)
    with ctx.Pool(len(SEEDS)) as pool:
        job=pool.map_async(work,[(s,truth,names,g,weights) for s in SEEDS])
        while not job.ready():
            job.wait(20)
            run.step(done.value)
        answers=job.get()
    ap=np.stack([a[2] for a in answers])
    points={a[0]:a[1] for a in answers}
    for v in json.loads((src/"policies.json").read_text()):
        if v["policy"]!="fast":
            continue
        name="rule"
        np.testing.assert_allclose(points[v["seed"]][name]["masked"],100*v["masked"],atol=1e-8)
    np.savez_compressed(out/"bootstrap.npz",ap=ap,weights=weights,prefixes=prefixes,policies=POLICIES,seeds=SEEDS)
    mean=ap.mean(axis=0)
    result=dict(points=points,policies={},versus_rule={},versus_s1024={},versus_wide_rule={},subsets={})
    for i,p in enumerate(POLICIES):
        result["policies"][p]=dict(ap=mean[i,0],small=float(np.mean([points[s][p]["small"] for s in SEEDS])),interval=np.percentile(mean[i,4:],[2.5,97.5]).tolist())
        print("[policy]",p,json.dumps(result["policies"][p]))
        for label,ref in (("versus_rule","rule"),("versus_s1024","s1024"),("versus_wide_rule","wide_rule")):
            r=POLICIES.index(ref)
            d=mean[i]-mean[r]
            result[label][p]=dict(delta=d[0],interval=np.percentile(d[4:],[2.5,97.5]).tolist(),per_seed=(ap[:,i,0]-ap[:,r,0]).tolist())
            if p!=ref:
                print(f"[{label}]",p,json.dumps(result[label][p]))
    for j,name in enumerate(subsets):
        result["subsets"][name]=dict(zip(POLICIES,mean[:,j].tolist()))
        print("[subset]",name,json.dumps(result["subsets"][name]))
    result["shuffled"]={a[0]:a[3] for a in answers}
    print("[shuffled]",json.dumps({k:[float(np.mean(v)),min(v),max(v)] for k,v in result["shuffled"].items()}))
    result["tail"]=tail(src,names)
    (out/"summary.json").write_text(json.dumps(result))
    run.phase("summary",1,"comparison")
    v=result["versus_s1024"]
    run.step(1,wide_rule_minus_s1024=v["wide_rule"]["delta"],wide_oracle_minus_s1024=v["wide_oracle_objects"]["delta"])
    print("[result]",json.dumps(dict(versus_s1024=v,seconds=time.monotonic()-start)))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
