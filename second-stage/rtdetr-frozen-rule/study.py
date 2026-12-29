"""Frozen VisDrone detail rules on RT-DETRv2-S: test-dev AP at equal pixels and composed T4 latency."""
import gzip, json, multiprocessing as mp, os, sys, time
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

SEEDS={42:"bb11a206",137:"390c975e",2027:"069acc8f"}
B=500
DRAWS=20
root=Path.home()/".local/share/openresearch/local-runs"
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
limits=np.linspace(.5,.95,10,dtype=np.float32)
grid=np.linspace(0,1,101)
SHAPES={"640":(640,640),"768":(768,768),"800":(800,800),"832":(832,832),"864":(864,864),"896":(896,896),
    "s768":(448,768),"s896":(512,896),"s960":(544,960),"s1024":(576,1024),"s1152":(640,1152)}
SQUARE=("640","768","800","832","864","896")
WIDE=("s768","s896","s960","s1024","s1152")
FIXED=SQUARE+WIDE
RULES={"rule":("640","896",SQUARE),"wide_rule":("s896","s1024",WIDE)}
POLICIES=FIXED+tuple(RULES)
PIXELS=np.array([SHAPES[p][0]*SHAPES[p][1] for p in FIXED],float)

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

def work(args):
    seed,truth,names,g,weights,high=args
    folder=next(root.glob(SEEDS[seed]+"*"))/"kaggle-output"
    data={}
    for p in FIXED:
        h,w=SHAPES[p]
        with gzip.open(folder/f"test-{h}x{w}.jsonl.gz","rt") as f:
            rows={x["image"]:x["boxes"] for x in map(json.loads,f)}
        assert rows.keys()==truth.keys()
        data[p]=[match(truth[n],rows[n]) for n in names]
    # One timed call per image and input, from JPEG bytes to boxes.
    ms={p:dict() for p in FIXED}
    shape={v:k for k,v in SHAPES.items()}
    with gzip.open(folder/"paired-test.jsonl.gz","rt") as f:
        for x in map(json.loads,f):
            ms[shape[x["height"],x["size"]]][x["image"]]=x["jpeg_ms"]
    ms={p:np.array([v[n] for n in names]) for p,v in ms.items()}
    mix=lambda small,large,c:[data[large if k else small][i] for i,k in enumerate(c)]
    for r,(small,large,_) in RULES.items():
        data[r]=mix(small,large,high)
        ms[r]=np.where(high,ms[large],ms[small])
    said={(x["height"],x["size"]):x["masked"] for x in json.loads((folder/"summary.json").read_text())["test_dev"]}
    ap=np.empty((len(POLICIES),len(weights)))
    points={}
    for i,p in enumerate(POLICIES):
        points[p]={k:100*v for k,v in compute(data[p]).items()}
        if p in SHAPES:
            assert abs(points[p]["masked"]-100*said[SHAPES[p]])<1e-6
        table=prepare(data[p],g)
        for b,w in enumerate(weights):
            ap[i,b]=100*resample(table,w)
            with done.get_lock():
                done.value+=1
        assert abs(ap[i,0]-points[p]["masked"])<1e-8
    rng=np.random.default_rng(718)
    one=np.ones(g.max()+1,int)
    random={r:[100*resample(prepare(mix(s,l,rng.permutation(high)),g),one) for _ in range(DRAWS)] for r,(s,l,_) in RULES.items()}
    lat=np.empty((len(POLICIES),len(weights),2))
    for b,w in enumerate(weights):
        ix=np.repeat(np.arange(len(names)),w[g])
        for i,p in enumerate(POLICIES):
            t=ms[p][ix]
            lat[i,b]=t.mean(),np.percentile(t,95)
    return seed,points,ap,random,lat

def main():
    global done
    src=next(root.glob("c4602530*"))/"repo"
    truth=json.load(gzip.open(src/"truth.json.gz"))
    names=sorted(truth)
    choices=[]
    for s in SEEDS:
        with gzip.open(src/f"pred-{s}.jsonl.gz","rt") as f:
            d={x["image"]:x["size"]==896 for x in map(json.loads,f) if x["policy"]=="fast"}
        choices.append([d[n] for n in names])
    high=np.array(choices[0])
    assert (np.array(choices)==high).all() and high.sum()==825
    prefixes,g=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    G=len(prefixes)
    assert G==61 and len(names)==1610
    weights=np.vstack([np.ones(G,int),np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=B)])
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,"cpu")
    print("[config]",json.dumps(dict(bootstrap=B,rng=718,groups=G,images=len(names),seeds=SEEDS,policies=POLICIES,random_draws=DRAWS)))
    run.step(1)
    run.phase("analysis",len(SEEDS)*len(POLICIES)*len(weights),"policy draws")
    ctx=mp.get_context("fork")
    done=ctx.Value("i",0)
    with ctx.Pool(len(SEEDS)) as pool:
        job=pool.map_async(work,[(s,truth,names,g,weights,high) for s in SEEDS])
        while not job.ready():
            job.wait(20)
            run.step(done.value)
        answers=job.get()
    points={a[0]:a[1] for a in answers}
    ap=np.stack([a[2] for a in answers])
    lat=np.stack([a[4] for a in answers])
    np.savez_compressed(out/"bootstrap.npz",ap=ap,lat=lat,weights=weights,prefixes=prefixes,policies=POLICIES,seeds=list(SEEDS),high=high)
    ci=lambda d:[float(d[0]),*np.percentile(d[1:],[2.5,97.5]).tolist()]
    at={p:i for i,p in enumerate(POLICIES)}
    # The share of large inputs, and so the pixel count, changes with each draw.
    n=np.bincount(g,minlength=G); h=np.bincount(g,weights=high,minlength=G)
    q=(weights@h)/(weights@n)
    result=dict(points=points,policies={},equal_pixels={},equal_mean_p95={},random={},pairs={})
    for p in POLICIES:
        result["policies"][p]=dict(ap=ci(ap[:,at[p]].mean(0)),small=float(np.mean([points[s][p]["small"] for s in SEEDS])),
            mean=float(lat[:,at[p],0,0].mean()),p95=float(lat[:,at[p],0,1].mean()))
        print("[policy]",p,json.dumps(result["policies"][p]))
    for r,(small,large,family) in RULES.items():
        ix=[at[p] for p in family]
        px=PIXELS[ix]
        use=q*PIXELS[at[large]]+(1-q)*PIXELS[at[small]]
        d=np.array([[ap[s,at[r],b]-np.interp(use[b],px,ap[s,ix,b]) for b in range(len(weights))] for s in range(len(SEEDS))])
        result["equal_pixels"][r]=dict(delta=ci(d.mean(0)),per_seed=d[:,0].tolist(),pixels=float(use[0]))
        t=np.array([[lat[s,at[r],b,1]-np.interp(lat[s,at[r],b,0],*lat[s,ix][np.argsort(lat[s,ix,b,0])][:,b].T) for b in range(len(weights))] for s in range(len(SEEDS))])
        result["equal_mean_p95"][r]=dict(delta=ci(t.mean(0)),per_seed=t[:,0].tolist())
        rand=np.array([a[3][r] for a in answers])
        result["random"][r]=dict(mean=float(rand.mean()),rule_minus_random=float(ap[:,at[r],0].mean()-rand.mean()),best_of_mean=float(rand.mean(0).max()))
        for k in ("equal_pixels","equal_mean_p95","random"):
            print(f"[{k}]",r,json.dumps(result[k][r]))
    for a,b in (("s1024","768"),("s896","896"),("s1024","896"),("s1024","864"),("wide_rule","s960"),("wide_rule","s1024"),("rule","768"),("s1024","rule"),("s1024","s1152"),("896","864")):
        d=ap[:,at[a]]-ap[:,at[b]]
        result["pairs"][f"{a}-{b}"]=dict(delta=ci(d.mean(0)),per_seed=d[:,0].tolist())
        print("[pair]",a,"minus",b,json.dumps(result["pairs"][f"{a}-{b}"]))
    (out/"summary.json").write_text(json.dumps(result))
    run.phase("summary",1,"comparison")
    run.step(1,rule_minus_fixed=result["equal_pixels"]["rule"]["delta"][0],wide_rule_minus_fixed=result["equal_pixels"]["wide_rule"]["delta"][0])
    print("[result]",json.dumps(dict(seconds=time.monotonic()-start)))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
