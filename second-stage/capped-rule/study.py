"""Detail rule with a capped share of large inputs, against fixed inputs at equal p95, for two detectors.

Thresholds are quantiles of the detail score on the 548 validation images, set before test-dev is scored."""
import gzip, json, multiprocessing as mp, os, sys, tempfile, time, zipfile
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import cv2
import numpy as np

SEEDS=(42,137,2027)
SHARES=(.04,.10,.25,.50)
FROZEN=4323.00048828125
B=int(os.environ.get("DRAWS","500"))
MORE=int(os.environ.get("MORE","2000"))
SHUFFLES=20
URL="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
TOTAL=1943564983
root=Path.home()/".local/share/openresearch/local-runs"
jetson=Path.home()/".cache/uav-jetson"
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
limits=np.linspace(.5,.95,10,dtype=np.float32)
grid=np.linspace(0,1,101)
SQUARE=("640","768","800","832","864","896")
WIDE=("s768","s896","s960","s1024","s1152")
FIXED=SQUARE+WIDE
SHAPES=dict(zip(FIXED,((640,640),(768,768),(800,800),(832,832),(864,864),(896,896),(448,768),(512,896),(544,960),(576,1024),(640,1152))))
PAIRS={"square":("640","896",SQUARE),"wide":("s896","s1024",WIDE)}
RT={42:"bb11a206",137:"390c975e",2027:"069acc8f"}
YOLO=(("c4602530","pred",("640","896")),("6f91b4d4","other",("640","896")),("9a90789f","extra",("s896","s1024")))
BASE={"yolo":"1a6269fd","rtdetr":"6c575fae"} # fixed inputs on the same bootstrap draws
CUTS=[f"cap{round(100*s)}" for s in SHARES]+["held4","frozen"] # held4: 4% share on test-dev itself, from its images without labels
POLICIES=[f"{c}_{f}" for f in PAIRS for c in CUTS]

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

def archive(folders):
    """Fetch the byte range of some folders of the versioned archive into a sparse file on disk."""
    from urllib.request import Request,urlopen
    tmp=tempfile.TemporaryFile(dir=Path.cwd())
    def fetch(lo,hi):
        for part in range(lo,hi+1,1<<26):
            end=min(part+(1<<26)-1,hi)
            for attempt in range(6):
                try:
                    with urlopen(Request(URL,headers={"Range":f"bytes={part}-{end}"}),timeout=120) as resp:
                        if resp.headers["Content-Range"]!=f"bytes {part}-{end}/{TOTAL}":
                            raise OSError("wrong range")
                        data=resp.read()
                    if len(data)!=end-part+1:
                        raise OSError("short read")
                    break
                except OSError as exc:
                    print("[download] attempt",attempt+1,type(exc).__name__,exc)
                    if attempt==5:
                        raise
                    time.sleep(10*2**attempt)
            tmp.seek(part)
            tmp.write(data)
    fetch(TOTAL-4194304,TOTAL-1)
    z=zipfile.ZipFile(tmp)
    mine=[i for i in z.infolist() if i.filename.startswith(folders)]
    lo=min(i.header_offset for i in mine)
    hi=min(max(i.header_offset+i.compress_size for i in mine)+65536,TOTAL-1)
    print("[data] fetching",hi-lo+1,"bytes")
    fetch(lo,hi)
    return z,{Path(i.filename).name:i.filename for i in mine if i.filename.endswith(".jpg")}

def detail(z,paths):
    v={}
    for n,p in paths.items():
        img=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),cv2.IMREAD_COLOR)
        v[n]=cv2.Laplacian(cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()
    return v

def boxes(detector,seed,truth,keep):
    data={p:{} for p in keep}
    if detector=="rtdetr":
        folder=next(root.glob(RT[seed]+"*"))/"kaggle-output"
        for p in keep:
            h,w=SHAPES[p]
            with gzip.open(folder/f"test-{h}x{w}.jsonl.gz","rt") as f:
                for x in map(json.loads,f):
                    data[p][x["image"]]=match(truth[x["image"]],x["boxes"])
    else:
        for r,name,have in YOLO:
            with gzip.open(next(root.glob(r+"*"))/"repo"/f"{name}-{seed}.jsonl.gz","rt") as f:
                for x in map(json.loads,f):
                    k=str(x["size"])
                    if k in have and k in keep:
                        assert x["image"] not in data[k]
                        data[k][x["image"]]=match(truth[x["image"]],x["boxes"])
    assert all(v.keys()==truth.keys() for v in data.values())
    return data

def latency(detector,seed,names):
    """Sessions of per-image times for the fixed inputs, and the measured selection time per image."""
    if detector=="rtdetr":
        shape={v:k for k,v in SHAPES.items()}
        ms={p:{} for p in FIXED}
        with gzip.open(next(root.glob(RT[seed]+"*"))/"kaggle-output"/"paired-test.jsonl.gz","rt") as f:
            for x in map(json.loads,f):
                ms[shape[x["height"],x["size"]]][x["image"]]=x["jpeg_ms"]
        return [(np.array([[ms[p][n] for p in FIXED] for n in names]),np.zeros(len(names)))]
    sessions=[]
    for d in sorted(jetson.iterdir()):
        t=np.load(d/f"timing-{seed}-ap.npz")
        order=np.argsort(t["names"])
        assert t["names"][order].tolist()==names and t["policies"][:11].tolist()==list(FIXED)
        x=t["data"][order]
        sessions.append((x[:,:11,0],x[:,11,3]))
    assert len(sessions)==3
    return sessions

def tail(sessions,choice,ix):
    """Mean and p95 averaged over sessions; choice is a column of fixed inputs, or one column per image."""
    v=[]
    for ms,extra in sessions:
        t=ms[np.arange(len(ms)),choice]+extra if np.ndim(choice) else ms[:,choice]
        t=t[ix]
        v.append((t.mean(),np.percentile(t,95)))
    return np.mean(v,0)

def work(args):
    detector,seed,truth,names,g,weights,masks=args
    col={p:i for i,p in enumerate(FIXED)}
    data=boxes(detector,seed,truth,{s for a,b,_ in PAIRS.values() for s in (a,b)})
    ses=latency(detector,seed,names)
    ap=np.empty((len(POLICIES),len(weights)))
    lat=np.empty((len(FIXED)+len(POLICIES),len(weights),2))
    choices=[]
    for i,p in enumerate(POLICIES):
        cut,f=p.split("_")
        a,b,_=PAIRS[f]
        table=prepare([data[b if c else a][n] for n,c in zip(names,masks[cut])],g)
        for k,w in enumerate(weights):
            ap[i,k]=100*resample(table,w)
            with done.get_lock():
                done.value+=1
        choices.append(np.where(masks[cut],col[b],col[a]))
    for k,w in enumerate(weights):
        ix=np.repeat(np.arange(len(names)),w[g])
        for i,c in enumerate([*range(len(FIXED)),*choices]):
            lat[i,k]=tail(ses,c,ix)
    return ap,lat

def robust(args):
    """More draws, one large group left out, and shuffles inside groups, for the frozen rule on RT-DETRv2-S."""
    seed,truth,names,g,weights,high,family=args
    a,b,sizes=PAIRS[family]
    data=boxes("rtdetr",seed,truth,sizes)
    items=lambda c:[data[b if k else a][n] for n,k in zip(names,c)]
    ap=[]
    for v in [*([data[p][n] for n in names] for p in sizes),items(high)]:
        table=prepare(v,g)
        for w in weights:
            ap.append(100*resample(table,w))
            with done.get_lock():
                done.value+=1
    rng=np.random.default_rng(718)
    inside=[]
    for _ in range(SHUFFLES):
        c=high.copy()
        for k in range(g.max()+1):
            j=np.flatnonzero(g==k)
            c[j]=rng.permutation(c[j])
        inside.append(100*resample(prepare(items(c),g),weights[0]))
    return np.array(ap).reshape(len(sizes)+1,-1),inside

def main():
    global done
    print("[env]",os.environ["ORX_COMMIT"],sys.version,np.__version__,cv2.__version__,"cpu")
    truth=json.load(gzip.open(next(root.glob("c4602530*"))/"repo"/"truth.json.gz"))
    names=sorted(truth)
    run.step(1)
    run.phase("download",2,"archives")
    val=detail(*archive(("VisDrone2019-DET-val/VisDrone2019-DET-val/images/",)))
    run.step(1)
    score=detail(*archive(("VisDrone2019-DET-test-dev/images/",)))
    run.step(2)
    assert len(val)==548 and sorted(score)==names
    cuts={c:float(np.quantile(list(val.values()),1-s)) for c,s in zip(CUTS,SHARES)}|{"frozen":FROZEN}
    x=np.array([score[n] for n in names])
    cuts["held4"]=float(np.quantile(x,.96))
    masks={c:x>=t for c,t in cuts.items()}
    with gzip.open(next(root.glob("c4602530*"))/"repo"/"pred-42.jsonl.gz","rt") as f:
        old={r["image"]:r["size"]==896 for r in map(json.loads,f) if r["policy"]=="fast"}
    assert masks["frozen"].tolist()==[old[n] for n in names] and masks["frozen"].sum()==825
    print("[thresholds]",json.dumps({c:dict(threshold=cuts[c],validation=float((np.array(list(val.values()))>=cuts[c]).mean()),test=float(masks[c].mean())) for c in CUTS}))
    prefixes,g=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    G=len(prefixes)
    draw=lambda n:np.vstack([np.ones(G,int),np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=n)])
    weights=draw(B)
    count=np.bincount(g)
    big=np.argsort(-count)[:2]
    more=np.vstack([np.ones(G,int),*[(~np.isin(np.arange(G),b)).astype(int) for b in (big[:1],big[1:],big)],draw(MORE)[1:]])
    print("[config]",json.dumps(dict(bootstrap=B,more=MORE,rng=718,groups=G,largest={prefixes[b]:int(count[b]) for b in big},policies=POLICIES)))
    jobs=[(d,s,truth,names,g,weights,masks) for d in BASE for s in SEEDS]
    extra=[(s,truth,names,g,more,masks["frozen"],f) for s in SEEDS for f in PAIRS]
    run.phase("analysis",len(jobs)*len(POLICIES)*len(weights)+sum(len(PAIRS[e[-1]][2])+1 for e in extra)*len(more),"policy draws")
    ctx=mp.get_context("fork")
    done=ctx.Value("i",0)
    with ctx.Pool(4) as pool:
        one=pool.map_async(work,jobs,chunksize=1)
        two=pool.map_async(robust,extra,chunksize=1)
        while not (one.ready() and two.ready()):
            two.wait(20) if one.ready() else one.wait(20)
            run.step(done.value)
        one,two=one.get(),two.get()
    ci=lambda d:[float(d[0]),*np.percentile(d[1:],[2.5,97.5]).tolist()]
    result=dict(thresholds=cuts,capped={},robust={})
    saved={}
    for n,(d,run_id) in enumerate(BASE.items()):
        z=np.load(next(next(root.glob(run_id+"*")).rglob("bootstrap.npz")))
        assert (z["weights"][:B+1]==weights).all()
        at=z["policies"].tolist().index
        base=z["ap"][:,:,:B+1]
        ap=np.stack([v[0] for v in one[3*n:3*n+3]])
        lat=np.stack([v[1] for v in one[3*n:3*n+3]])
        saved|={d+"_ap":ap,d+"_lat":lat}
        for f,(_,_,sizes) in PAIRS.items():
            old=("rule_square","rule_wide") if d=="yolo" else ("rule","wide_rule")
            np.testing.assert_allclose(ap[:,POLICIES.index("frozen_"+f)],base[:,at(old[f=="wide"])],atol=1e-8)
            ix=[FIXED.index(p) for p in sizes]
            fixed=base[:,[at(p) for p in sizes]]
            for c in CUTS:
                i=POLICIES.index(f"{c}_{f}")
                t=lat[:,len(FIXED)+i]
                def rival(k,y):
                    # Fixed input with the same mean (k=0) or p95 (k=1). Outside the family's range it takes the end value.
                    o=np.zeros((3,B+1))
                    for s in range(3):
                        for b in range(B+1):
                            u=np.argsort(lat[s,ix,b,k])
                            o[s,b]=np.interp(t[s,b,k],lat[s,ix,b,k][u],y[s,:,b][u])
                    return o
                r=dict(ap=float(ap[:,i,0].mean()),share=float(masks[c].mean()),mean=float(t[:,0,0].mean()),p95=float(t[:,0,1].mean()),
                    ap_at_equal_p95=ci((ap[:,i]-rival(1,fixed)).mean(0)),ap_at_equal_mean=ci((ap[:,i]-rival(0,fixed)).mean(0)),
                    p95_at_equal_mean=ci((t[:,:,1]-rival(0,lat[...,1][:,ix])).mean(0)))
                result["capped"][f"{d}_{c}_{f}"]=r
                print("[capped]",d,c,f,json.dumps(r))
    q=(more@np.bincount(g,weights=masks["frozen"]))/(more@count)
    for j,f in enumerate(PAIRS):
        a,b,sizes=PAIRS[f]
        mine=[two[k] for k in range(len(extra)) if extra[k][-1]==f]
        ap=np.stack([m[0] for m in mine])
        px=[SHAPES[p][0]*SHAPES[p][1] for p in sizes]
        use=q*px[sizes.index(b)]+(1-q)*px[sizes.index(a)]
        d=np.array([[ap[s,-1,k]-np.interp(use[k],px,ap[s,:-1,k]) for k in range(len(more))] for s in range(3)]).mean(0)
        inside=np.mean([m[1] for m in mine],0)
        r=dict(delta=ci(np.r_[d[0],d[4:]]),without_largest=float(d[1]),without_second=float(d[2]),without_both=float(d[3]),
            minus_within_group_shuffles=float(ap[:,-1,0].mean()-inside.mean()),best_shuffle=float(inside.max()),rule=float(ap[:,-1,0].mean()))
        result["robust"][f]=r
        print("[robust] rtdetr",f,json.dumps(r))
    np.savez_compressed(out/"capped.npz",weights=weights,prefixes=prefixes,policies=POLICIES,fixed=FIXED,detail=x,names=names,**saved)
    (out/"summary.json").write_text(json.dumps(result))
    run.phase("summary",1,"comparison")
    run.step(1,cap4_equal_p95=result["capped"]["yolo_cap4_wide"]["ap_at_equal_p95"][0],cap50_equal_p95=result["capped"]["yolo_cap50_wide"]["ap_at_equal_p95"][0])
    print("[result]",json.dumps(dict(seconds=time.monotonic()-start)))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
