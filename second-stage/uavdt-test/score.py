"""Fixed inputs and the frozen rules on the 20 official UAVDT test sequences."""
import collections, copy, gzip, hashlib, io, json, os, re, statistics, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.request import Request, urlopen
from pathlib import Path
from orx_run import progress
start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
import numpy as np

RUNS={42:"4fcaef7a",137:"d179fc40",2027:"c7b5394b"}
SPLIT="test" # "held" rehearses on the six held-out training sequences
INPUTS={"640":640,"768":768,"800":800,"832":832,"864":864,"896":896,"s768":[448,768],"s896":[512,896],"s960":[544,960],"s1024":[576,1024],"s1152":[640,1152]}
PIXELS={p:(v*v if isinstance(v,int) else v[0]*v[1])/1e3 for p,v in INPUTS.items()}
FAMILY={"square":("640","768","800","832","864","896"),"wide":("s768","s896","s960","s1024","s1152")}
PAIR={"square":("640","896"),"wide":("s896","s1024")}
# rule: frozen Laplacian threshold. native: width predicted by the selector trained on VisDrone,
# rounded to the nearest input. rank: the rule's two inputs, split at the median of the
# selector's VisDrone validation predictions. gain: the same split by the selector that
# predicts the gain of the larger input. Nothing is fitted on UAVDT.
SELECTOR="9721eb7f"
GAIN="e57e7769"
WIDTH={"square":{640:"640",768:"768",800:"800",832:"832",864:"864",896:"896"},"wide":{768:"s768",896:"s896",1024:"s1024",1152:"s1152"}}
CENTER={"square":768,"wide":960}
ROUTES={("rule" if f=="square" else "wide_rule") if k=="rule" else f"{k}_{f}":(k,f) for f in FAMILY for k in ("rule","native","rank","gain")}
POLICIES=[*INPUTS,*ROUTES]
# Fixed before the test sequences were opened. The measure is car AP, because cars are
# about 95% of the objects and AP averaged over classes is dominated by rare trucks and buses.
# Primary: s1024-768. Secondary: s896-896, non-inferior if the interval stays above MARGIN,
# and each rule against its fixed inputs interpolated at the rule's realized pixel count.
PAIRS=(("s1024","768"),("s896","896"))
# About one sixth of the car AP gained from 640 to 768 on the held-out training sequences.
MARGIN=-.5
# Tail endpoint, also fixed before opening: the p95 each policy would have on the Jetson if it
# sent this share of images to each input. Per-image times without JPEG decoding come from two
# finished sessions on VisDrone (cost depends on the input, not on the dataset), plus the
# measured cost of the frozen rule. The learned selectors are charged the same cost.
# Prediction: a policy sending 5% to 95% of images to its larger input has a higher p95 than
# fixed inputs interpolated at its mean. RT-DETR will not be scored on this test set.
TIMING=("8c9c5883","8fc09a19")
SELECT_MS=1.2
THRESHOLD=4323.00048828125
STRIDE=10
B=1000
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
        if name=="masked":
            result["by_class"]=[float(np.mean(m)) for m in matrix]
            result["car70"]=matrix[0][4] # the UAVDT paper reports AP at IoU 0.70
        result[name+"50"]=float(np.mean(np.array(matrix)[:,0]))
    return result

def prepare(items,groups):
    # Preserve confidence order; replicate each ranked detection by group multiplicity.
    pred,tp,sm,mask,ps,c,gs=[np.concatenate(v) for v in zip(*items)]
    gid=np.repeat(groups,[len(a[0]) for a in items])
    target=np.repeat(groups,[len(a[5]) for a in items])
    packed=[]
    for k in range(CLASSES):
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
    return total/len(packed)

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

class Remote(io.RawIOBase):
    """Read the versioned UAVDT archive by byte ranges; Kaggle's endpoint fails transiently."""
    url="https://api.kaggle.com/v1/datasets/download/ayushkumarsinghreck/uavdt-det-uav-object-car-truck-bus?datasetVersionNumber=1"
    size=7044978630
    pos=0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self,o,w=0):
        self.pos=o+(0,self.pos,self.size)[w]
        return self.pos
    def readinto(self,b):
        if self.pos>=self.size:
            return 0
        end=min(self.pos+len(b),self.size)-1
        for attempt in range(6):
            try:
                with urlopen(Request(self.url,headers={"Range":f"bytes={self.pos}-{end}"}),timeout=60) as resp:
                    if resp.headers["Content-Range"]!=f"bytes {self.pos}-{end}/{self.size}":
                        raise OSError("wrong range")
                    data=resp.read()
                if len(data)!=end-self.pos+1:
                    raise OSError("short read")
                break
            except (OSError,HTTPException) as exc:
                print("[download] attempt",attempt+1,type(exc).__name__,exc)
                if attempt==5:
                    raise
                time.sleep(10*2**attempt)
        b[:len(data)]=data
        self.pos+=len(data)
        return len(data)

def dataset():
    z=zipfile.ZipFile(io.BufferedReader(Remote(),1<<20))
    names=z.namelist()
    test=sorted({m[1] for n in names if (m:=re.search(r"/M_attr/test/(M\d{4}) ?_attr\.txt$",n))})
    assert len(test)==20
    if SPLIT=="held":
        test=["M0101","M0301","M0401","M0605","M1003","M1006"]
    frames=collections.defaultdict(dict)
    for n in names:
        if (m:=re.search(r"/UAV-benchmark-M/(M\d{4})/img(\d+)\.jpg$",n)) and m[1] in test:
            frames[m[1]][int(m[2])]=n
    images,truth={},{}
    chosen=[(q,k) for q in test for k in sorted(frames[q])[::STRIDE]]
    run.phase("download",len(chosen),"images")
    # Each request waits seconds for Kaggle's redirect, so read through eight archive handles.
    local=threading.local()
    def read(name):
        if not hasattr(local,"z"):
            local.z=copy.copy(z)
            local.z._lock=threading.RLock()
            local.z.fp=io.BufferedReader(Remote(),1<<19)
        return local.z.read(name)
    with ThreadPoolExecutor(8) as pool:
        labels=[(q,kind) for q in test for kind in ("gt_whole","gt_ignore")]
        rows={}
        for (q,kind),raw in zip(labels,pool.map(read,[next(n for n in names if n.endswith(f"/GT/{q}_{kind}.txt")) for q,kind in labels])):
            rows[q,kind]=collections.defaultdict(list)
            for line in raw.decode().split():
                v=list(map(int,line.split(",")))
                rows[q,kind][v[0]].append(v[2:6]+([v[8]] if kind=="gt_whole" else []))
        for (q,k),raw in zip(chosen,pool.map(read,[frames[q][k] for q,k in chosen])):
            name=f"{q}_{k:06d}"
            images[name]=raw
            truth[name]=dict(boxes=rows[q,"gt_whole"][k],ignore=rows[q,"gt_ignore"][k])
            if len(images)%20==0 or len(images)==len(chosen):
                run.step(len(images))
    digest=hashlib.sha256()
    for n in sorted(images):
        digest.update(n.encode()+images[n])
    print("[data]",len(images),"images",test,"sha256",digest.hexdigest())
    return images,truth

def selector(torch,cv2,seed,images,names):
    """Prediction for every image, and the frozen validation median, per selector and input family."""
    x=np.stack([cv2.resize(cv2.imdecode(np.frombuffer(images[n],np.uint8),cv2.IMREAD_COLOR),(256,144),interpolation=cv2.INTER_AREA)[:,:,::-1] for n in names])
    def run_net(path):
        net=torch.jit.load(str(path),map_location="cpu").eval()
        with torch.no_grad():
            return np.concatenate([net(torch.from_numpy(b).permute(0,3,1,2).float()/255).numpy() for b in np.array_split(x,len(x)//64+1)])
    size=next(root.glob(SELECTOR+"*"))/"kaggle-output"
    result={}
    for f in FAMILY:
        cut=statistics.median(json.loads((size/f"scores-{f}{seed}.json").read_text()).values())
        result["native",f]=result["rank",f]=run_net(size/f"selector-{f}{seed}.torchscript"),cut
    path=next(next(root.glob(GAIN+"*")).rglob(f"gain-{seed}.torchscript"))
    meta=json.loads(path.with_suffix(".json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"] and meta["pairs"]==list(FAMILY) and len(meta["val"])==548
    value=run_net(path)*meta["sd"]+meta["mean"]
    for j,f in enumerate(FAMILY):
        result["gain",f]=value[:,j],float(np.median([v[j] for v in meta["val"].values()]))
    return result

def tail(chosen):
    """Predicted p95 excess at equal mean, per detector seed, for {policy: {seed: inputs}}."""
    result={}
    for p,by_seed in chosen.items():
        values=[]
        for seed,used in by_seed.items():
            for session in TIMING:
                z=np.load(Path.home()/f".cache/uav-jetson/{session}/timing-{seed}-ap.npz")
                ms=dict(zip(z["policies"].tolist(),(z["data"][:,:,0]-z["data"][:,:,2]).T))
                share=collections.Counter(used)
                pool=np.concatenate([ms[u] for u in share])+SELECT_MS
                weight=np.concatenate([np.full(len(ms[u]),n/len(used)/len(ms[u])) for u,n in share.items()])
                order=np.argsort(pool)
                mean=float(pool@weight)
                p95=float(pool[order][np.searchsorted(weight[order].cumsum(),.95)])
                fixed=FAMILY[ROUTES[p][1]]
                rival=float(np.interp(mean,[ms[u].mean() for u in fixed],[np.percentile(ms[u],95) for u in fixed]))
                values.append(dict(seed=seed,session=session,mean=mean,p95=p95,excess=p95-rival))
        result[p]=dict(rows=values,**{k:float(np.mean([v[k] for v in values])) for k in ("mean","p95","excess")})
        print("[tail]",p,json.dumps({k:v for k,v in result[p].items() if k!="rows"}))
    return result

def assign(policy,high,predicted):
    """The input that a routed policy gives to each image."""
    kind,f=ROUTES[policy]
    if kind=="rule":
        return [PAIR[f][int(c)] for c in high]
    value,cut=predicted[kind,f]
    if kind=="native":
        return [WIDTH[f][min(WIDTH[f],key=lambda w:abs(w-(128*v+CENTER[f])))] for v in value]
    return [PAIR[f][int(c)] for c in value>=cut]

cfg=dict(device="cpu",half=False,rect=False,conf=.001,iou=.7,max_det=1000,verbose=False)

def main():
    torch,ultralytics,cv2=setup(json.dumps(dict(runs=RUNS,inputs=INPUTS,routes=ROUTES,pairs=PAIRS,margin=MARGIN,selector=SELECTOR,gain=GAIN,frontier=FAMILY,split=SPLIT,measure="car AP",threshold=THRESHOLD,stride=STRIDE,bootstrap=B,**cfg)))
    images,truth=dataset()
    names=sorted(images)
    with gzip.open(out/"truth.json.gz","wt") as f:
        json.dump(truth,f)
    detail={}
    for n in names:
        img=cv2.imdecode(np.frombuffer(images[n],np.uint8),cv2.IMREAD_COLOR)
        gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
        detail[n]=float(cv2.Laplacian(gray,cv2.CV_32F).var())
    (out/"detail.json").write_text(json.dumps(detail))
    high={n:v>=THRESHOLD for n,v in detail.items()}
    sequences,g=np.unique([n[:5] for n in names],return_inverse=True)
    share={q:float(np.mean([high[n] for n in names if n[:5]==q])) for q in sequences}
    print("[rule] large-input share",np.mean(list(high.values())),json.dumps(share))
    G=len(sequences)
    weights=np.vstack([np.ones(G,int),np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=B)])
    total=len(RUNS)*len(INPUTS)*len(names)
    run.phase("inference",total,"images")
    done=0
    rows=[]
    ap=np.empty((len(RUNS),len(POLICIES),B+1)) # car AP
    pixels={p:np.empty((len(RUNS),B+1)) for p in ROUTES}
    chosen={p:{} for p in ROUTES}
    drawn=weights@np.bincount(g)
    flags=np.array([high[n] for n in names])
    for si,(seed,run_id) in enumerate(RUNS.items()):
        path=next(root.glob(run_id+"*"))/"kaggle-output/baseline/weights/last.pt"
        net=ultralytics.YOLO(str(path))
        print("[model]",seed,hashlib.sha256(path.read_bytes()).hexdigest())
        matched={p:{} for p in INPUTS}
        with gzip.open(out/f"test-{seed}.jsonl.gz","wt",compresslevel=1) as f:
            for n in names:
                img=cv2.imdecode(np.frombuffer(images[n],np.uint8),cv2.IMREAD_COLOR)
                for p,size in INPUTS.items():
                    b=net.predict(img,imgsz=size,**cfg)[0].boxes.data.numpy().tolist()
                    print(json.dumps(dict(image=n,size=p,boxes=b),allow_nan=False),file=f)
                    matched[p][n]=match(truth[n],b)
                    done+=1
                if done%60==0:
                    run.step(done)
                if done%3000==0:
                    print("[progress]",done,total,round(time.monotonic()-start))
        predicted=selector(torch,cv2,seed,images,names)
        for pi,p in enumerate(POLICIES):
            used=assign(p,flags,predicted) if p in ROUTES else [p]*len(names)
            items=[matched[u][n] for u,n in zip(used,names)]
            if p in ROUTES:
                chosen[p][seed]=used
                pixels[p][si]=weights@np.bincount(g,weights=[PIXELS[u] for u in used])/drawn
            score=compute(items)
            by_class=score.pop("by_class")
            rows.append(dict(seed=seed,policy=p,use=dict(collections.Counter(used)),**{k:100*v for k,v in score.items()},**{k:100*v for k,v in zip(("car","truck","bus"),by_class,strict=True)}))
            print("[policy]",json.dumps(rows[-1]))
            table=prepare(items,g)[:10] # car, ten IoU thresholds
            ap[si,pi]=[100*resample(table,w) for w in weights]
            assert abs(ap[si,pi,0]-rows[-1]["car"])<1e-8
        (out/"scores.json").write_text(json.dumps(rows))
        (out/f"choices-{seed}.json").write_text(json.dumps(dict(names=names,choices={p:v[seed] for p,v in chosen.items()},
            predictions={"_".join(k):dict(value=np.asarray(v).tolist(),cut=float(c)) for k,(v,c) in predicted.items()})))
    run.phase("summary",1,"table")
    mean=ap.mean(0)
    keys=("car","car70","truck","bus","masked","masked50","small")
    means={p:{k:float(np.mean([r[k] for r in rows if r["policy"]==p])) for k in keys} for p in POLICIES}
    result=dict(split=SPLIT,images=len(names),means=means,pairs={},high=float(flags.mean()),share=share)
    def report(name,d,**extra):
        """d has shape seeds x draws; draw 0 is the full set."""
        m=d.mean(0)
        assert np.isfinite(m).all()
        result["pairs"][name]=dict(delta=m[0],interval=np.percentile(m[1:],[2.5,97.5]).tolist(),per_seed=d[:,0].tolist(),**extra)
        print("[pair]",name,json.dumps(result["pairs"][name]))
    at=POLICIES.index
    for a,b in PAIRS:
        report(f"{a}-{b}",ap[:,at(a)]-ap[:,at(b)])
    result["pairs"]["s896-896"]["non_inferior"]=result["pairs"]["s896-896"]["interval"][0]>MARGIN
    for p,(kind,f) in ROUTES.items():
        xs=[PIXELS[x] for x in FAMILY[f]]
        rival=np.array([[np.interp(pixels[p][si,b],xs,[ap[si,at(x),b] for x in FAMILY[f]]) for b in range(B+1)] for si in range(len(RUNS))])
        report(f"{p}-frontier",ap[:,at(p)]-rival,pixels=pixels[p][:,0].tolist())
    result["tail"]=tail(chosen)
    np.savez_compressed(out/"bootstrap.npz",ap=ap,weights=weights,sequences=sequences,policies=POLICIES)
    (out/"summary.json").write_text(json.dumps(result))
    run.step(1,ap_768=means["768"]["car"],ap_s1024=means["s1024"]["car"])
    print("[result]",json.dumps(result))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
