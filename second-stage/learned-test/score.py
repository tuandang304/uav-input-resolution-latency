"""The learned size selector, the frozen rules and fixed inputs on VisDrone test-dev."""
import gzip, hashlib, json, multiprocessing as mp, os, statistics, sys, time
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
    return total/len(packed)

inputs={"s768":[448,768],"s1152":[640,1152]}
STORED=(("c4602530","pred",("640","768","896")),("6f91b4d4","other",("640","896")),("27c524d4","mid",("800","832")),
    ("ec94e339","extra",("864",)),("9a90789f","extra",("s896","s1024")),("0616b3c2","extra",("s960",)))
SELECTOR="9721eb7f"
PIXELS={**{str(v):v*v/1e3 for v in (640,768,800,832,864,896)},"s768":344.064,"s896":458.752,"s960":522.24,"s1024":589.824,"s1152":737.28}
FAMILY={"square":("640","768","800","832","864","896"),"wide":("s768","s896","s960","s1024","s1152")}
WIDTH={"square":{640:"640",768:"768",800:"800",832:"832",864:"864",896:"896"},"wide":{768:"s768",896:"s896",1024:"s1024",1152:"s1152"}}
CENTER={"square":768,"wide":960}
PAIR={"square":("640","896"),"wide":("s896","s1024")}
FIXED=FAMILY["square"]+FAMILY["wide"]
# rule: frozen Laplacian threshold. native: width predicted by the selector, rounded to the nearest input.
# rank: the rule's two inputs, split at the median of the selector's validation predictions.
# quota: the same two inputs, with the rule's number of large images given to the highest predictions.
ROUTED=tuple(f"{k}_{f}" for f in FAMILY for k in ("rule","native","rank","quota"))
POLICIES=FIXED+ROUTED
LIMIT=int(os.environ.get("LIMIT","0")) # smoke only
B=10 if LIMIT else 500

def infer(torch,ultralytics,cv2,names,images):
    """Boxes at the two missing inputs, and the selector's prediction for every image."""
    folder=next(root.glob(SELECTOR+"*"))/"kaggle-output"
    predicted={}
    done=0
    for seed in sources:
        nets={f:torch.jit.load(str(folder/f"selector-{f}{seed}.torchscript"),map_location="cpu").eval() for f in FAMILY}
        net=checkpoint(ultralytics,seed)
        predicted[seed]={f:{} for f in FAMILY}
        with gzip.open(out/f"extra-{seed}.jsonl.gz","wt",compresslevel=1) as f:
            for n in names:
                img=cv2.imdecode(np.frombuffer(images[n],np.uint8),cv2.IMREAD_COLOR)
                x=torch.from_numpy(cv2.resize(img,(256,144),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
                with torch.no_grad():
                    for k,m in nets.items():
                        predicted[seed][k][n]=m(x).item()
                for size,shape in inputs.items():
                    b=net.predict(img,imgsz=shape,**cfg)[0].boxes.data.numpy()
                    print(json.dumps(dict(image=n,size=size,boxes=b.tolist()),allow_nan=False),file=f)
                    done+=1
                if done%50==0:
                    run.step(done)
                if done%2000==0:
                    print("[progress]",done,round(time.monotonic()-start))
    (out/"predicted.json").write_text(json.dumps(predicted))
    return predicted

def load(seed,truth):
    data={p:{} for p in FIXED}
    routed={}
    files=[(next(root.glob(r+"*"))/"repo"/f"{f}-{seed}.jsonl.gz",keep) for r,f,keep in STORED]
    for path,keep in [*files,(out/f"extra-{seed}.jsonl.gz",tuple(inputs))]:
        with gzip.open(path,"rt") as f:
            for line in f:
                x=json.loads(line)
                key=str(x["size"])
                if key not in keep or x["image"] not in truth:
                    continue
                assert x["image"] not in data[key]
                data[key][x["image"]]=match(truth[x["image"]],x["boxes"])
                if x.get("policy")=="fast":
                    routed[x["image"]]=x["size"]==896
    assert all(v.keys()==truth.keys() for v in data.values()) and routed.keys()==truth.keys()
    return data,routed

def assign(seed,names,routed,predicted):
    """The input that each routed policy gives to each image."""
    high=np.array([routed[n] for n in names])
    folder=next(root.glob(SELECTOR+"*"))/"kaggle-output"
    result={}
    for f in FAMILY:
        value=np.array([predicted[seed][f][n] for n in names])
        cut=statistics.median(json.loads((folder/f"scores-{f}{seed}.json").read_text()).values())
        top=np.zeros(len(names),bool)
        top[np.argsort(-value,kind="stable")[:high.sum()]]=True
        low,large=PAIR[f]
        for k,chosen in (("rule",high),("rank",value>=cut),("quota",top)):
            result[f"{k}_{f}"]=[large if c else low for c in chosen]
        result[f"native_{f}"]=[WIDTH[f][min(WIDTH[f],key=lambda w:abs(w-(128*v+CENTER[f])))] for v in value]
    return result

def work(args):
    seed,truth,names,g,weights,predicted=args
    data,routed=load(seed,truth)
    choice=assign(seed,names,routed,predicted)
    ap=np.empty((len(POLICIES),len(weights)))
    pixels=np.empty_like(ap)
    points={}
    size=weights@np.bincount(g)
    for pi,p in enumerate(POLICIES):
        used=choice.get(p,[p]*len(names))
        items=[data[u][n] for u,n in zip(used,names)]
        points[p]={k:100*v for k,v in compute(items).items()}
        points[p]["use"]={u:used.count(u) for u in sorted(set(used))}
        pixels[pi]=weights@np.bincount(g,weights=[PIXELS[u] for u in used])/size
        table=prepare(items,g)
        for b,w in enumerate(weights):
            ap[pi,b]=100*resample(table,w)
            with done.get_lock():
                done.value+=1
        assert LIMIT or abs(ap[pi,0]-points[p]["masked"])<1e-8
    return seed,points,ap,pixels

def main():
    global done
    torch,ultralytics,cv2=setup(json.dumps(dict(policies=POLICIES,pair=PAIR,selector=SELECTOR,bootstrap=B,rng=718,**cfg)))
    run.phase("download",1,"archive")
    names,images,truth=testdev(archive("VisDrone2019-DET-test-dev/"))
    if LIMIT:
        names=names[::len(names)//LIMIT]
        truth={n:truth[n] for n in names}
    run.step(1)
    run.phase("inference",len(sources)*len(inputs)*len(names),"images")
    predicted=infer(torch,ultralytics,cv2,names,images)
    prefixes,g=np.unique([n.split("_")[0] for n in names],return_inverse=True)
    G=len(prefixes)
    assert LIMIT or G==61
    weights=np.vstack([np.ones(G,int),np.random.default_rng(718).multinomial(G,np.full(G,1/G),size=B)])
    total=len(sources)*len(POLICIES)*len(weights)
    run.phase("analysis",total,"policy draws")
    ctx=mp.get_context("fork")
    done=ctx.Value("i",0)
    with ctx.Pool(len(sources)) as pool:
        job=pool.map_async(work,[(s,truth,names,g,weights,predicted) for s in sources])
        while not job.ready():
            job.wait(20)
            run.step(done.value)
        answers=job.get()
    points={a[0]:a[1] for a in answers}
    ap=np.stack([a[2] for a in answers])
    pixels=np.stack([a[3] for a in answers])
    np.savez_compressed(out/"bootstrap.npz",ap=ap,pixels=pixels,weights=weights,prefixes=prefixes,policies=POLICIES)
    if not LIMIT: # stored boxes must reproduce the published scores
        for p,v in (("896",15.91),("s1024",16.31),("rule_square",14.77),("rule_wide",16.01)):
            assert abs(ap[:,POLICIES.index(p),0].mean()-v)<.01,(p,ap[:,POLICIES.index(p),0])
    result=dict(points=points,policies={},versus_frontier={},versus_rule={},versus_largest={})
    def pair(d):
        m=d.mean(0)
        ok=m[1:][np.isfinite(m[1:])]
        return dict(delta=m[0],interval=np.percentile(ok,[2.5,97.5]).tolist(),per_seed=d[:,0].tolist())
    at=POLICIES.index
    for p in POLICIES:
        i=at(p)
        result["policies"][p]=dict(ap=ap[:,i,0].mean(),kpixels=pixels[:,i,0].mean(),small=float(np.mean([points[s][p]["small"] for s in sources])),use=[points[s][p]["use"] for s in sources])
        print("[policy]",p,json.dumps(result["policies"][p]))
    for f,sizes in FAMILY.items():
        xs=[PIXELS[s] for s in sizes]
        for k in ("rule","native","rank","quota"):
            p=f"{k}_{f}"
            i=at(p)
            # One fixed input using as many pixels, interpolated within the same draw.
            rival=np.array([[np.interp(pixels[s,i,b],xs,ap[s,[at(z) for z in sizes],b]) for b in range(B+1)] for s in range(len(sources))])
            result["versus_frontier"][p]=pair(ap[:,i]-rival)
            result["versus_rule"][p]=pair(ap[:,i]-ap[:,at(f"rule_{f}")])
            result["versus_largest"][p]=pair(ap[:,i]-ap[:,at(sizes[-1])])
            for name in ("versus_frontier","versus_rule","versus_largest"):
                print(f"[{name}]",p,json.dumps(result[name][p]))
    (out/"summary.json").write_text(json.dumps(result))
    run.phase("summary",1,"table")
    run.step(1,quota_minus_rule=result["versus_rule"]["quota_wide"]["delta"],rank_minus_fixed=result["versus_frontier"]["rank_wide"]["delta"])
    print("[done] seconds",round(time.monotonic()-start))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
