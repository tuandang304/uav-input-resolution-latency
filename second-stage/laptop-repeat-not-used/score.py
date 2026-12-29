"""Gated latency session for five fixed sizes and the frozen rule."""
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

cores={0,2,4,6} # one hardware thread on each P-core of the i5-13500H
hz=os.sysconf("SC_CLK_TCK")

def cpu():
    """Seconds of CPU used by the whole machine and by this process."""
    v=list(map(int,Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    t=os.times()
    return (sum(v)-v[3]-v[4])/hz,t.user+t.system,time.monotonic()

def foreign(a,b):
    return (b[0]-a[0]-(b[1]-a[1]))/(b[2]-a[2])

def main():
    os.sched_setaffinity(0,cores)
    for c in cores:
        assert Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq").exists()
    torch,ultralytics,cv2=setup(f"{cfg} batch=1 FP32 JPEG bytes to boxes, cores {sorted(cores)}, valid pass: mean foreign load<=1 core and p95<=3")
    zone=next(p for p in Path("/sys/class/thermal").glob("thermal_zone*") if (p/"type").read_text().strip()=="x86_pkg_temp")
    session=os.environ["ORX_RUN_ID"]
    rng=np.random.default_rng(int(hashlib.sha256(session.encode()).hexdigest()[:8],16))
    print("[session]",session,time.strftime("%F %T"),"governor",Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
        "epp",Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference").read_text().strip(),
        "ac",[p.read_text().strip() for p in Path("/sys/class/power_supply").glob("*/online")])
    run.phase("download",1,"archive")
    names,images,_=testdev(archive("VisDrone2019-DET-test-dev/"))
    run.step(1)
    run.phase("quiet",1,"machine")
    # Wait for three quiet 20 s windows in a row; give up after two hours.
    calm=0
    for k in range(360):
        a=cpu(); time.sleep(20); load=foreign(a,cpu())
        calm=calm+1 if load<=1 else 0
        if k%15==0:
            print("[gate] foreign cores",round(load,2))
        if calm==3:
            break
    else:
        raise RuntimeError("machine never became quiet")
    run.step(1)
    # Half of the images per checkpoint and session: a session stays near 40 minutes.
    count=805
    policies=["640","768","800","832","864","896","s768","s896","s960","s1024","s1152","rule","wide_rule"]
    fixed=policies[:-2]
    # The same images in every session, so sessions differ only in machine state and order.
    sample=np.random.default_rng(722).permutation(len(names))[:count]
    block=100
    run.phase("timing",3*(count+len(fixed)*block),"steps")
    threshold=4323.00048828125
    def once(net,buf,policy):
        t=time.perf_counter_ns()
        img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
        if policy.endswith("rule"):
            gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
            high=cv2.Laplacian(gray,cv2.CV_32F).var()>=threshold
            size=(1024 if high else 896) if policy=="wide_rule" else (896 if high else 640)
        else:
            size=int(policy.lstrip("s"))
        # s*: one static 16:9 input for every image, the same shape as the Jetson engines.
        shape=[{768:448,896:512,960:544,1024:576,1152:640}[size],size] if policy[0] in "sw" else size
        res=net.predict(img,imgsz=shape,**cfg)[0]
        res.boxes.data.cpu().numpy()
        return (time.perf_counter_ns()-t)/1e6,size,res.speed["inference"],res.speed["postprocess"],len(res.boxes)
    rows=[]
    done=0
    for seed in rng.permutation(list(sources)).tolist():
        net=checkpoint(ultralytics,seed)
        for n in names[:20]:
            for p in policies:
                once(net,np.frombuffer(images[n],np.uint8),p)
        chosen=rng.permutation(sample)
        data=np.empty((count,len(policies),5))
        extra=np.empty((count,3))
        for i,image in enumerate(chosen):
            buf=np.frombuffer(images[names[image]],np.uint8)
            a=cpu()
            for k in rng.permutation(len(policies)):
                data[i,k]=once(net,buf,policies[k])
            extra[i]=(foreign(a,cpu()),
                np.mean([int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text()) for c in cores])/1e6,
                int((zone/"temp").read_text())/1000)
            done+=1
            if done%25==0:
                run.step(done)
            if done%500==0:
                print("[progress]",done,3*(count+len(fixed)*block),round(time.monotonic()-start),"foreign/GHz/C",extra[i].round(2).tolist())
        # One size at a time without switching, to expose any cost of interleaving sizes.
        steady=np.empty((len(fixed),block,5))
        steady_load=np.empty(len(fixed))
        for k in rng.permutation(len(fixed)):
            for i in range(10):
                once(net,np.frombuffer(images[names[chosen[i]]],np.uint8),fixed[k])
            a=cpu()
            for i in range(block):
                steady[k,i]=once(net,np.frombuffer(images[names[chosen[i]]],np.uint8),fixed[k])
            steady_load[k]=foreign(a,cpu())
            done+=block
            run.step(done)
        np.savez(out/f"timing-{seed}.npz",names=[names[i] for i in chosen],policies=policies,data=data,machine=extra,steady=steady,steady_load=steady_load)
        load=np.r_[extra[:,0],steady_load]
        valid=bool(load.mean()<=1 and np.percentile(load,95)<=3)
        for k,p in enumerate(policies):
            ms=data[:,k,0]
            calm=ms[extra[:,0]<=.5]
            rows.append(dict(seed=seed,policy=p,valid=valid,mean=float(ms.mean()),median=float(np.median(ms)),p95=float(np.percentile(ms,95)),p99=float(np.percentile(ms,99)),
                calm=len(calm),calm_p95=float(np.percentile(calm,95)) if len(calm) else None,
                post=float(data[:,k,3].mean()),high=int((data[:,k,1]==(1024 if p=="wide_rule" else 896)).sum()),
                switch_ms=None if p.endswith("rule") else float(data[:block,k,0].mean()-steady[k,:,0].mean())))
            print("[policy]",json.dumps(rows[-1]))
        print("[machine]",seed,"valid",valid,"foreign mean/p95",load.mean().round(3),np.percentile(load,95).round(3),"GHz",extra[:,1].mean().round(2),"C",extra[:,2].mean().round(1),extra[:,2].max())
        (out/"timing.json").write_text(json.dumps(rows))
    run.phase("summary",1,"table")
    result=dict(session=session,valid_passes=sum(r["valid"] for r in rows)//len(policies),
        means={p:{k:float(np.mean([r[k] for r in rows if r["policy"]==p and r["valid"]])) for k in ("mean","p95")} for p in policies} if any(r["valid"] for r in rows) else None,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(result))
    if result["means"] is None:
        raise RuntimeError("no valid pass in this session")
    m=result["means"]
    run.step(1,rule_mean=m["rule"]["mean"],rule_p95=m["rule"]["p95"],p95_864=m["864"]["p95"],p95_s1024=m["s1024"]["p95"],valid=result["valid_passes"])
    print("[result]",json.dumps(result))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage=eval epoch=0 error={type(exc).__name__}: {exc}")
        raise
