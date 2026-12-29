"""Jetson Orin Nano Super, JPEG bytes to host detections, static TensorRT 11."""
SMOKE=False

import gc, gzip, hashlib, json, os, shutil, subprocess, sys, time, warnings
from contextlib import nullcontext
from pathlib import Path
from orx_run import progress

start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
# Network input (height, width). s* drop most padding of 16:9 images;
# other aspect ratios are letterboxed into the same static rectangle.
sizes={**{str(k):(k,k) for k in (640,768,800,832,864,896)},"s768":(448,768),"s896":(512,896),"s960":(544,960),"s1024":(576,1024),"s1152":(640,1152)}
routes={"rule":("640","896"),"wide_rule":("s896","s1024"),"gain_square":("640","896"),"gain_wide":("s896","s1024")}
# Learned selector: larger input when the predicted gain reaches its validation median.
gain_output={"gain_square":0,"gain_wide":1}
policies=[*sizes,*routes]
# Engines take minutes to build, so sessions share them. Keyed by weights and TensorRT version.
store=Path.home()/".cache/uav-resolution-engines"
threshold=4323.00048828125
settings={"ap":(.001,1000),"deploy":(.25,300)}
cfg=dict(device=0,quantize=16,rect=False,batch=1,iou=.7,verbose=False,save=False)
gpu=Path("/sys/class/devfreq/17000000.gpu")
ina=None

def setup():
    global np, torch, cv2, trt, YOLO, zone, ina, logger
    out.mkdir(exist_ok=True,parents=True)
    os.environ.update(YOLO_CONFIG_DIR=str(Path.cwd()/".yolo"),YOLO_AUTOINSTALL="False",
        YOLO_OFFLINE="True",YOLO_VERBOSE="False",MPLCONFIGDIR=str(Path.cwd()/".mpl"))
    # The venv's pip TensorRT 10.16 shadows JetPack's 11.4; expose only the system package.
    link=Path.cwd()/".trt"/"tensorrt"
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.symlink_to("/usr/lib/python3.12/dist-packages/tensorrt")
    sys.path.insert(0,str(link.parent))
    import numpy as np, torch, cv2, tensorrt as trt, torchvision, ultralytics, onnx
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    from ultralytics.utils.export.engine import get_tensorrt_logger
    logger=get_tensorrt_logger()
    logger.min_severity=trt.Logger.ERROR
    LOGGER.setLevel("ERROR")
    print("[env]",os.getenv("ORX_COMMIT"),sys.executable,sys.version.split()[0],
          *(f"{m.__name__}={m.__version__}" for m in (np,torch,torchvision,cv2,trt,onnx,ultralytics)),
          "cuda",torch.version.cuda,torch.cuda.get_device_name(0))
    assert trt.__version__.startswith("11.") and torch.cuda.is_available()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    for cmd in (["nvpmodel","-q"],["jetson_clocks","--show"]):
        if shutil.which(cmd[0]):
            p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            print("[env]",cmd[0]," ".join(p.stdout.split()))
    low,high=[int((gpu/k).read_text()) for k in ("min_freq","max_freq")]
    print("[env] gpu_Hz min/max",low,high,"locked",low==high)
    zone=next(p for p in Path("/sys/class/thermal").glob("thermal_zone*") if (p/"type").read_text().strip()=="gpu-thermal")
    for label in Path("/sys/bus/i2c/drivers/ina3221").glob("*/hwmon/*/in*_label"):
        if label.read_text().strip()=="VDD_IN":
            channel=label.name[2:-6]
            paths=[label.parent/f"{k}{channel}_input" for k in ("in","curr")]
            if all(os.access(p,os.R_OK) for p in paths):
                ina=paths
                break
    print("[env] VDD_IN",ina)
    run.step(1)

def memory(label=None):
    free,total=torch.cuda.mem_get_info()
    ram={k:int(v.split()[0])*1024 for k,v in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())}
    available=ram["MemAvailable"]
    if label:
        print("[machine]",label,"MiB GPU used/total RAM used/total",*(x>>20 for x in
            (total-free,total,ram["MemTotal"]-available,ram["MemTotal"])))
    if min(free,available)<=2**30:
        raise MemoryError(f"GPU free={free} RAM available={available}")
    return free/2**20,available/2**20

def build(pt,size,path):
    # TRT 11 is strongly typed. Trace in FP16 directly to avoid ModelOpt and
    # preserve half input bindings. Carry Ultralytics metadata into the plan.
    shutil.copyfile(pt,path.with_suffix(".pt"))
    model=YOLO(str(path.with_suffix(".pt")))
    meta={}
    model.add_callback("on_export_end",lambda exporter: meta.update(exporter.metadata))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph=model.export(format="onnx",device=0,imgsz=list(size),quantize=16,batch=1,
                           dynamic=False,nms=None,simplify=False,opset=17,verbose=False)
    assert not meta["end2end"] and not meta["args"].get("nms")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    builder=trt.Builder(logger)
    network=builder.create_network(0)
    parser=trt.OnnxParser(network,logger)
    if not parser.parse_from_file(str(graph)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    assert network.get_input(0).dtype==trt.float16 and tuple(network.get_input(0).shape)==(1,3,*size)
    assert network.num_outputs==1 and network.get_output(0).shape[1]==14
    config=builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,512<<20)
    engine=builder.build_serialized_network(network,config)
    if engine is None:
        raise RuntimeError(f"TensorRT build failed for {pt} {size}")
    header=json.dumps(meta).encode()
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(len(header).to_bytes(4,"little",signed=True))
        f.write(header)
        f.write(engine)
    tmp.replace(path)
    Path(graph).unlink()
    path.with_suffix(".pt").unlink()

def archive(folder):
    """Fetch only one split of the versioned archive into a sparse file."""
    import tempfile,zipfile
    from urllib.request import Request,urlopen
    url="https://api.kaggle.com/v1/datasets/download/hassanmojab/visdrone-det?datasetVersionNumber=1"
    total=1943564983
    tmp=tempfile.TemporaryFile(dir=".")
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

hz=os.sysconf("SC_CLK_TCK")

def cpu():
    """Seconds of CPU used by the whole machine and by this process."""
    v=list(map(int,Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    t=os.times()
    return (sum(v)-v[3]-v[4])/hz,t.user+t.system,time.monotonic()

def foreign(a,b):
    return (b[0]-a[0]-(b[1]-a[1]))/(b[2]-a[2])

def quiet():
    calm=0
    for k in range(360):
        a=cpu(); time.sleep(20); load=foreign(a,cpu())
        calm=calm+1 if load<=1 else 0
        if k%30==0:
            print("[machine] gate foreign cores",round(load,2))
        if calm==3:
            return
    raise RuntimeError("machine never became quiet")

def once(nets,buf,policy,conf,cap):
    clock=time.perf_counter_ns
    torch.cuda.synchronize()
    t=clock()
    img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
    decoded=clock()
    feature=0.
    if policy in routes:
        if policy in gain_output:
            selector,cuts=nets["selector"]
            thumb=cv2.resize(img,(256,144),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
            with torch.inference_mode():
                value=selector(torch.from_numpy(thumb).to("cuda").permute(2,0,1)[None].float()/255)[0,gain_output[policy]].item()
            large=value>=cuts[gain_output[policy]]
        else:
            gray=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
            large=cv2.Laplacian(gray,cv2.CV_32F).var()>=threshold
        name=routes[policy][int(large)]
        feature=(clock()-decoded)/1e6
    else:
        name=policy
    res=nets[name].predict(img,imgsz=list(sizes[name]),conf=conf,max_det=cap,**cfg)[0]
    boxes=res.boxes.data.cpu().numpy()
    torch.cuda.synchronize()
    elapsed=(clock()-t)/1e6
    return (elapsed,sizes[name][1],(decoded-t)/1e6,feature,res.speed["inference"],res.speed["postprocess"],len(boxes)),boxes

def measure(seed,paths,names,images,rng,done,total,rows):
    nets={s:YOLO(str(paths[s]),task="detect") for s in sizes}
    path=Path("weights")/f"gain-{seed}.torchscript"
    meta=json.loads(path.with_suffix(".json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"] and meta["pairs"]==["square","wide"]
    # The network outputs standardized gains, so standardize the cut instead of every prediction.
    cuts=(np.median(list(meta["val"].values()),axis=0)-meta["mean"])/meta["sd"]
    nets["selector"]=(torch.jit.load(str(path),map_location="cuda").eval(),cuts)
    # Generate the laptop's schedule once, replay it unchanged at both thresholds.
    order=[(i,rng.permutation(len(policies))) for i in rng.permutation(len(names))]
    for mode,(conf,cap) in settings.items():
        quiet()
        for j in range(20):
            buf=np.frombuffer(images[names[j%len(names)]],np.uint8)
            for p in policies:
                once(nets,buf,p,conf,cap)
            memory()
            if j==0:
                for s in sizes:
                    predictor=nets[s].predictor
                    assert predictor.model.fp16 and not predictor.model.dynamic and not predictor.model.end2end
                    assert tuple(predictor.imgsz)==sizes[s] and not predictor.args.rect
                memory(f"seed={seed} {mode} engines loaded")
        data=np.empty((len(names),len(policies),7))
        extra=np.empty((len(names),6))
        save=mode=="ap"
        with gzip.open(out/f"boxes-{seed}.jsonl.gz","wt",compresslevel=1) if save else nullcontext() as f:
            for i,indices in order:
                buf=np.frombuffer(images[names[i]],np.uint8)
                saved={}
                a=cpu()
                for k in indices:
                    p=policies[k]
                    data[i,k],boxes=once(nets,buf,p,conf,cap)
                    if save and p not in routes:
                        saved[p]=boxes
                load=foreign(a,cpu())
                watts=np.prod([int(p.read_text()) for p in ina])/1e6 if ina else np.nan
                extra[i]=(load,int((gpu/"cur_freq").read_text())/1e9,int((zone/"temp").read_text())/1000,watts,*memory())
                if save:
                    for p,b in saved.items():
                        print(json.dumps(dict(name=names[i],size=p,boxes=b.tolist()),separators=(",",":"),allow_nan=False),file=f)
                done+=1
                if done%100==0 or done==total:
                    run.step(done)
                if done%500==0:
                    print("[progress]",done,total,round(time.monotonic()-start),"foreign/GHz/C/W",extra[i,:4].round(2).tolist())
        np.savez(out/f"timing-{seed}-{mode}.npz",names=names,policies=policies,data=data,machine=extra,
            columns=["total_ms","size","decode_ms","feature_ms","inference_ms","postprocess_ms","boxes"],
            machine_columns=["foreign_cores","gpu_GHz","gpu_C","VDD_IN_W","gpu_free_MiB","ram_available_MiB"],
            conf=conf,max_det=cap,image_order=[i for i,_ in order],policy_order=[ks for _,ks in order])
        load=extra[:,0]
        valid=bool(load.mean()<=1 and np.percentile(load,95)<=3)
        for k,p in enumerate(policies):
            ms=data[:,k,0]
            rows.append(dict(seed=seed,mode=mode,policy=p,valid=valid,mean=float(ms.mean()),median=float(np.median(ms)),
                p95=float(np.percentile(ms,95)),p99=float(np.percentile(ms,99)),post=float(data[:,k,5].mean()),high=int((data[:,k,1]==sizes[routes[p][1]][1]).sum()) if p in routes else None))
            print("[policy]",json.dumps(rows[-1]))
        print("[machine]",seed,mode,"valid",valid,"foreign mean/p95",load.mean(),np.percentile(load,95),
              "GHz/C/W means",extra[:,1:4].mean(0).round(3).tolist(),"min free MiB",extra[:,4:].min(0).round().tolist())
    return done

def main():
    setup()
    session=os.getenv("ORX_RUN_ID","smoke" if SMOKE else "")
    if not session:
        raise ValueError("ORX_RUN_ID required")
    rng=np.random.default_rng(int(hashlib.sha256(session.encode()).hexdigest()[:8],16))
    seeds=[42] if SMOKE else rng.permutation([42,137,2027]).tolist()
    print("[config]",session,"smoke",SMOKE,cfg,settings,"threshold",threshold,"warmup=20 per policy and mode",
          "valid: mean foreign cores<=1 and p95<=3")
    run.phase("export",len(sizes)*len(seeds),"engines")
    paths={}
    hashes={}
    for j,seed in enumerate(seeds):
        pt=Path("weights")/f"{seed}.pt"
        hashes[seed]=hashlib.sha256(pt.read_bytes()).hexdigest()
        print("[model]",seed,"sha256",hashes[seed])
        folder=store/f"trt{trt.__version__}-{hashes[seed][:16]}"
        folder.mkdir(exist_ok=True,parents=True)
        paths[seed]={s:folder/f"{s}.engine" for s in sizes}
        for k,(size,path) in enumerate(paths[seed].items()):
            print("[model]",seed,size,"cached" if path.exists() else "building")
            if not path.exists():
                build(pt,sizes[size],path)
            gc.collect()
            torch.cuda.empty_cache()
            memory(f"export {seed} {size}")
            run.step(len(sizes)*j+k+1)
    run.phase("download",1,"archive")
    # Keep only compressed JPEGs resident, never the full decoded split.
    with archive("VisDrone2019-DET-test-dev/") as z:
        names,images,truth=testdev(z)
    del truth
    if SMOKE:
        names=names[:8]
        images={n:images[n] for n in names}
    print("[config] compressed JPEGs in RAM MiB",sum(map(len,images.values()))/2**20)
    memory("dataset")
    run.step(1)
    total=len(seeds)*len(names)*len(settings)
    run.phase("timing",total,"images")
    rows=[]
    done=0
    for seed in seeds:
        done=measure(seed,paths[seed],names,images,rng,done,total,rows)
        gc.collect()
        torch.cuda.empty_cache()
        memory(f"released {seed}")
    run.phase("summary",1,"table")
    if len({r["mode"] for r in rows if r["valid"]})<len(settings):
        raise RuntimeError("no valid pass in one of the modes")
    means={m:{p:{k:float(np.mean([r[k] for r in rows if r["mode"]==m and r["policy"]==p and r["valid"]]))
            for k in ("mean","p95")} for p in policies} for m in settings}
    result=dict(session=session,smoke=SMOKE,valid_passes=sum(r["valid"] for r in rows)//len(policies),
                means=means,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(dict(**result,rows=rows,sha256=hashes,settings=settings)))
    run.step(1,rule_mean=means["ap"]["rule"]["mean"],rule_p95=means["ap"]["rule"]["p95"],
        p95_864=means["ap"]["864"]["p95"],p95_s1024=means["ap"]["s1024"]["p95"],deploy_rule_p95=means["deploy"]["rule"]["p95"],
        gain_wide_mean=means["ap"]["gain_wide"]["mean"],gain_wide_p95=means["ap"]["gain_wide"]["p95"],valid=result["valid_passes"])
    print("[result]",json.dumps(result))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] error={type(exc).__name__}: {exc}",flush=True)
        raise
