"""UAVDT test sequences played in frame order on a Jetson Orin Nano, static TensorRT 11."""
SMOKE=False

import gc, hashlib, io, json, os, re, shutil, subprocess, sys, time, warnings, zipfile
from http.client import HTTPException
from urllib.request import Request, urlopen
from pathlib import Path
from orx_run import progress

start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
# Network input (height, width). s* drop most padding of 16:9 images;
# other aspect ratios are letterboxed into the same static rectangle.
sizes={**{str(k):(k,k) for k in (640,768,800,832,896)},"s896":(512,896),"s960":(544,960),"s1024":(576,1024)}
routes={"rule":("640","896"),"wide_rule":("s896","s1024")}
policies=[*sizes,*routes]
# Engines take minutes to build, so sessions share them. Keyed by weights and TensorRT version.
store=Path.home()/".cache/uav-resolution-engines"
threshold=4323.00048828125
conf,cap=.001,1000
SLACK=1.05 # camera interval over the measured mean of the square rule, shared by every policy
PACED=("rule","shuffled","800","832","wide_rule")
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
    assert network.num_outputs==1 and network.get_output(0).shape[1]==7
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
    """Every frame of the 20 test sequences as one JPEG blob per sequence, kept on disk between runs."""
    folder=store.parent/"uavdt-test-frames"
    folder.mkdir(exist_ok=True,parents=True)
    index=folder/"index.json"
    if not index.exists():
        with zipfile.ZipFile(io.BufferedReader(Remote(),1<<25)) as z:
            infos=z.infolist()
            test=sorted({m[1] for i in infos if (m:=re.search(r"/M_attr/test/(M\d{4}) ?_attr\.txt$",i.filename))})
            assert len(test)==20
            found={q:[] for q in test}
            for i in infos:
                if (m:=re.search(r"/UAV-benchmark-M/(M\d{4})/img(\d+)\.jpg$",i.filename)) and m[1] in found:
                    found[m[1]].append((int(m[2]),i))
            table={}
            for q in sorted(test,key=lambda q:found[q][0][1].header_offset):
                spans,at=[],0
                with (folder/f"{q}.tmp").open("wb") as f:
                    for k,i in sorted(found[q],key=lambda v:v[1].header_offset):
                        raw=z.read(i)
                        f.write(raw)
                        spans.append((k,at,len(raw)))
                        at+=len(raw)
                (folder/f"{q}.tmp").replace(folder/f"{q}.bin")
                table[q]=sorted(spans)
                print("[download]",q,len(spans),"frames MiB",at>>20,"seconds",round(time.monotonic()-start))
            index.with_suffix(".tmp").write_text(json.dumps(table))
            index.with_suffix(".tmp").replace(index)
    table=json.loads(index.read_text())
    frames=[(q,k) for q in sorted(table) for k,_,_ in table[q]]
    assert len(table)==20 and len(frames)==16592 and all([k for k,_,_ in v]==list(range(1,len(v)+1)) for v in table.values())
    print("[data] frames",len(frames),"index sha256",hashlib.sha256(index.read_bytes()).hexdigest())
    return folder,table

def load(folder,table,wanted):
    """JPEG bytes of the wanted (sequence, frame number) pairs, in that order."""
    files={q:np.memmap(folder/f"{q}.bin",np.uint8,"r") for q in {q for q,_ in wanted}}
    result=[]
    for q,k in wanted:
        _,at,n=table[q][k-1]
        result.append(np.array(files[q][at:at+n]))
    return result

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
    return (elapsed,sizes[name][1],(decoded-t)/1e6,feature,res.speed["inference"],res.speed["postprocess"],len(boxes))

COLUMNS=["total_ms","size","decode_ms","feature_ms","inference_ms","postprocess_ms","boxes"]

def play(nets,policy,frames,interval=None):
    """Service record per frame, plus arrival and completion in ms when frames arrive at a fixed interval."""
    rows=np.empty((len(frames),len(COLUMNS)))
    clock=np.empty((len(frames),2))
    begin=time.perf_counter()
    for i,buf in enumerate(frames):
        if interval:
            due=begin+i*interval/1e3
            while (left:=due-time.perf_counter())>0:
                if left>.002:
                    time.sleep(left-.0015)
        rows[i]=once(nets,buf,policy,conf,cap)
        clock[i]=(i*interval if interval else np.nan),(time.perf_counter()-begin)*1e3
    return rows,clock

def machine(before):
    load_=foreign(before,cpu())
    watts=np.prod([int(p.read_text()) for p in ina])/1e6 if ina else np.nan
    return load_,int((gpu/"cur_freq").read_text())/1e9,int((zone/"temp").read_text())/1000,watts,*memory()

def measure(seed,paths,folder,table,rng,done,rows):
    nets={s:YOLO(str(paths[s]),task="detect") for s in sizes}
    order=[(q,k) for q in sorted(table) for k,_,_ in (table[q][:40] if SMOKE else table[q])]
    seq=np.array([q for q,_ in order])
    where={q:np.flatnonzero(seq==q) for q in sorted(set(seq))}
    warm=load(folder,table,order[:20])
    quiet()
    for j,buf in enumerate(warm):
        for p in policies:
            once(nets,buf,p,conf,cap)
        if j==0:
            for s in sizes:
                predictor=nets[s].predictor
                assert predictor.model.fp16 and not predictor.model.dynamic and not predictor.model.end2end
                assert tuple(predictor.imgsz)==sizes[s] and not predictor.args.rect
            memory(f"seed={seed} engines loaded")
    loads=[]
    # Part 1: each policy plays a whole sequence back to back, in frame order.
    trace=np.full((len(order),len(policies),len(COLUMNS)),np.nan)
    for q in rng.permutation(list(where)):
        frames=load(folder,table,[order[i] for i in where[q]])
        for k in rng.permutation(len(policies)):
            a=cpu()
            trace[where[q],k]=play(nets,policies[k],frames)[0]
            loads.append((q,policies[k],*machine(a)))
            done+=len(frames)
            run.step(done)
        print("[trace]",seed,q,len(frames),round(time.monotonic()-start),"foreign",round(max(v[2] for v in loads[-len(policies):]),2))
    assert np.isfinite(trace).all()
    ms=trace[:,:,0]
    interval=SLACK*ms[:,policies.index("rule")].mean()
    print("[config] seed",seed,"camera interval ms",interval)
    # Part 2: frames arrive at one fixed interval and none is dropped. Each sequence starts with an empty queue.
    shuffled=rng.permutation(len(order))
    paced={p:np.full((len(order),len(COLUMNS)+2),np.nan) for p in PACED}
    for q in rng.permutation(list(where)):
        for p in rng.permutation(PACED):
            ids=shuffled[where[q]] if p=="shuffled" else where[q]
            frames=load(folder,table,[order[i] for i in ids])
            a=cpu()
            paced[p][where[q]]=np.concatenate(play(nets,"rule" if p=="shuffled" else p,frames,interval),1)
            loads.append((q,"paced "+p,*machine(a)))
            done+=len(frames)
            run.step(done)
    load_=np.array([v[2] for v in loads])
    valid=bool(load_.mean()<=1 and np.percentile(load_,95)<=3)
    np.savez(out/f"play-{seed}.npz",sequence=seq,frame=[k for _,k in order],policies=policies,trace=trace,columns=COLUMNS,
        shuffled=shuffled,interval=interval,paced_policies=PACED,paced=np.stack([paced[p] for p in PACED],1),
        paced_columns=[*COLUMNS,"arrival_ms","done_ms"],loads=json.dumps([[str(v[0]),str(v[1]),*map(float,v[2:])] for v in loads]),conf=conf,max_det=cap)
    for k,p in enumerate(policies):
        t=ms[:,k]
        excess={q:float(t[i].mean()-t.mean()) for q,i in where.items()}
        rows.append(dict(seed=seed,policy=p,valid=valid,mean=float(t.mean()),p95=float(np.percentile(t,95)),
            over05=sum(v>.5 for v in excess.values()),over1=sum(v>1 for v in excess.values()),worst=max(excess.values()),
            high=int((trace[:,k,1]==sizes[routes[p][1]][1]).sum()) if p in routes else None))
        print("[policy]",json.dumps(rows[-1]))
    for p in PACED:
        wait=paced[p][:,-1]-paced[p][:,-2]
        rows.append(dict(seed=seed,policy="paced "+p,valid=valid,interval=interval,late=float((wait>2*interval).mean()),
            longest=float(wait.max()),mean=float(paced[p][:,0].mean())))
        print("[policy]",json.dumps(rows[-1]))
    print("[machine]",seed,"valid",valid,"foreign mean/p95",load_.mean(),np.percentile(load_,95),
          "GHz/C min max",min(v[3] for v in loads),max(v[4] for v in loads))
    return done

def main():
    setup()
    session=os.getenv("ORX_RUN_ID","smoke" if SMOKE else "")
    if not session:
        raise ValueError("ORX_RUN_ID required")
    rng=np.random.default_rng(int(hashlib.sha256(session.encode()).hexdigest()[:8],16))
    seeds=[42] if SMOKE else rng.permutation([42,137,2027]).tolist()
    print("[config]",session,"smoke",SMOKE,cfg,(conf,cap),"threshold",threshold,"warmup=20 per policy",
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
    folder,table=dataset()
    if SMOKE:
        table={q:table[q] for q in ("M0208","M1004")}
    run.step(1)
    count=80 if SMOKE else 16592
    total=len(seeds)*count*(len(policies)+len(PACED))
    run.phase("timing",total,"frames")
    rows=[]
    done=0
    for seed in seeds:
        done=measure(seed,paths[seed],folder,table,rng,done,rows)
        gc.collect()
        torch.cuda.empty_cache()
        memory(f"released {seed}")
    run.phase("summary",1,"table")
    if not any(r["valid"] for r in rows):
        raise RuntimeError("no valid checkpoint pass")
    means={}
    for r_ in rows:
        if r_["valid"]:
            for k,v in r_.items():
                if k not in ("seed","policy","valid") and v is not None:
                    means.setdefault(r_["policy"],{}).setdefault(k,[]).append(v)
    means={p:{k:float(np.mean(v)) for k,v in d.items()} for p,d in means.items()}
    result=dict(session=session,smoke=SMOKE,valid_seeds=sorted({r["seed"] for r in rows if r["valid"]}),means=means,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(dict(**result,rows=rows,sha256=hashes)))
    run.step(1,rule_over05=means["rule"]["over05"],wide_over05=means["wide_rule"]["over05"],late_rule=means["paced rule"]["late"],
        late_shuffled=means["paced shuffled"]["late"],late_832=means["paced 832"]["late"],valid=len(result["valid_seeds"]))
    print("[result]",json.dumps(result))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] error={type(exc).__name__}: {exc}",flush=True)
        raise
