"""VisDrone-VID val and test-dev played in frame order on a Jetson Orin Nano, static TensorRT 11."""
SMOKE=False

import gc, hashlib, io, json, os, re, shutil, subprocess, sys, time, zipfile
from http.client import HTTPException
from urllib.request import Request, urlopen
from pathlib import Path
from orx_run import progress

start=time.monotonic()
run=progress(phase="setup",total=1,interval=0)
out=Path(os.environ.get("ORX_OUTPUT_DIR","."))
# Network input (height, width). s* drop most padding of 16:9 images;
# other aspect ratios are letterboxed into the same static rectangle.
sizes={**{str(k):(k,k) for k in (640,768,896)},"s768":(448,768),"s896":(512,896),"s960":(544,960),"s1024":(576,1024),"s1152":(640,1152)}
policies=[*sizes]
SPLITS={"val":("mtu2006/visdrone-val",1602566838,7,2846),"test":("mtu2006/visdrone-test",2293955679,17,6635)}
# Engines take minutes to build, so sessions share them. Keyed by weights and TensorRT version.
store=Path.home()/".cache/uav-resolution-engines"
conf,cap=.001,500 # the DET toolkit keeps 500 boxes per image
QUIET=.3 # foreign CPU cores tolerated in a timed segment; earlier sessions stayed below 0.05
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

class Remote(io.RawIOBase):
    """Read a versioned Kaggle archive by byte ranges; the endpoint fails transiently."""
    def __init__(self,ref,size):
        self.url=f"https://api.kaggle.com/v1/datasets/download/{ref}?datasetVersionNumber=1"
        self.size,self.pos=size,0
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
    """Every frame as one JPEG blob per sequence, kept on disk between runs. Annotations are copied out, not read."""
    folder=store.parent/"visdrone-vid-frames"
    folder.mkdir(exist_ok=True,parents=True)
    table,split={},{}
    for name,(ref,size,count,total) in SPLITS.items():
        index=folder/f"{name}.json"
        if not index.exists():
            part,found={},{}
            with zipfile.ZipFile(io.BufferedReader(Remote(ref,size),1<<25)) as z:
                for i in z.infolist():
                    if (m:=re.search(r"/sequences/(uav\d+_\d+_v)/(\d+)\.jpg$",i.filename)):
                        found.setdefault(m[1],[]).append((int(m[2]),i))
                    elif (m:=re.search(r"/annotations/(uav\d+_\d+_v)\.txt$",i.filename)):
                        (folder/f"{m[1]}.txt").write_bytes(z.read(i))
                assert len(found)==count and sum(map(len,found.values()))==total
                for q in sorted(found,key=lambda q:found[q][0][1].header_offset):
                    spans,at=[],0
                    with (folder/f"{q}.tmp").open("wb") as f:
                        for k,i in sorted(found[q],key=lambda v:v[1].header_offset):
                            raw=z.read(i)
                            f.write(raw)
                            spans.append((k,at,len(raw)))
                            at+=len(raw)
                    (folder/f"{q}.tmp").replace(folder/f"{q}.bin")
                    part[q]=sorted(spans)
                    print("[download]",name,q,len(spans),"frames MiB",at>>20,"seconds",round(time.monotonic()-start))
            index.with_suffix(".tmp").write_text(json.dumps(part))
            index.with_suffix(".tmp").replace(index)
        part=json.loads(index.read_text())
        assert len(part)==count and all([k for k,_,_ in v]==list(range(1,len(v)+1)) for v in part.values())
        table.update(part)
        split.update({q:name for q in part})
        print("[data]",name,"frames",sum(map(len,part.values())),"index sha256",hashlib.sha256(index.read_bytes()).hexdigest())
    for q in table:
        shutil.copy(folder/f"{q}.txt",out/f"{q}.txt")
    return folder,table,split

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


def idle():
    """Wait until nobody else uses the GPU or the CPU. Another project may be timing on this board."""
    calm=0
    for k in range(2400):
        a=cpu(); busy=[]
        for _ in range(20):
            time.sleep(.5)
            busy.append(int(Path("/sys/devices/platform/gpu.0/load").read_text())/10)
        load=foreign(a,cpu())
        calm=calm+1 if load<=QUIET and np.mean(busy)<=5 else 0
        if k%30==0:
            print("[machine] gate foreign cores",round(load,2),"gpu %",round(float(np.mean(busy)),1))
        if calm==3:
            return
    raise RuntimeError("machine never became quiet")

def once(net,buf,name):
    clock=time.perf_counter_ns
    torch.cuda.synchronize()
    t=clock()
    img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
    decoded=clock()
    res=net.predict(img,imgsz=list(sizes[name]),conf=conf,max_det=cap,**cfg)[0]
    boxes=res.boxes.data.cpu().numpy()
    torch.cuda.synchronize()
    elapsed=(clock()-t)/1e6
    return (elapsed,(decoded-t)/1e6,res.speed["inference"],res.speed["postprocess"]),boxes,img.shape[:2]

COLUMNS=["total_ms","decode_ms","inference_ms","postprocess_ms"]

def measure(seed,paths,folder,table,split,rng,done,rows):
    nets={s:YOLO(str(paths[s]),task="detect") for s in sizes}
    order=[(q,k) for q in sorted(table) for k,_,_ in table[q]]
    seq=np.array([q for q,_ in order])
    where={q:np.flatnonzero(seq==q) for q in sorted(table)}
    idle()
    for j,buf in enumerate(load(folder,table,order[:20])):
        for p in policies:
            once(nets[p],buf,p)
        if j==0:
            for s in sizes:
                predictor=nets[s].predictor
                assert predictor.model.fp16 and not predictor.model.dynamic and not predictor.model.end2end
                assert tuple(predictor.imgsz)==sizes[s] and not predictor.args.rect
            memory(f"seed={seed} engines loaded")
    loads=[]
    trace=np.full((len(order),len(policies),len(COLUMNS)),np.nan)
    shape=np.zeros((len(order),2),int)
    for q in rng.permutation(list(where)):
        frames=load(folder,table,[order[i] for i in where[q]])
        found={}
        for k in rng.permutation(len(policies)):
            p=policies[k]
            for attempt in range(4):
                a=cpu()
                r,b,s=zip(*(once(nets[p],f,p) for f in frames))
                busy=foreign(a,cpu())
                if busy<=QUIET:
                    break
                print("[machine] repeat",seed,q,p,"foreign cores",round(busy,2))
                idle()
            trace[where[q],k]=r
            shape[where[q]]=s
            loads.append((busy,int((gpu/"cur_freq").read_text())/1e9,int((zone/"temp").read_text())/1000,*memory()))
            b_=np.concatenate(b)
            assert b_[:,:4].min()>=0 and b_[:,:4].max()<4095
            found[p]=np.round(b_[:,:4]*16).astype(np.uint16) # corners in 1/16 pixel
            found[p+"_conf"]=b_[:,4].astype(np.float32)
            found[p+"_cls"]=b_[:,5].astype(np.uint8)
            found[p+"_n"]=np.array([len(v) for v in b])
            done+=len(frames)
            run.step(done)
        np.savez_compressed(out/f"boxes-{seed}-{q}.npz",**found)
        print("[trace]",seed,split[q],q,len(frames),round(time.monotonic()-start),"foreign",round(max(v[0] for v in loads[-len(policies):]),2),
              "boxes",round(float(np.mean([found[p+"_n"].mean() for p in policies]))))
    assert np.isfinite(trace).all()
    valid=max(v[0] for v in loads)<=QUIET
    np.savez(out/f"trace-{seed}.npz",sequence=seq,frame=[k for _,k in order],split=[split[q] for q in seq],policies=policies,trace=trace,
        columns=COLUMNS,shape=shape,loads=np.array(loads),conf=conf,max_det=cap)
    val=np.array([split[q]=="val" for q in seq])
    for k,p in enumerate(policies):
        rows.append(dict(seed=seed,policy=p,valid=valid,**{f"{n}_{s}":float(f(trace[m,k,0])) for s,m in (("val",val),("test",~val)) if m.any()
            for n,f in (("mean",np.mean),("p95",lambda v:np.percentile(v,95)))}))
        print("[policy]",json.dumps(rows[-1]))
    print("[machine]",seed,"valid",valid,"foreign max",round(max(v[0] for v in loads),2),"GHz min",min(v[1] for v in loads),"C max",max(v[2] for v in loads))
    return done

def main():
    setup()
    session=os.getenv("ORX_RUN_ID","smoke" if SMOKE else "")
    if not session:
        raise ValueError("ORX_RUN_ID required")
    rng=np.random.default_rng(int(hashlib.sha256(session.encode()).hexdigest()[:8],16))
    seeds=[42] if SMOKE else rng.permutation([42,137,2027]).tolist()
    print("[config]",session,"smoke",SMOKE,cfg,(conf,cap),"sizes",sizes,"valid: foreign cores <=",QUIET,"in every segment")
    idle()
    run.phase("download",1,"archives")
    folder,table,split=dataset()
    if SMOKE:
        table={q:table[q][:40] for q in ("uav0000305_00000_v","uav0000086_00000_v")}
    run.step(1)
    run.phase("engines",len(sizes)*len(seeds),"engines")
    paths={}
    hashes={}
    for j,seed in enumerate(seeds):
        pt=Path("weights")/f"{seed}.pt"
        hashes[seed]=hashlib.sha256(pt.read_bytes()).hexdigest()
        cache=store/f"trt{trt.__version__}-{hashes[seed][:16]}"
        paths[seed]={s:cache/f"{s}.engine" for s in sizes}
        missing=[s for s in sizes if not paths[seed][s].exists()]
        print("[model]",seed,"sha256",hashes[seed],"missing engines",missing)
        assert not missing # built and checked by the VisDrone sessions
        run.step(len(sizes)*(j+1))
    total=len(seeds)*sum(map(len,table.values()))*len(policies)
    run.phase("timing",total,"frames")
    rows=[]
    done=0
    for seed in seeds:
        done=measure(seed,paths[seed],folder,table,split,rng,done,rows)
        gc.collect()
        torch.cuda.empty_cache()
        memory(f"released {seed}")
    run.phase("summary",1,"table")
    good=[r for r in rows if r["valid"]]
    if not good:
        raise RuntimeError("no valid checkpoint pass")
    means={p:{k:float(np.mean([r[k] for r in good if r["policy"]==p])) for k in good[0] if k not in ("seed","policy","valid")} for p in policies}
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.npz"))}
    result=dict(session=session,smoke=SMOKE,valid_seeds=sorted({r["seed"] for r in good}),means=means,seconds=time.monotonic()-start)
    (out/"summary.json").write_text(json.dumps(dict(**result,rows=rows,sha256=hashes,files=files)))
    run.step(1,mean_768=means["768"]["mean_val"],mean_s896=means["s896"]["mean_val"],mean_s1152=means["s1152"]["mean_val"],valid=len(result["valid_seeds"]))
    print("[result]",json.dumps(result))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] error={type(exc).__name__}: {exc}",flush=True)
        raise

