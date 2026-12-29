"""Paired FP16 evaluation of fixed final checkpoints on VisDrone validation images."""
import gzip, io, os, sys, time, json, hashlib, subprocess, random
from pathlib import Path
from orx_run import progress
from revision import revision
from visdrone import DATASET, annotation, download, index_train

os.environ.update(GITHUB_ACTIONS="1", TQDM_DISABLE="1", YOLO_VERBOSE="False", WANDB_MODE="disabled")
SEED = 2027
EPOCHS = 30
start = time.monotonic()
out = Path(os.environ["ORX_OUTPUT_DIR"])
stage = "install"
epoch = 0
run = progress(phase=stage, total=1, unit="environment", interval=0)


def main():
    global stage
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--progress-bar", "off",
                    "ultralytics==8.4.40"], check=True)
    import torch, numpy as np, cv2, ultralytics
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    print(f"[env] commit={revision()} python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name()} count={torch.cuda.device_count()} ultralytics={ultralytics.__version__} cv2={cv2.__version__} numpy={np.__version__}")
    stage = "download"
    run.step(1)
    run.phase(stage, 1, "dataset")
    dataset = DATASET + "/versions/1"
    archive = download(Path("/tmp/visdrone-v1.zip"))
    images = index_train(archive)
    validation = sorted(Path(n) for n in archive.namelist()
                        if n.startswith("VisDrone2019-DET-val/VisDrone2019-DET-val/images/") and n.endswith(".jpg"))
    splits = {"train": images, "val": validation}
    hashes = {"train": set(), "val": set()}
    originals = {}
    data = Path("/tmp/drone")
    digest = hashlib.sha256()
    for split, paths in splits.items():
        assert len(paths) == (6471 if split == "train" else 548)
        for folder in ["images", "labels"]:
            (data/folder/split).mkdir(parents=True, exist_ok=True)
        for p in paths:
            ann = annotation(p)
            source_image = archive.read(str(p))
            labels = archive.read(str(ann))
            digest.update(split.encode()+p.name.encode()+source_image+labels)
            with Image.open(io.BytesIO(source_image)) as im:
                w,h = im.size
            hashes[split].add(hashlib.sha256(source_image).digest())
            if split == "val":
                originals[p.name] = dict(width=w, height=h, annotations=labels.decode("utf-8-sig"))
            rows = []
            for line in labels.decode("utf-8-sig").splitlines():
                x,y,bw,bh,valid,c = map(int, line.split(",")[:6])
                if valid and 1 <= c <= 10 and bw>0 and bh>0:
                    rows.append(f"{c-1} {(x+bw/2)/w} {(y+bh/2)/h} {bw/w} {bh/h}")
            (data/"labels"/split/ann.name).write_text("\n".join(rows))
            (data/"images"/split/p.name).write_bytes(source_image)
    archive.close()
    overlap = len(hashes["train"] & hashes["val"])
    print(f"[data] train={len(images)} val={len(validation)} identical_files={overlap}")
    if overlap:
        raise ValueError("Duplicate image bytes across splits")
    with gzip.open(out/"val_raw.json.gz","wt") as f:
        json.dump(originals, f)
    spec = data/"data.yaml"
    spec.write_text(json.dumps(dict(path=str(data), train="images/train", val="images/val",
        names="pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split())))
    (out/"split.json").write_text(json.dumps({k:[p.name for p in v] for k,v in splits.items()}))
    run.step(1)
    stage = "train"
    run.phase(stage, EPOCHS, "epochs")
    model = YOLO("yolo11n.pt")
    source = model.model.state_dict()
    cfg = dict(data=str(spec), epochs=EPOCHS, batch=8, imgsz=640, seed=SEED, optimizer="SGD",
               lr0=0.01, device=0, amp=True, workers=2, plots=False, verbose=False,
               project=str(out), name="baseline", close_mosaic=5, warmup_epochs=2, nbs=64)
    def begin(t):
        state = t.model.state_dict()
        shared = sum(k in source and v.shape == source[k].shape and torch.equal(v.cpu(),source[k].cpu())
                     for k,v in state.items())
        print("[config]",json.dumps(dict(vars(t.args), weights_hash=hashlib.sha256(Path("yolo11n.pt").read_bytes()).hexdigest(),dataset_id=dataset,sha256=digest.hexdigest(),
              actual_lr=t.optimizer.param_groups[0]["lr"], actual_amp=bool(t.amp)), default=str))
        print(f"[model] params={sum(p.numel() for p in t.model.parameters())} GFLOPs={get_flops(t.model,640)} inherited_equal={shared}")
    def finish(t):
        global epoch
        if epoch == t.epoch+1:
            return
        epoch = t.epoch+1
        loss = float(t.tloss.sum())
        print(f"[epoch {epoch}/{EPOCHS}] loss={loss} metrics={t.metrics} lr={t.optimizer.param_groups[0]['lr']} seconds={time.monotonic()-start:.1f}")
        if not np.isfinite(loss):
            raise ValueError("nonfinite loss")
        run.step(epoch, loss=loss, monitor_ap=float(t.metrics["metrics/mAP50-95(B)"]))
    model.add_callback("on_train_start",begin)
    model.add_callback("on_fit_epoch_end",finish)
    model.train(**cfg)
    checkpoint = model.trainer.last
    stage = "eval"
    run.phase(stage, 2, "sizes")
    records = []
    sizes = [640,896]
    rng = random.Random(SEED)
    rng.shuffle(sizes)
    nets = {}
    metrics = {}
    for size in sizes:
        net = YOLO(str(checkpoint))
        metric = net.val(data=str(spec), imgsz=size, device=0, batch=1, half=True, rect=False,
                         plots=False, verbose=False, workers=0, conf=0.001, iou=0.7, max_det=300)
        metrics[size] = (float(metric.box.map),float(metric.box.map50))
        nets[size] = net

    def detect(frame, size):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        boxes = nets[size].predict(frame,imgsz=size,rect=False,device=0,half=True,verbose=False,
                        conf=0.001,iou=0.7,max_det=300)[0].boxes.cpu()
        torch.cuda.synchronize()
        return 1000*(time.perf_counter()-t0), boxes

    def read(p):
        return cv2.imread(str(data/"images"/"val"/p.name))

    for p in validation[:32]:
        frame = read(p)
        for size in sizes:
            detect(frame,size)
    times = {k: [] for k in sizes}
    order = validation.copy()
    rng.shuffle(order)
    with gzip.open(out/"paired.jsonl.gz","wt") as f:
        for repeat in range(2):
            for idx,p in enumerate(order):
                frame = read(p)
                pair = sizes if (idx+repeat)%2==0 else sizes[::-1]
                for size in pair:
                    ms,boxes = detect(frame,size)
                    times[size].append(ms)
                    item = dict(image=p.name, size=size, repeat=repeat, ms=ms)
                    if repeat==0:
                        item["xyxy_conf_cls"] = boxes.data.tolist()
                    print(json.dumps(item,allow_nan=False),file=f)
    for i,size in enumerate(sorted(sizes),1):
        ap,ap50 = metrics[size]
        record = dict(size=size,ap=ap,ap50=ap50,median_ms=float(np.median(times[size])),
                      p95_ms=float(np.percentile(times[size],95)))
        if not ap:
            print(f"[warning] size={size} zero AP")
        records.append(record)
        run.step(i,**record)
    result = dict(smoke=False, seed=SEED, scoring="Ultralytics diagnostic only", revision=revision(), checkpoint=str(checkpoint), seconds=time.monotonic()-start, measurements=records)
    (out/"summary.json").write_text(json.dumps(result,allow_nan=False))
    print("[result]", json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage={stage} epoch={epoch} error={type(exc).__name__}: {exc}")
        raise
