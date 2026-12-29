"""Single-GPU RT-DETRv2-S fine-tuning and paired VisDrone resolution evaluation."""
import copy, gzip, hashlib, io, json, math, os, random, subprocess, sys, threading, time
from pathlib import Path
from orx_run import progress
from revision import revision
from visdrone import DATASET, annotation, download, index_train

SMOKE = False
EPOCHS = 2 if SMOKE else 15
BATCH, SEED = 4, 2027
# Half the batches are square, half 16:9 with sides rounded to 32 px.
SQUARE = tuple((s, s) for s in range(480, 897, 32))
WIDE = tuple((round(w*9/16/32)*32, w) for w in range(672, 1153, 32))
SIZES = tuple((s, s) for s in (640, 768, 800, 832, 864, 896)) + (
    (448, 768), (512, 896), (544, 960), (576, 1024), (640, 1152))  # (height, width)
MODEL = "PekingU/rtdetr_v2_r18vd"
REV = "5650961749fa93567c0d46fc7f43ea4f9e914107"
VERSION = "4.57.6"
NAMES = "pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split()
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1", USE_TF="0",
                  USE_FLAX="0", TRANSFORMERS_VERBOSITY="error", TOKENIZERS_PARALLELISM="false")
start = time.monotonic()
stage, epoch, batch = "install", 0, 0


def heartbeat():
    while True:
        time.sleep(180)
        print(f"[heartbeat] stage={stage} epoch={epoch} batch={batch} seconds={time.monotonic()-start:.0f}")


def targets(raw):
    for line in raw.splitlines():
        if line.strip():
            x, y, w, h, valid, c = map(int, line.split(",")[:6])
            if valid == 1 and 1 <= c <= 10 and w > 0 and h > 0:
                yield (x+w/2, y+h/2, w, h, c-1)


def smoke_val(raw):
    # compute() requires even the small-object subset to cover every class.
    cover = {n: {c for _, _, w, h, c in targets(v["annotations"]) if w*h < 1024}
             for n, v in raw.items()}
    missing, chosen = set(range(10)), []
    while missing:
        name = max(cover, key=lambda n: len(missing & cover[n]))
        assert missing & cover[name], missing
        missing -= cover[name]
        chosen.append(name)
    return sorted((chosen + [n for n in raw if n not in chosen])[:16])


def prepare(out):
    from PIL import Image
    digest, raw, hashes = hashlib.sha256(), {}, {}
    with download(Path("/tmp/visdrone-v1.zip")) as archive:
        val = sorted(Path(n) for n in archive.namelist()
                     if n.startswith("VisDrone2019-DET-val/VisDrone2019-DET-val/images/") and n.endswith(".jpg"))
        assert len(val) == len({p.name for p in val}) == 548
        splits = {"train": index_train(archive), "val": val}
        for split, paths in splits.items():
            folder = Path("/tmp/drone") / split
            folder.mkdir(parents=True, exist_ok=True)
            hashes[split] = set()
            for i, p in enumerate(paths):
                image = archive.read(str(p))
                labels = archive.read(str(annotation(p)))
                digest.update(split.encode()+p.name.encode()+image+labels)
                hashes[split].add(hashlib.sha256(image).digest())
                if split == "train" and SMOKE and i >= 64:
                    continue
                (folder/p.name).write_bytes(image)
                text = labels.decode("utf-8-sig")
                if split == "val":
                    with Image.open(io.BytesIO(image)) as im:
                        raw[p.name] = dict(width=im.width, height=im.height, annotations=text)
                else:
                    (folder/annotation(p).name).write_text(text)
    if hashes["train"] & hashes["val"]:
        raise ValueError("Duplicate image bytes across splits")
    if SMOKE:
        raw = {n: raw[n] for n in smoke_val(raw)}
    train = [p.name for p in splits["train"]][:64 if SMOKE else None]
    with gzip.open(out/"val_raw.json.gz", "wt") as f:
        json.dump(raw, f)
    (out/"split.json").write_text(json.dumps(dict(train=train, val=list(raw))))
    return train, raw, digest.hexdigest()


def prepare_test():
    """VisDrone test-dev, checked against the digest used by the YOLO11n runs."""
    from zipfile import ZipFile
    from PIL import Image
    base, digest, raw = "VisDrone2019-DET-test-dev/", hashlib.sha256(), {}
    folder = Path("/tmp/drone/test")
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile("/tmp/visdrone-v1.zip") as archive:
        names = sorted(Path(n).name for n in archive.namelist() if n.startswith(base+"images/") and n.endswith(".jpg"))
        assert len(names) == 1610
        for n in names:
            image = archive.read(base+"images/"+n)
            text = archive.read(base+"annotations/"+Path(n).stem+".txt").decode("utf-8-sig")
            digest.update(image)
            digest.update(text.encode())
            (folder/n).write_bytes(image)
            with Image.open(io.BytesIO(image)) as im:
                raw[n] = dict(width=im.width, height=im.height, annotations=text)
    assert digest.hexdigest() == "5ae1de7a8021cf49244e6072fc6ee51e2aa2f22ef12bce6d274a0a7a5cb663f6"
    if SMOKE:
        raw = {n: raw[n] for n in smoke_val(raw)}
    return raw


def geometry(h, w, size):
    H, W = size
    r = min(H/h, W/w)
    nh, nw = round(h*r), round(w*r)
    top, left = round((H-nh)/2-.1), round((W-nw)/2-.1)
    return r, nh, nw, top, left


def letterbox(frame, size, augment=False):
    h, w = frame.shape[:2]
    r, nh, nw, top, left = geometry(h, w, size)
    x = torch.as_tensor(frame).to("cuda", non_blocking=True).permute(2, 0, 1).float()
    x = torch.nn.functional.interpolate(x[None], (nh, nw), mode="bilinear", align_corners=False)[0]
    x = x.round().div_(255)
    if augment:
        x.mul_(random.uniform(.85, 1.15)).add_(random.uniform(-.05, .05)).clamp_(0, 1)
    x = torch.nn.functional.pad(x, (left, size[1]-nw-left, top, size[0]-nh-top), value=114/255)
    return x, r, top, left


def read_train(name):
    import cv2, numpy as np
    p = Path("/tmp/drone/train") / name
    frame = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    rows = np.asarray(list(targets(p.with_suffix(".txt").read_text())), dtype=np.float32).reshape(-1, 5)
    return frame, rows


def decode_batch(names):
    return [read_train(n) for n in names]


def train_batch(samples, size):
    import numpy as np
    images, labels = [], []
    for frame, rows in samples:
        x, r, top, left = letterbox(frame, size, True)
        boxes = rows[:, :4] * r
        boxes[:, :2] += (left, top)
        boxes /= np.asarray((size[1], size[0])*2, dtype=np.float32)
        if random.random() < .5:
            x = x.flip(2)
            boxes[:, 0] = 1 - boxes[:, 0]
        images.append(x)
        labels.append(dict(boxes=torch.as_tensor(boxes, device="cuda"),
                           class_labels=torch.as_tensor(rows[:, 4], dtype=torch.long, device="cuda")))
    return torch.stack(images), labels


def loss_for(model, pixels, labels):
    with torch.autocast("cuda", dtype=torch.float16):
        y = model.model(pixels, labels=labels)
    # FP32 Hungarian costs. Only matching queries enter the main loss.
    # HF splits the full decoder tensors for auxiliary and denoising losses.
    logits, boxes = y.intermediate_logits.float(), y.intermediate_reference_points.float()
    q = model.config.num_queries
    return model.loss_function(logits[:, -1, -q:], labels, pixels.device, boxes[:, -1, -q:],
                               model.config, logits, boxes, enc_topk_logits=y.enc_topk_logits.float(),
                               enc_topk_bboxes=y.enc_topk_bboxes.float(),
                               denoising_meta_values=y.denoising_meta_values)[0]


def fit(model, ema, names, raw, cfg, checkpoint, run):
    global stage, epoch, batch
    from torch.utils.data import DataLoader, RandomSampler
    loader = DataLoader(names, batch_size=BATCH, sampler=RandomSampler(names),
                        generator=torch.Generator().manual_seed(SEED),  # worker seeds only
                        num_workers=2, collate_fn=decode_batch,
                        persistent_workers=True, multiprocessing_context="spawn")
    groups = [[], []]
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups[int(name.startswith("model.backbone."))].append(p)
    assert all(groups)
    opt = torch.optim.AdamW([dict(params=g, lr=lr) for g, lr in zip(groups, (1e-4, 1e-5))],
                            weight_decay=1e-4)
    total = EPOCHS * len(loader)
    warm = min(500, total//5)
    def factor(i):
        if i < warm:
            return (i+1)/warm
        return .55 + .45*math.cos(math.pi*(i-warm)/(total-warm))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    weights = [t for t in (*model.parameters(), *model.buffers()) if t.is_floating_point()]
    shadow = [t for t in (*ema.parameters(), *ema.buffers()) if t.is_floating_point()]

    def resume():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Incompatible checkpoint")
        for name, obj in objects.items():
            obj.load_state_dict(state[name])
        random.setstate(state["random"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        print(f"[model] resumed_epoch={state['epoch']}")
        return state["epoch"]

    objects = dict(model=model, ema=ema, optimizer=opt, scheduler=schedule, scaler=scaler)
    done = resume() if checkpoint.exists() else 0
    if done:
        run.step(done)
    model.train()
    for epoch in range(done+1, EPOCHS+1):
        stage = "train"
        t0, running, previous = time.monotonic(), 0., schedule.last_epoch
        for batch, samples in enumerate(loader, 1):
            size = (896, 896) if batch == 1 else random.choice(WIDE if random.random() < .5 else SQUARE)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(model, *train_batch(samples, size))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            running += loss.item()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                schedule.step()
                decay = .9999 * (1-math.exp(-schedule.last_epoch/2000))
                with torch.no_grad():
                    torch._foreach_lerp_(shadow, weights, 1-decay)
        if schedule.last_epoch == previous:
            raise ValueError("AMP skipped all updates")
        stage = "save"
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(epoch=epoch, config=cfg, random=random.getstate(), cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(), **{k:v.state_dict() for k,v in objects.items()}), tmp)
        tmp.replace(checkpoint)
        if SMOKE and epoch == 1:
            resume()
        metrics = dict(loss=running/len(loader), lr=schedule.get_last_lr()[0], steps=schedule.last_epoch)
        if epoch % 5 == 0 or SMOKE:
            stage = "monitor"
            metrics["monitor_ap"] = evaluate(ema, raw, None, ((640, 640),))[0]["replay"]
        print(f"[epoch {epoch}/{EPOCHS}] seconds={time.monotonic()-t0:.1f}", json.dumps(metrics))
        run.step(epoch, **metrics)


def detect(net, jpeg, size):
    import cv2
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    t1 = time.perf_counter()
    h, w = frame.shape[:2]
    x, r, top, left = letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size)
    y = net(x[None])
    assert y.enc_outputs_class.shape[1] == sum((size[0]//s)*(size[1]//s) for s in net.config.feat_strides)
    scores, ids = y.logits[0].sigmoid().flatten().topk(300)
    cx, cy, bw, bh = (y.pred_boxes[0, ids//10] * y.pred_boxes.new_tensor((size[1], size[0])*2)).unbind(-1)
    boxes = torch.stack([((cx-bw/2-left)/r).clamp(0, w), ((cy-bh/2-top)/r).clamp(0, h),
                         ((cx+bw/2-left)/r).clamp(0, w), ((cy+bh/2-top)/r).clamp(0, h),
                         scores, ids%10], 1).cpu()
    torch.cuda.synchronize()
    end = time.perf_counter()
    rows = boxes.tolist()
    for row in rows:
        row[-1] = int(row[-1])
    return rows, (end-t0)*1000, (end-t1)*1000


def evaluate(net, raw, out, sizes, run=None, split="val", repeats=2):
    from scorer import match, compute
    rng = random.Random(SEED)
    order, scales = list(raw), list(sizes)
    rng.shuffle(order)
    rng.shuffle(scales)
    predictions = {s:{} for s in sizes}
    times = {s:[] for s in sizes}
    with torch.inference_mode():
        if out:
            for name in list(raw)[:32]:
                jpeg = np.fromfile(Path("/tmp/drone")/split/name, np.uint8)
                for s in scales:
                    detect(net, jpeg, s)
        with gzip.open(out/f"paired-{split}.jsonl.gz", "wt") if out else open(os.devnull, "w") as f:
            for repeat in range(repeats if out else 1):
                for i, name in enumerate(order):
                    jpeg = np.fromfile(Path("/tmp/drone")/split/name, np.uint8)
                    for s in (scales if (i+repeat)%2 == 0 else scales[::-1]):
                        rows, jpeg_ms, ms = detect(net, jpeg, s)
                        if repeat == 0:
                            predictions[s][name] = rows
                        times[s].append((jpeg_ms, ms))
                        if out:
                            print(json.dumps(dict(image=name, size=s[1], height=s[0], repeat=repeat, ms=ms,
                                                  jpeg_ms=jpeg_ms)), file=f)
    records = []
    for i, s in enumerate(sizes, 1):
        pred = predictions[s]
        if out:
            with gzip.open(out/f"{split}-{s[0]}x{s[1]}.jsonl.gz", "wt") as f:
                for name in raw:
                    print(json.dumps(dict(image=name, size=s[1], height=s[0], boxes=pred[name]), allow_nan=False), file=f)
        scores = compute([match(v["annotations"], pred[n]) for n, v in raw.items()])
        median, p95 = np.percentile(times[s], [50, 95], axis=0)
        record = dict(size=s[1], height=s[0], replay=scores["replay"], masked=scores["masked"],
                      median_ms=median[1], p95_ms=p95[1], jpeg_median_ms=median[0], jpeg_p95_ms=p95[0])
        records.append(record)
        if out:
            print(f"[eval {split}]", json.dumps(record))
            run.step(i, **record)
    return records


def main():
    global stage, torch, np
    out = Path(os.environ["ORX_OUTPUT_DIR"])
    out.mkdir(exist_ok=True, parents=True)
    threading.Thread(target=heartbeat, daemon=True).start()
    from orx_run import plan
    phases = json.loads(Path(__file__).with_name("plan.json").read_text())["plan"]
    phases[2]["of"] = EPOCHS
    plan(phases)
    run = progress(phase=stage, total=1, unit="environment", interval=0)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--progress-bar", "off",
                    f"transformers=={VERSION}"], check=True)
    import torch, numpy as np, cv2, transformers
    from transformers import RTDetrV2ForObjectDetection
    assert transformers.__version__ == VERSION
    if not hasattr(np, "trapezoid"):
        np.trapezoid = np.trapz
    cv2.setNumThreads(1)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    print(f"[env] commit={revision()} python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name()} transformers={VERSION} cv2={cv2.__version__} numpy={np.__version__}")
    run.step(1)
    stage = "download"
    run.phase(stage, 1, "dataset")
    names, raw, digest = prepare(out)
    cfg = dict(smoke=SMOKE, epochs=EPOCHS, batch=BATCH, seed=SEED, train=len(names), val=len(raw),
               dataset_id=DATASET+"/versions/1", sha256=digest, model=MODEL, revision=REV,
               transformers=VERSION, classes=NAMES, train_sizes=[*SQUARE, *WIDE], sizes=list(SIZES), amp=True, eval_dtype="float32")
    print("[config]", json.dumps(cfg))
    run.step(1)
    stage = "model"
    net = RTDetrV2ForObjectDetection.from_pretrained(
        MODEL, revision=REV, id2label=dict(enumerate(NAMES)), label2id={n:i for i,n in enumerate(NAMES)},
        ignore_mismatched_sizes=True, eval_size=None, anchor_image_size=None, use_safetensors=True)
    assert net.config.num_labels == 10 and net.config.num_queries == 300
    assert net.config.eval_size is None and net.config.anchor_image_size is None
    print(f"[model] params={sum(p.numel() for p in net.parameters())} backbone={net.config.backbone_config.depths}")
    assert net.model.enc_score_head.out_features == 10 and net.model.denoising_class_embed.num_embeddings == 11
    net.cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    with torch.inference_mode():  # fail before hours of training if an input shape is unsupported
        for s in SIZES:
            detect(ema, np.fromfile(Path("/tmp/drone/val")/next(iter(raw)), np.uint8), s)
    checkpoint = out/"last.pt"
    run.phase("train", EPOCHS, "epochs")
    fit(net, ema, names, raw, cfg, checkpoint, run)
    stage = "reload"
    del net
    ema.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["ema"])
    torch.cuda.empty_cache()
    stage = "eval"
    run.phase(stage, len(SIZES), "sizes")
    records = evaluate(ema, raw, out, SIZES, run)
    stage = "test"
    run.phase(stage, len(SIZES), "sizes")
    tested = evaluate(ema, prepare_test(), out, SIZES, run, "test", 1)
    result = dict(smoke=SMOKE, config=cfg, revision=revision(), checkpoint=str(checkpoint),
                  seconds=time.monotonic()-start, measurements=records, test_dev=tested)
    (out/"summary.json").write_text(json.dumps(result, allow_nan=False))
    print("[result]", json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage={stage} epoch={epoch} batch={batch} error={type(exc).__name__}: {exc}", flush=True)
        raise
