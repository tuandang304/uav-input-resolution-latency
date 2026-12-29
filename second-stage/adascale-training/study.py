"""Out-of-fold AdaScale adaptation for VisDrone still images (Chin et al., §3).

YOLO11n has no proposals, RoI classifier or background class. Use all decoded
dense boxes before NMS, without a score cutoff, matching each independently
to its highest-IoU GT above 0.5 (multiple predictions per GT allowed). Keep
the paper's foreground rule instead of YOLO's task-aligned soft assignment.
Use one-hot sigmoid BCE over ten logits and CIoU + distribution focal loss
on the anchor point's grid, with YOLO gains, unit foreground weights and no
batch denominator. DFL distances saturate at the head's representable limits.
Compare equal-count sums, breaking ties toward smaller squares (including
all-zero sums if any scale has no matches). Empty GT has no target.

Label two families of static inputs from the same passes: square letterboxes
and 16:9 letterboxes. Each family gets its own label and its own selectors.
Use single-scale fold detectors. An independent RGB CNN sees the current still before detection,
so it learns absolute normalized size instead of a next-frame scale ratio.
Full estimate on one T4: ~52 min total training at parent throughput, ~35
min for 64,710 label passes at the smoke's 0.03 s, ~30 min setup and CNNs.
"""
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from orx_run import progress
from revision import revision
from visdrone import DATASET, annotation, download, index_train

SMOKE = False
FAMILIES = {"square": tuple((s, s) for s in (640, 768, 800, 832, 864, 896)),
            "wide": ((448, 768), (512, 896), (576, 1024), (640, 1152))}  # (height, width)
SIZES = tuple(s for f in FAMILIES.values() for s in f)
CENTER = dict(square=768, wide=960)  # regression target is (width - center) / 128
SEEDS = (42, 137, 2027)
EPOCHS = 1 if SMOKE else 30
START = time.monotonic()
stage = "install"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(name, obj):
    (out / name).write_text(json.dumps(obj, allow_nan=False, sort_keys=True))


def phase(name, total, unit):
    global stage
    stage = name
    print(f"[config] stage={name} total={total} unit={unit}")
    run.phase(name, total, unit)


def heartbeat():
    while True:
        time.sleep(180)
        print(f"[eval] heartbeat stage={stage} elapsed_s={time.monotonic()-START:.0f}")


def partition(paths, smoke):
    groups = {}
    for p in sorted(paths):
        groups.setdefault(p.name.split("_")[0], []).append(p)
    order = sorted(groups, key=lambda g: sha(("fold42/" + g).encode()))
    if smoke:
        order = order[:32]
        groups = {g: groups[g][:2] for g in order}
    # Greedy largest group first, stable hash order for equal sizes.
    folds = [[], []]
    for g in sorted(order, key=lambda g: -len(groups[g])):
        min(folds, key=len).extend(groups[g])
    stop = sorted(order, key=lambda g: sha(("stop42/" + g).encode()))[:max(1, round(len(order)/10))]
    return folds, stop


def prepare():
    from PIL import Image
    import io

    for attempt in range(6):
        try:
            archive = download(DATA / "visdrone-v1.zip")
            break
        except (OSError, ValueError) as exc:  # Kaggle's endpoint fails transiently
            if attempt == 5:
                raise
            print(f"[env] dataset {type(exc).__name__}: {exc}, retry={attempt+1}")
            time.sleep(10 * 2**attempt)
    with archive:
        folds, stop = partition(index_train(archive), SMOKE)
        val = sorted(Path(n) for n in archive.namelist()
                     if n.startswith("VisDrone2019-DET-val/VisDrone2019-DET-val/images/") and n.endswith(".jpg"))
        assert len(val) == len(set(p.name for p in val)) == 548
        if SMOKE:
            val = val[:8]
        manifest = {"early_stop_groups": stop}
        train_hashes = set()
        for key, paths in zip(("fold0", "fold1", "val"), [*folds, val]):
            base = DATA / "images" / key
            labels = DATA / "labels" / key
            for d in (base, labels):
                d.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            names = [p.name for p in paths]
            for p in paths:
                raw = archive.read(str(p))
                digest.update(p.name.encode() + raw)
                if key == "val":
                    if sha(raw) in train_hashes:
                        raise ValueError("train/val duplicate")
                else:
                    train_hashes.add(sha(raw))
                    ann = archive.read(str(annotation(p)))
                    digest.update(ann)
                    with Image.open(io.BytesIO(raw)) as im:
                        w, h = im.size
                    rows = []
                    for line in ann.decode("utf-8-sig").splitlines():
                        x,y,bw,bh,valid,c = map(int, line.split(",")[:6])
                        if valid and 1 <= c <= 10 and bw > 0 and bh > 0:
                            rows.append(f"{c-1} {(x+bw/2)/w} {(y+bh/2)/h} {bw/w} {bh/h}")
                    (labels / (p.stem+".txt")).write_text("\n".join(rows))
                (base / p.name).write_bytes(raw)
            manifest[key] = names
            manifest[key+"_sha256"] = digest.hexdigest()
            print(f"[config] {key} images={len(names)} list_sha256={sha(chr(10).join(names).encode())}")
    save("split.json", manifest)
    print(f"[config] split_sha256={sha((out/'split.json').read_bytes())} stop_groups={len(stop)}")
    run.step(1)
    return manifest


def train_detector(i, names):
    from ultralytics import YOLO
    phase(f"train{i}", EPOCHS, "epochs")
    # Ultralytics always builds a validator. Monitor only in-fold training
    # examples and use last.pt unconditionally, never select by diagnostic AP.
    monitor = DATA / f"monitor{i}.txt"
    monitor.write_text("\n".join(str(DATA/"images"/f"fold{i}"/n) for n in names[:32]))
    spec = DATA / f"fold{i}.yaml"
    spec.write_text(json.dumps(dict(path=str(DATA), train=f"images/fold{i}", val=str(monitor),
        names="pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split())))
    model = YOLO("yolo11n.pt")
    cfg = dict(data=str(spec), epochs=EPOCHS, batch=8, imgsz=640, seed=42, optimizer="SGD",
               lr0=0.01, device=0, amp=True, workers=2, plots=False, verbose=False,
               project=str(out), name=f"detector{i}", close_mosaic=5, warmup_epochs=2, nbs=64)
    print("[config]", json.dumps(cfg))
    print(f"[model] YOLO11n pretrained_sha256={sha(Path('yolo11n.pt').read_bytes())}")

    def finish(t):
        loss = float(t.tloss.sum())
        print(f"[epoch {t.epoch+1}/{EPOCHS}] detector={i} loss={loss:.6f}")
        if not math.isfinite(loss):
            raise ValueError("nonfinite detector loss")
        run.step(t.epoch+1, loss=loss)

    model.add_callback("on_train_epoch_end", finish)
    model.train(**cfg)
    last = model.trainer.last
    assert last.is_file() and model.trainer.epoch + 1 == EPOCHS
    return last


def foreground(decoded, raw, j, gt, head):
    """Per-prediction analogue of Ultralytics 8.4.40 v8DetectionLoss/BboxLoss."""
    from torch.nn import functional as F
    from ultralytics.utils import DEFAULT_CFG as gains
    from ultralytics.utils.loss import DFLoss
    from ultralytics.utils.metrics import box_iou, bbox_iou
    from ultralytics.utils.ops import xywh2xyxy
    from ultralytics.utils.tal import bbox2dist

    if not len(gt):
        return []
    boxes = xywh2xyxy(decoded[j, :4].T)
    overlap, match = box_iou(boxes, gt[:, 1:]).max(1)
    keep = overlap > 0.5
    target = gt[match[keep]]
    if not len(target):
        return []
    logits = raw["scores"][j].T[keep]
    cls = F.binary_cross_entropy_with_logits(logits, F.one_hot(target[:, 0].long(), head.nc).float(),
                                             reduction="none").sum(1)
    scale = head.strides.T[keep]
    truth = target[:, 1:] / scale
    ciou = bbox_iou(boxes[keep] / scale, truth, xywh=False, CIoU=True).flatten()
    distances = bbox2dist(head.anchors.T[keep], truth, head.reg_max-1)
    dist = raw["boxes"][j].T[keep].reshape(-1, head.reg_max)
    dfl = DFLoss(head.reg_max)(dist, distances).flatten()
    losses = gains.cls * cls + gains.box * (1-ciou) + gains.dfl * dfl
    return losses.sort().values.tolist()


def counts(det, gt):
    """Class-aware confidence-greedy matching, one TP per GT, no ignore masks."""
    from ultralytics.utils.metrics import box_iou
    tp = 0
    if len(det) and len(gt):
        iou = box_iou(det[:, :4], gt[:, 1:])
        iou[det[:, 5:6] != gt[:, 0]] = 0
        scores = iou.cpu().numpy()
        for row in scores:
            best = row.argmax()
            if row[best] >= 0.5:
                scores[:, best] = 0
                tp += 1
    return tp, len(det)-tp


def geometry(h, w, size):
    """Scale and padding of Ultralytics' centred LetterBox for a (height, width) input."""
    H, W = size
    r = min(H/h, W/w)
    return r, (W-round(w*r))//2, (H-round(h*r))//2


def summarize(n_gt, sizes, measurements):
    """Label is the input width; ties go to the smaller input."""
    n = min(len(losses) for losses, _, _ in measurements)
    totals = [math.fsum(losses[:n]) for losses, _, _ in measurements]
    return dict(n_gt=n_gt, n_min=n, label=sizes[totals.index(min(totals))][1] if n_gt else None,
                sizes={s[1]: dict(loss=loss, foreground=len(xs), tp=tp, fp=fp)
                       for s, loss, (xs, tp, fp) in zip(sizes, totals, measurements, strict=True)})


def label_fold(i, names, checkpoint):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import xywh2xyxy
    phase(f"label{i}", len(names), "images")
    net = YOLO(str(checkpoint)).model.cuda().float().eval()
    head = net.model[-1]
    assert head.nc == 10 and not head.end2end
    labels = {}
    zero_matches = dict.fromkeys(FAMILIES, 0)
    with torch.inference_mode(), gzip.open(out/f"labels{i}.jsonl.gz", "wt") as f:
        for start in range(0, len(names), 4):
            batch = names[start:start+4]
            images, targets = [], []
            for name in batch:
                frame = cv2.imread(str(DATA/"images"/f"fold{i}"/name))
                images.append(frame)
                lines = (DATA/"labels"/f"fold{i}"/(Path(name).stem+".txt")).read_text().splitlines()
                gt = torch.tensor([list(map(float, x.split())) for x in lines], device="cuda").reshape(-1, 5)
                gt[:, 1:] = xywh2xyxy(gt[:, 1:])
                targets.append(gt)
            results = [[] for _ in batch]
            for size in SIZES:
                resize = LetterBox(size, auto=False)
                rgb = np.stack([resize(image=im) for im in images])[..., ::-1].copy()
                assert rgb.shape[1:3] == size
                decoded, raw = net(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255)
                # NMS mutates decoded coordinates in place.
                detections = non_max_suppression(decoded.clone(), 0.25, 0.7, max_det=300, nc=10, max_time_img=10)
                for j, im in enumerate(images):
                    h, w = im.shape[:2]
                    r, dx, dy = geometry(h, w, size)
                    gt = targets[j].clone()
                    gt[:, 1::2] = gt[:, 1::2]*(w*r) + dx
                    gt[:, 2::2] = gt[:, 2::2]*(h*r) + dy
                    results[j].append((foreground(decoded, raw, j, gt, head), *counts(detections[j], gt)))
            for name, gt, row in zip(batch, targets, results):
                labels[name] = {}
                for family, sizes in FAMILIES.items():
                    record = summarize(len(gt), sizes, [m for s, m in zip(SIZES, row, strict=True) if s in sizes])
                    print(json.dumps(dict(image=name, fold=i, detector=1-i, family=family, **record), allow_nan=False), file=f)
                    labels[name][family] = record["label"]
                    zero_matches[family] += int(bool(len(gt)) and record["n_min"] == 0)
            if len(labels) % 128 == 0 or len(labels) == len(names):
                run.step(len(labels))
    for family, sizes in FAMILIES.items():
        chosen = [v[family] for v in labels.values()]
        print(f"[eval] fold={i} family={family} zero_min_with_gt={zero_matches[family]} histogram={ {w:chosen.count(w) for w in (*(s[1] for s in sizes),None)} }")
    return labels, zero_matches


def thumbnails(split, labels):
    import cv2
    import numpy as np
    import torch

    phase("resize", 1, "dataset")
    groups = set(split["early_stop_groups"])
    fit, stop, val = [], [], []
    images = []
    targets = []
    for key in ("fold0", "fold1", "val"):
        for name in split[key]:
            if key == "val":
                val.append(len(images))
            elif labels[name]["square"] is None:  # no objects, so no label in either family
                continue
            else:
                (stop if name.split("_")[0] in groups else fit).append(len(images))
                targets.append([(labels[name][f]-CENTER[f])/128 for f in FAMILIES])
            frame = cv2.imread(str(DATA/"images"/key/name))
            images.append(cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    assert fit and stop
    print(f"[config] fit={len(fit)} stop={len(stop)} val={len(val)} RGB float32 [0,1]")
    run.step(1)
    x = torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda()
    return x, torch.tensor(targets, device="cuda"), [torch.tensor(idx, device="cuda") for idx in (fit, stop, val)]


def regress(family, seed, x, y, indices, val_names):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from ultralytics.utils.torch_utils import init_seeds

    class Selector(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            c = 3
            for k in (16, 24, 48, 64):
                layers.extend([nn.Conv2d(c, k, 3, 2, 1, bias=False), nn.BatchNorm2d(k), nn.ReLU()])
                c = k
            self.stem = nn.Sequential(*layers)
            self.point = nn.Conv2d(c, 32, 1)
            self.patch = nn.Conv2d(c, 32, 3, padding=1)
            self.fc = nn.Linear(64, 1)

        def forward(self, images):
            z = self.stem(images)
            features = torch.cat((self.point(z), self.patch(z)), dim=1)
            return self.fc(features.relu().mean((2, 3))).flatten()

    phase(f"selector-{family}{seed}", EPOCHS, "epochs")
    init_seeds(seed, deterministic=True)
    model = Selector().cuda()
    params = sum(p.numel() for p in model.parameters())
    assert params <= 150000
    print(f"[model] selector family={family} seed={seed} params={params} AdamW lr=0.001 batch=64 patience=5")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fit, stop, val = indices
    best = math.inf
    weights = out / f"selector-{family}{seed}.pt"
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = torch.zeros((), device="cuda")
        for idx in fit[torch.randperm(len(fit), device="cuda")].split(64):
            loss = F.mse_loss(model(x[idx].float()/255), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach()*len(idx)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x[idx].float()/255) for idx in stop.split(64)])
            mse = F.mse_loss(pred, y[stop]).item()
        train = total.item()/len(fit)
        print(f"[epoch {epoch}/{EPOCHS}] selector={family}{seed} train_mse={train:.6f} stop_mse={mse:.6f}")
        if not math.isfinite(train+mse):
            raise ValueError("nonfinite selector loss")
        run.step(epoch, train_mse=train, stop_mse=mse)
        if mse < best:
            best, best_epoch = mse, epoch
            torch.save(model.state_dict(), weights)
        if epoch-best_epoch >= 5:
            break

    phase(f"export-{family}{seed}", len(val), "images")
    model.cpu().load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    path = out / f"selector-{family}{seed}.torchscript"
    with torch.no_grad():
        example = x[val[:1]].cpu().float()/255
        torch.jit.trace(model, example).save(str(path))
        exported = torch.jit.load(str(path), map_location="cpu").eval()
        torch.testing.assert_close(exported(example), model(example))
        scores = {name: exported(im[None].float()/255).item()
                  for name, im in zip(val_names, x[val].cpu(), strict=True)}
    save(f"scores-{family}{seed}.json", scores)
    print(f"[eval] family={family} seed={seed} export_reloaded=True val={len(scores)} best_epoch={best_epoch}")
    run.step(len(scores))
    return dict(family=family, seed=seed, params=params, best_epoch=best_epoch, stop_mse=best, scores=len(scores))


def main():
    global run, out, DATA
    out = Path(os.environ["ORX_OUTPUT_DIR"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    DATA = Path(tempfile.mkdtemp(prefix="selector-"))
    run = progress(phase=stage, total=1, unit="environment", interval=0)
    threading.Thread(target=heartbeat, daemon=True).start()
    os.environ.update(GITHUB_ACTIONS="1", TQDM_DISABLE="1", YOLO_VERBOSE="False", WANDB_MODE="disabled")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--progress-bar", "off",
                    "ultralytics==8.4.40"], check=True)
    import cv2
    import torch
    import ultralytics
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    print(f"[env] commit={revision()} python={sys.version.split()[0]} torch={torch.__version__} "
          f"cuda={torch.version.cuda} gpu={torch.cuda.get_device_name()} ultralytics={ultralytics.__version__}")
    result = dict(smoke=SMOKE, revision=revision(), sizes=FAMILIES, center=CENTER, seeds=SEEDS, epochs=EPOCHS,
                  dataset=DATASET+"/versions/1", detector_seed=42, selectors=[])
    print("[config]", json.dumps(result))
    run.step(1)
    phase("download", 1, "dataset")
    split = prepare()
    labels = {}
    result["zero_min_with_gt"] = dict.fromkeys(FAMILIES, 0)
    for i in (0, 1):
        checkpoint = train_detector(i, split[f"fold{i}"])
        gc.collect()
        torch.cuda.empty_cache()
        held_out, zeros = label_fold(1-i, split[f"fold{1-i}"], checkpoint)
        labels.update(held_out)
        for f in FAMILIES:
            result["zero_min_with_gt"][f] += zeros[f]
        gc.collect()
        torch.cuda.empty_cache()
    assert len(labels) == len(split["fold0"]) + len(split["fold1"])
    result.update(train=len(labels), labeled=sum(v["square"] is not None for v in labels.values()), val=len(split["val"]))
    save("summary.json", result)
    x, y, indices = thumbnails(split, labels)
    for k, family in enumerate(FAMILIES):
        for seed in SEEDS:
            result["selectors"].append(regress(family, seed, x, y[:, k], indices, split["val"]))
            result["seconds"] = time.monotonic()-START
            save("summary.json", result)
    print("[result]", json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fail] stage={stage} error={type(exc).__name__}: {exc}", flush=True)
        raise
