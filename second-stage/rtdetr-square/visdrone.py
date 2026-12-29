"""Read only train pairs from a versioned public VisDrone archive."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import time

DATASET = "hassanmojab/visdrone-det"
URL = f"https://api.kaggle.com/v1/datasets/download/{DATASET}?datasetVersionNumber=1"
ARCHIVE_BYTES = 1943564983
TRAIN = "VisDrone2019-DET-train/VisDrone2019-DET-train"


def index_train(z):
    names = set(z.namelist())
    images = sorted(Path(n) for n in names if n.startswith(TRAIN+"/images/") and n.endswith(".jpg"))
    if len(images) != 6471 or len({p.name for p in images}) != 6471:
        raise ValueError(f"Unexpected train inventory: {len(images)}")
    for p in images:
        if str(annotation(p)) not in names:
            raise ValueError(f"Missing annotation for {p}")
    return images


def annotation(p):
    return p.parent.parent / "annotations" / (p.stem+".txt")


def download(dest):
    start = last = time.monotonic()
    with urlopen(URL, timeout=120) as response, dest.open("wb") as f:
        while block := response.read(1024*1024):
            if not f.tell() and not block.startswith(b"PK\x03\x04"):
                raise ValueError("Expected a ZIP archive from the public dataset endpoint")
            f.write(block)
            now = time.monotonic()
            if now-last >= 120:
                speed = f.tell()/(now-start)
                print(f"[download] percent={100*f.tell()/ARCHIVE_BYTES:.1f} MBps={speed/1e6:.2f} eta_s={(ARCHIVE_BYTES-f.tell())/speed:.0f}")
                last = now
        if f.tell() != ARCHIVE_BYTES:
            raise ValueError(f"Unexpected archive size {f.tell()}")
    return ZipFile(dest)
