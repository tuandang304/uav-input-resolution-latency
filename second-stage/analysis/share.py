"""p95 against mean latency as more images go to the larger input. Regenerate: python figs/share.py

Mixes measured per-image times of the two fixed inputs at random; selection itself costs nothing here.
"""
import csv, gzip, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from orx_figstyle import BASELINE, PALETTE, TEXT, save, use_style

SHARES = np.array([0, .01, .02, .03, .04, .05, .06, .07, .08, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1])
DRAWS = 100


def rtdetr():
    path = next((Path.home()/".local/share/openresearch/local-runs").glob("35ce39d6*"))/"kaggle-output/paired.jsonl.gz"
    rows = [json.loads(x) for x in gzip.open(path, "rt")]
    names = sorted({r["image"] for r in rows})
    repeats = sorted({r["repeat"] for r in rows})
    ms = {(r["height"], r["size"], r["repeat"], r["image"]): r["ms"] for r in rows}
    return [np.array([[ms[s, s, k, n] for n in names] for k in repeats]) for s in (640, 896)]


def jetson():
    files = sorted((Path.home()/".cache/uav-jetson").glob("*/timing-*-ap.npz"))
    z = [np.load(f) for f in files]
    at = z[0]["policies"].tolist().index
    return [np.stack([v["data"][:, at(p), 0]-v["data"][:, at(p), 2] for v in z]) for p in ("640", "896")], len(files)//3


def mix(low, high):
    rng = np.random.default_rng(718)
    n = low.shape[1]
    result = []
    for share in SHARES:
        draws = []
        for _ in range(DRAWS):
            large = np.zeros(n, bool)
            large[rng.permutation(n)[:round(share*n)]] = True
            ms = np.where(large, high, low)
            draws.append((ms.mean(), np.percentile(ms, 95)))
        result.append(np.mean(draws, 0))
    return np.array(result)


def main():
    use_style()
    yolo, sessions = jetson()
    panels = (("RT-DETRv2-S, T4", rtdetr()), ("YOLO11n, Jetson", yolo))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT, TEXT*.42))
    with open("figs/share.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector", "share", "mean_ms", "p95_ms"])
        for ax, letter, (name, (low, high)) in zip(axes, "ab", panels):
            t = mix(low, high)
            w.writerows([name, s, *np.round(v, 3)] for s, v in zip(SHARES, t))
            ax.plot(100*SHARES, t[:, 1], color=PALETTE["red"], marker="o", markersize=3, label="p95")
            ax.plot(100*SHARES, t[:, 0], color=PALETTE["blue"], marker="s", markersize=3, label="Mean")
            ax.axvline(5, color=BASELINE, linestyle=":", linewidth=.8)
            ax.set_xlabel("Images sent to 896 instead of 640 (%)")
            ax.text(.97, .06, name, transform=ax.transAxes, ha="right", fontsize=7)
            ax.text(.02, 1.03, letter, transform=ax.transAxes, fontweight="bold")
    for ax in axes:
        ax.set_ylabel("Latency per image (ms)")
    axes[0].legend(loc="center right", frameon=False)
    fig.subplots_adjust(top=.92, bottom=.2, left=.08, right=.99, wspace=.24)
    save(fig, "figs/share")
    print("Jetson sessions", sessions)


if __name__ == "__main__":
    main()
