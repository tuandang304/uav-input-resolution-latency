"""Preregistered per-sequence budget projection on UAVDT: chosen sizes from run 91e01199, times from the Jetson sessions.

uv run --no-project --with numpy python figs/uavdt_flights.py
"""
import csv, glob, json
from pathlib import Path
import numpy as np

SEEDS, MARGIN, DRAWS = (42, 137, 2027), .5, 1000
D = next((Path.home()/".local/share/openresearch/local-runs").glob("91e01199*"))/"repo"
ms = {}
for s in SEEDS:
    Z = [np.load(p) for p in sorted(glob.glob(str(Path.home()/f".cache/uav-jetson/*/timing-{s}-ap.npz")))]
    P = Z[0]["policies"].tolist()
    ms[s] = dict(zip(P, np.mean([(z["data"][..., 0]-z["data"][..., 2]).mean(0) for z in Z], 0)))
C = {s: json.loads((D/f"choices-{s}.json").read_text()) for s in SEEDS}
names = C[42]["names"]
assert len(names) == 1667 and all(C[s]["names"] == names for s in SEEDS)
seq = np.array([n.split("/")[0].split("_")[0] for n in names])
S = np.unique(seq)
assert len(S) == 20, S
W = np.stack([(seq == k)/(seq == k).sum() for k in S])
rng, rows = np.random.default_rng(0), []
for p in C[42]["choices"]:
    T = {s: np.array([ms[s][str(c)] for c in C[s]["choices"][p]]) for s in SEEDS}
    e = np.mean([W@t-t.mean() for t in T.values()], 0)
    r = np.array([np.mean([W@(u := rng.permutation(t))-u.mean() for t in T.values()], 0) for _ in range(DRAWS)])
    rows.append(dict(policy=p, over=int((e > MARGIN).sum()), sequences=20, worst=round(float(e.max()), 2),
                     random_over=round(float((r > MARGIN).sum(1).mean()), 2), random_worst=round(float(r.max(1).mean()), 2),
                     images_in_over=round(float(np.isin(seq, S[e > MARGIN]).mean()), 3), split_mean=round(float(np.mean([t.mean() for t in T.values()])), 2)))
    print(rows[-1])
with open("figs/uavdt_flights.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
