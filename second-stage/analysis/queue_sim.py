"""Exploratory: replay UAVDT sequences in order through a single queue with measured Jetson service times.

Frames arrive every slack x the policy's own mean service time. A frame is late if it finishes more than two periods
after it arrives. The policy decides on each scored frame, pays for that decision once and holds it for ten frames.
Each sequence starts with an empty queue. Service times exclude JPEG decoding and are drawn from the measured calls
of the fixed input chosen. "blocks" shuffles the ten-frame decisions over the split, "frames" shuffles single frames.
"fixed" gives the fixed input its own period. "same_*" gives fixed inputs the period of the policy, i.e. one camera.
The first version charged every frame for selection and had no "frames" control; an outside check found both. A later check asked for the shared period.

uv run --no-project --with numpy python figs/queue_sim.py
"""
import csv, glob, json
from pathlib import Path
import numpy as np

SEEDS, HOLD, DRAWS = (42, 137, 2027), 10, 20
COST = 1.21  # measured cost of the detail rule
D = next((Path.home()/".local/share/openresearch/local-runs").glob("91e01199*"))/"repo"
rng = np.random.default_rng(0)
rng2 = np.random.default_rng(1)  # separate, so the shared-period rows leave the earlier draws unchanged
SAME = {"rule": ("768", "800", "832"), "wide_rule": ("s896", "s960", "s1024")}
PAY = np.arange(HOLD) == 0
T, C = {}, {}
for s in SEEDS:
    Z = [np.load(p) for p in sorted(glob.glob(str(Path.home()/f".cache/uav-jetson/*/timing-{s}-ap.npz")))]
    P = Z[0]["policies"].tolist()
    T[s] = {p: np.concatenate([z["data"][:, i, 0]-z["data"][:, i, 2] for z in Z]) for i, p in enumerate(P)}
    C[s] = json.loads((D/f"choices-{s}.json").read_text())
seq = np.array([n.split("_")[0] for n in C[42]["names"]])
runs = [np.repeat(np.flatnonzero(seq == q), HOLD) for q in np.unique(seq)]


def late(service, period):
    """Share of late frames over all sequences; each sequence starts with an empty queue."""
    n, total, worst = 0, 0, 0.
    for x in service:
        # Completion minus arrival by Lindley's recursion: wait = max(0, previous wait + service - period).
        c = np.cumsum(np.r_[0., x[:-1]-period])
        wait = c-np.minimum.accumulate(c)
        over = wait+x > 2*period
        n += len(x); total += over.sum(); worst = max(worst, wait.max())
    return total/n, worst


assert late([np.full(100, 9.)], 10.)[0] == 0 and late([np.full(100, 12.)], 10.)[0] > .9
rows = []
for slack in (1.05, 1.02, 1.1, 1.2):
    for p, fixed in (("rule", "832"), ("wide_rule", "s960")):
        r = {k: [] for k in ("ordered", "blocks", "frames", "fixed", *(f"same_{x}" for x in SAME[p]))}
        for s in SEEDS:
            choice, t = np.array(C[s]["choices"][p]), T[s]
            for _ in range(DRAWS):
                def draw(c):
                    out = np.empty(len(c))
                    for u in np.unique(c):
                        k = c == u; out[k] = rng.choice(t[str(u)], k.sum())
                    return out
                period = slack*(np.mean([t[str(u)].mean() for u in choice])+COST/HOLD)
                blocks = rng.permutation(choice)
                held = [choice[x] for x in runs]
                single = np.split(rng.permutation(np.concatenate(held)), np.cumsum([len(x) for x in runs])[:-1])
                pay = [np.tile(PAY, len(x)//HOLD)*COST for x in runs]
                for k, v in (("ordered", held), ("blocks", [blocks[x] for x in runs]), ("frames", single)):
                    r[k].append(late([draw(c)+w for c, w in zip(v, pay)], period))
                r["fixed"].append(late([draw(np.full(len(x), fixed)) for x in runs], slack*t[fixed].mean()))
                for x in SAME[p]:
                    r[f"same_{x}"].append(late([rng2.choice(t[x], len(q)) for q in runs], period))
        rows.append(dict(slack=slack, policy=p, fixed_input=fixed, **{f"{k}_{m}": round(float(np.mean([a[i] for a in v])), 3)
                    for k, v in r.items() for i, m in ((0, "late"), (1, "worst_wait_ms"))}))
        print(rows[-1])
with open("figs/queue_sim.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
