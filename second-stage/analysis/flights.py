"""Per-group latency budget on VisDrone test-dev from measured Jetson times, and break-even selection cost.

uv run --no-project --with numpy python figs/flights.py
"""
import csv, glob, json, statistics
from pathlib import Path
import numpy as np

SEEDS = (42, 137, 2027)
HOME = Path.home()
RUNS = HOME/".local/share/openresearch/local-runs"
FAMILY = {"square": (("640", "896"), ("640", "768", "800", "832", "864", "896")),
          "wide": (("s896", "s1024"), ("s768", "s896", "s960", "s1024", "s1152"))}
MARGIN, SMALLEST, DRAWS = .5, 10, 1000


def predicted(run):
    return json.loads(next(RUNS.glob(run+"*/repo/predicted.json")).read_text())


def main():
    Z = {s: [np.load(p) for p in sorted(glob.glob(str(HOME/f".cache/uav-jetson/*/timing-{s}-ap.npz")))] for s in SEEDS}
    names, P = Z[42][0]["names"].tolist(), Z[42][0]["policies"].tolist()
    assert all(z["names"].tolist() == names and z["policies"].tolist() == P for v in Z.values() for z in v)
    # Without JPEG decoding, averaged over sessions: images x policies per checkpoint.
    T = {s: np.mean([z["data"][..., 0]-z["data"][..., 2] for z in v], 0) for s, v in Z.items()}
    big = Z[42][0]["data"][:, P.index("rule"), 1] == 896
    assert big.sum() == 825
    g = np.array([n.split("_")[0] for n in names])
    groups = [k for k in np.unique(g) if (g == k).sum() >= SMALLEST]
    G = np.stack([(g == k)/(g == k).sum() for k in groups])
    ada, gain = predicted("1a6269fd"), predicted("9957ff4e")
    assert gain["names"] == names
    rng, rows = np.random.default_rng(0), []

    def report(policy, family, excess, share):
        """excess: checkpoints x groups, group mean minus split mean."""
        e = np.mean(excess, 0)
        rows.append(dict(policy=policy, family=family, share=round(float(share), 3), over=int((e > MARGIN).sum()),
                         groups=len(groups), worst=round(float(e.max()), 2), best=round(float(e.min()), 2)))

    for f, ((lo, hi), fixed) in FAMILY.items():
        def excess(s, high):
            t = np.where(high, T[s][:, P.index(hi)], T[s][:, P.index(lo)])
            return G@t-t.mean()
        cut = {s: statistics.median(json.loads(next(RUNS.glob(f"9721eb7f*/kaggle-output/scores-{f}{s}.json")).read_text()).values()) for s in SEEDS}
        chosen = {"rule": {s: big for s in SEEDS},
                  "adascale": {s: np.array([ada[str(s)][f][n] for n in names]) >= cut[s] for s in SEEDS},
                  "gain": {s: np.array(gain["seeds"][str(s)][f]["value"]) >= gain["seeds"][str(s)][f]["cut"] for s in SEEDS}}
        for p, high in chosen.items():
            share = np.mean([h.mean() for h in high.values()])
            report(p, f, [excess(s, high[s]) for s in SEEDS], share)
            # Fixed inputs mixed linearly to the policy's own mean, so both have the same split-wide budget.
            m = np.mean([np.where(high[s], T[s][:, P.index(hi)], T[s][:, P.index(lo)]).mean() for s in SEEDS])
            means = np.array([np.mean([T[s][:, P.index(x)].mean() for s in SEEDS]) for x in fixed])
            j = int(np.clip(np.searchsorted(means, m), 1, len(fixed)-1)); w = (m-means[j-1])/(means[j]-means[j-1])
            E = [(1-w)*T[s][:, P.index(fixed[j-1])]+w*T[s][:, P.index(fixed[j])] for s in SEEDS]
            report(f"fixed at the mean of {p}", f, [G@t-t.mean() for t in E], 0)
            r = []
            for _ in range(DRAWS):
                r.append(np.mean([excess(s, rng.permutation(high[s])) for s in SEEDS], 0))
            r = np.array(r); over = (r > MARGIN).sum(1)
            rows.append(dict(policy=f"random at the share of {p}", family=f, share=round(float(share), 3), over=round(float(over.mean()), 2),
                             groups=len(groups), worst=round(float(r.max(1).mean()), 2), best=round(float(r.min(1).mean()), 2)))
        direct = [G@T[s][:, P.index("rule" if f == "square" else "wide_rule")]-T[s][:, P.index("rule" if f == "square" else "wide_rule")].mean() for s in SEEDS]
        report("rule, timed directly", f, direct, .512)
    with open("figs/flights.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
    # Break-even: selection cost at which a policy meets the fixed line of AP against mean latency. FP32 AP throughout.
    AP = {"square": (12.63, 14.46, 14.92, 15.27, 15.66, 15.91), "wide": (13.75, 15.27, 15.94, 16.31, 16.98)}
    for f, p, ap in (("square", "rule", 14.77), ("wide", "rule", 16.01), ("wide", "truth, class (others)", 16.32), ("wide", "truth, object (others)", 16.41)):
        (lo, hi), fixed = FAMILY[f]
        means = [np.mean([T[s][:, P.index(x)].mean() for s in SEEDS]) for x in fixed]
        # Timed rule without its selection. The ground-truth rankings use the same number of large inputs, so the same time.
        k = P.index("rule" if f == "square" else "wide_rule")
        free = np.mean([(z["data"][:, k, 0]-z["data"][:, k, 2]-z["data"][:, k, 3]).mean() for v in Z.values() for z in v])
        print("break-even", f, p, "cost ms", round(float(np.interp(ap, AP[f], means)-free), 2), "actual 1.21; free policy mean", round(float(free), 2))


if __name__ == "__main__":
    main()
