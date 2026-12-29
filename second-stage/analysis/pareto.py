"""AP against mean and p95 latency on Jetson. Regenerate: python figs/pareto.py

Reads the timing archives of the Jetson sessions and the FP16 scores, then writes figs/pareto.csv.
"""
import csv, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from orx_figstyle import PALETTE, TEXT, save, use_style

SEEDS = (42, 137, 2027)
CACHE = Path.home()/".cache/uav-jetson"
SCORES = next((Path.home()/".local/share/openresearch/local-runs").glob("3c504cbb*")).rglob("summary.json")
SERIES = {"Fixed square": ("blue", "o", ("640", "768", "800", "832", "864", "896")),
          "Fixed 16:9": ("green", "s", ("s768", "s896", "s960", "s1024", "s1152")),
          "Rule, 640 or 896": ("red", "D", ("rule",)),
          "Rule, 512×896 or 576×1024": ("orange", "^", ("wide_rule",))}
LABEL = {"s768": "448×768", "s896": "512×896", "s960": "544×960", "s1024": "576×1024", "s1152": "640×1152"}


def load():
    """Per policy: AP per seed, and mean and p95 per session (each averaged over seeds)."""
    scores = json.loads(next(iter(SCORES)).read_text())["rows"]
    ap = {}
    for r in scores:
        ap.setdefault(r["policy"], {})[r["seed"]] = r["masked"]
    times = {}
    sessions = sorted(p for p in CACHE.iterdir() if len(list(p.glob("timing-*-ap.npz"))) == 3)
    for s in sessions:
        z = [np.load(s/f"timing-{k}-ap.npz") for k in SEEDS]
        for i, p in enumerate(z[0]["policies"].tolist()):
            t = [v["data"][:, i, 0] for v in z]
            times.setdefault(p, []).append((np.mean([v.mean() for v in t]), np.mean([np.percentile(v, 95) for v in t])))
    return {p: (np.array([ap[p][k] for k in SEEDS]), np.array(times[p])) for p in ap}, len(sessions)


def main():
    use_style()
    data, n = load()
    with open("figs/pareto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "session", "mean_ms", "p95_ms", *[f"ap_{k}" for k in SEEDS]])
        for p, (a, t) in data.items():
            for i, (m, q) in enumerate(t, 1):
                w.writerow([p, i, *np.round((m, q), 4), *np.round(a, 4)])
    fig, axes = plt.subplots(1, 2, figsize=(TEXT, TEXT*.46), sharey=True)
    for j, ax in enumerate(axes):
        for name, (color, marker, members) in SERIES.items():
            x = np.array([data[p][1][:, j].mean() for p in members])
            y = np.array([data[p][0].mean() for p in members])
            dx = np.array([[c-data[p][1][:, j].min(), data[p][1][:, j].max()-c] for c, p in zip(x, members)]).T
            dy = np.array([[c-data[p][0].min(), data[p][0].max()-c] for c, p in zip(y, members)]).T
            ax.errorbar(x, y, xerr=dx, yerr=dy, color=PALETTE[color], marker=marker, markersize=4, linewidth=1,
                        elinewidth=.6, linestyle="-" if len(members) > 1 else "none", label=name, zorder=3)
            for p, a, b in zip(members, x, y):
                if p in ("640", "768", "896", "s768", "s960", "s1024", "s1152"):
                    left = p.startswith("s")
                    ax.annotate(LABEL.get(p, p), (a, b), xytext=(-5, 4) if left else (5, -8), textcoords="offset points",
                                ha="right" if left else "left", fontsize=6, color=PALETTE[color])
        ax.set_xlabel(("Mean", "p95")[j]+" latency (ms, lower is better)")
        ax.margins(x=.24, y=.1)
        ax.text(.02, .97, "ab"[j], transform=ax.transAxes, fontweight="bold", va="top")
    axes[0].set_ylabel("AP on test-dev (higher is better)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=6.5)
    fig.subplots_adjust(top=.9, bottom=.17, left=.08, right=.99, wspace=.06)
    save(fig, "figs/pareto")
    print("sessions", n)


if __name__ == "__main__":
    main()
