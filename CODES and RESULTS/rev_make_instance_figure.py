"""rev_make_instance_figure.py -- draws Fig. 1 (one instance, its capacity-feasible trips in their exact visiting order).
    python rev_make_instance_figure.py --bins 8 --seed 5000 --out fig_instance_8bins.png
Follows the NQComp/IEEE figure rules: 8 pt Times-style labels, words on the axes, units in parentheses."""
import argparse, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rev_config as cfg
from rev_instance import generate_instance, sweep_partition, sub_matrix, route_cost

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
ap = argparse.ArgumentParser()
ap.add_argument("--bins", type=int, default=8); ap.add_argument("--seed", type=int, default=5000)
ap.add_argument("--out", default="fig_instance_8bins.png")
a = ap.parse_args()
inst = generate_instance(a.bins, a.seed)
trips = sweep_partition(inst)
D, dem, xy, depot = inst["D"], inst["demand"], inst["coords"], inst["depot"]
fig, ax = plt.subplots(figsize=(3.5, 2.75))
colors = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd"]
for t, trip in enumerate(trips):
    Ds = sub_matrix(D, trip); k = len(trip)
    best = min(itertools.permutations(range(1, k + 1)), key=lambda p: route_cost([0] + list(p) + [0], Ds))
    order = [trip[i - 1] for i in best]
    pts = np.vstack([depot] + [xy[b] for b in order] + [depot])
    ax.plot(pts[:, 0], pts[:, 1], "-", color=colors[t % 4], lw=1.4, alpha=0.9, zorder=1,
            label=f"Trip {t+1}: {int(dem[trip].sum())} kg")
    ax.scatter(xy[trip, 0], xy[trip, 1], s=30, color=colors[t % 4], zorder=3, edgecolor="k", linewidth=0.5)
ax.scatter([depot[0]], [depot[1]], marker="s", s=50, color="red", zorder=4, edgecolor="k", linewidth=0.5, label="Depot")
ax.set_xlim(-0.5, cfg.AREA_SIZE + 0.8); ax.set_ylim(-0.5, cfg.AREA_SIZE - 0.6); ax.set_aspect("equal")
ax.set_xlabel("Horizontal position (arbitrary units)"); ax.set_ylabel("Vertical position (arbitrary units)")
ax.legend(loc="lower left", framealpha=0.9, borderpad=0.3, labelspacing=0.2, handlelength=1.5)
plt.tight_layout(); fig.canvas.draw()

# demand labels. Seed 5000 (the instance shown in the paper) has three bins in the lower-right corner, so its labels
# use hand-picked offsets (in points); other instances use the first collision-free offset from a preference list.
OVERRIDES = {5000: {3: (-27, 3), 5: (-27, -2), 1: (6, -3)}}
ppp = fig.dpi / 72.0
disp = ax.transData.transform(np.vstack([xy, depot[None, :]])) / ppp          # points
cands = [(5, 5), (5, -11), (-27, 5), (-27, -11), (-12, 12), (-12, -18), (5, 14), (-27, 14)]
W, H, R = 22.0, 9.0, 5.0                                                        # label width/height, marker radius (points)
rects = []                                                                      # label rectangles placed so far
for b in range(len(xy)):
    off = OVERRIDES.get(a.seed, {}).get(b)
    if off is None:
        off = cands[0]
        for c in cands:
            x0, y0 = disp[b][0] + c[0], disp[b][1] + c[1]
            lab = (x0, y0, x0 + W, y0 + H)
            clash = any(not (lab[2] < p[0] - R or lab[0] > p[0] + R or lab[3] < p[1] - R or lab[1] > p[1] + R)
                        for i, p in enumerate(disp) if i != b)
            clash |= any(not (lab[2] < r[0] or lab[0] > r[2] or lab[3] < r[1] or lab[1] > r[3]) for r in rects)
            if not clash:
                off = c
                break
    x0, y0 = disp[b][0] + off[0], disp[b][1] + off[1]
    rects.append((x0, y0, x0 + W, y0 + H))
    ax.annotate(f"{int(dem[b])} kg", xy[b], textcoords="offset points", xytext=off, fontsize=8)
plt.savefig(a.out, dpi=300); print("saved", a.out)
