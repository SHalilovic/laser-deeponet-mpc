"""Fig. 17 (Revision 1): the family of unseen geometries, in the style of Fig. 5
(make_scanpath_figure2.py: one row, single-hue time gradient, start dot, shared scan-time colorbar).
Unseen paths are purple, as the diagonal in Fig. 5. Paths from the run logs (path coordinates).

Inputs: runs/O6V/F__<geometry>__cornerdelta_s1.npz (path coordinates). Output: family_paths.pdf.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

from _paths import ROOT, OUT                                       # noqa: E402
RUNS = ROOT / "runs/O6V"
C_PURPLE = (120 / 255, 60 / 255, 190 / 255)
plt.rcParams.update({
    "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 17,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "mathtext.fontset": "cm", "axes.linewidth": 1.0,
})


def hue_cmap(base_rgb, name):
    """Dark (start) -> base -> light (end) colormap of a single hue (as in Fig. 5)."""
    r, g, b = base_rgb
    dark = (0.55 * r, 0.55 * g, 0.55 * b)
    light = (r + 0.80 * (1 - r), g + 0.80 * (1 - g), b + 0.80 * (1 - b))
    return LinearSegmentedColormap.from_list(name, [dark, base_rgb, light])


CMAP = hue_cmap(C_PURPLE, "purpleT")


def path(geom):
    z = np.load(RUNS / f"F__{geom}__cornerdelta_s1.npz", allow_pickle=False)
    n = len(z["truth"])
    c = 1e3 * z["coords"][: n + 1]
    return c[:, 0], c[:, 1]


def draw(ax, x, y, lw=3.0, dot=True):
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=CMAP, norm=Normalize(0, 1), linewidth=lw, capstyle="round")
    lc.set_array(np.linspace(0, 1, len(x))[:-1])
    ax.add_collection(lc)
    if dot:
        ax.plot(x[0], y[0], "o", color=CMAP(0.0), ms=8, mec="k", mew=0.7, zorder=5)


def finish(ax, title, xs, ys, margin=0.25):
    ax.set_title(title, pad=8)
    ax.set_aspect("equal")
    x0, x1, y0, y1 = min(map(np.min, xs)), max(map(np.max, xs)), min(map(np.min, ys)), max(map(np.max, ys))
    mx, my = margin + 0.05 * (x1 - x0), margin + 0.05 * (y1 - y0)
    ax.set_xlim(x0 - mx, x1 + mx)
    ax.set_ylim(y0 - my, y1 + my)
    ax.set_xlabel("$x$ (mm)")
    ax.grid(True, ls="--", alpha=0.35)


# ---------------- panel data: (title, label, list of (x, y, lw), margin, extra top room)
F1 = [path(f"F1_theta{t}") for t in (30, 60, 90, 120, 135, 150, 170, 180)]
x150, y150 = path("F2_turn150_l1mm")
x180, y180 = path("F2_turn180_l1mm")
seg = np.cumsum(np.r_[0, np.abs(np.diff(np.sign(np.diff(x180)))) > 0, 0])   # pass index
y180 = y180 + 0.09 * seg                                                     # passes offset by 0.09 mm for visibility
F3 = [path(f"F3_R{r}mm") for r in ("0.1", "0.2", "0.5", "1", "1.5")]
panels = [
    (r"Single corners (F1)", r"$\theta = 30^\circ$ to $180^\circ$", [(x, y, 2.4) for x, y in F1], 0.25, 0.0),
    (r"Hairpins, $150^\circ$ (F2)", r"$l = 1$ mm", [(x150, y150, 3.0)], 0.25, 0.0),
    (r"Hairpins, $180^\circ$ (F2)", r"$l = 1$ mm", [(x180, y180, 3.0)], 0.35, 0.0),
    (r"Arcs (F3)", r"$R = 0.1$ to $1.5$ mm", [(x, y, 2.4) for x, y in F3], 0.25, 0.45),
]
lims = []
for _, _, curves, margin, top in panels:
    xs = np.concatenate([c[0] for c in curves]); ys = np.concatenate([c[1] for c in curves])
    mx, my = margin + 0.05 * np.ptp(xs), margin + 0.05 * np.ptp(ys)
    lims.append((xs.min() - mx, xs.max() + mx, ys.min() - my, ys.max() + my + top))

# ---------------- layout in inches: equal panel heights, fixed gaps for the y tick labels
H = 2.15                                   # panel height (figure about as wide as Fig. 5)
GAP, LEFT, RIGHT, BOTTOM, TOP = 0.78, 0.85, 0.15, 1.35, 0.55
widths = [H * (x1 - x0) / (y1 - y0) for x0, x1, y0, y1 in lims]
W = LEFT + sum(widths) + GAP * (len(widths) - 1) + RIGHT
Hf = BOTTOM + H + TOP
fig = plt.figure(figsize=(W, Hf))
axes, xl = [], LEFT
for w in widths:
    axes.append(fig.add_axes([xl / W, BOTTOM / Hf, w / W, H / Hf]))
    xl += w + GAP
for ax, (title, label, curves, _, _), (x0, x1, y0, y1) in zip(axes, panels, lims):
    for x, y, lw in curves:
        draw(ax, x, y, lw=lw)
    ax.set_title(title, pad=8)
    ax.set_aspect("equal")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("$x$ (mm)")
    ax.grid(True, ls="--", alpha=0.35)
    ax.text(0.03, 0.95, label, transform=ax.transAxes, va="top", fontsize=13)
axes[0].set_ylabel("$y$ (mm)")

cax = fig.add_axes([0.30, 0.10 / Hf, 0.42, 0.15 / Hf])
grad = LinearSegmentedColormap.from_list("startend", [(0.25, 0.25, 0.25), (0.85, 0.85, 0.85)])
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=grad), cax=cax, orientation="horizontal")
cb.set_label(r"scan time $t$")
cb.set_ticks([0, 1])
cb.set_ticklabels(["start", "end"])
fig.savefig(OUT / "family_paths.pdf", bbox_inches="tight")
print("figure size %.1f x %.1f in" % (W, Hf))
print("written", OUT / "family_paths.pdf")
