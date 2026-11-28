"""
make_scanpath_figure.py
==============================================================================
Training-data preparation figure: the scan-path library in one row.

Panels (left -> right):
    1. Vertical scan   (seen)   -- blue   gradient
    2. Spiral scan     (seen)   -- blue   gradient
    3. Corner-rich     (seen)   -- orange gradient   (zig-zag augmentation)
    4. Diagonal scan   (unseen) -- purple gradient

Each path is color-encoded by time: dark at the start -> light at the end,
using a single base hue per path (paper color scheme). One shared horizontal
colorbar encodes scan time (start -> end) for all panels.

Axis limits are set PER PANEL from each path's own extent. The corner-rich
path is randomly generated on every run (random seed), so re-run until a
nice-looking sample appears; the seed used is printed and drawn on the panel
for reproducibility.

Saved as a vector PDF with large, legible fonts.
==============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))
from _paths import ROOT, OUT                                       # noqa: E402
from get_default_config import get_default_config
from get_laser_path_functions import get_laser_path_functions

# ------------------------------------------------------------------ config
DT = 1.25e-4
N_PTS = 320

C_BLUE   = (30/255, 100/255, 220/255)
C_ORANGE = (235/255, 90/255, 20/255)
C_PURPLE = (120/255, 60/255, 190/255)

plt.rcParams.update({
    "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 17,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "mathtext.fontset": "cm", "axes.linewidth": 1.0,
})


def hue_cmap(base_rgb, name):
    """Dark (start) -> base -> light (end) colormap of a single hue."""
    r, g, b = base_rgb
    dark  = (0.55*r, 0.55*g, 0.55*b)
    light = (r + 0.80*(1-r), g + 0.80*(1-g), b + 0.80*(1-b))
    return LinearSegmentedColormap.from_list(name, [dark, base_rgb, light])


def get_path(path_type):
    cfg = get_default_config()
    cfg.dt = DT; cfg.sigma = 100e-6; cfg.material.lambda_val = 1.15
    cfg.laser_path.type = path_type
    cfg.laser_path.params.length_x = 0.006
    cfg.laser_path.params.length_y = 0.003
    cfg.laser_path.params.num_interval = 2
    cfg.laser_path.params.x_center = 0.0
    cfg.laser_path.params.y_center = 0.0
    cfg.laser_path.params.dt_path = DT
    a_fun, b_fun = get_laser_path_functions(cfg)
    t = np.linspace(0, N_PTS * DT, N_PTS)
    return a_fun(t) * 1e3, b_fun(t) * 1e3


def corner_rich_path(seed):
    """Corner-rich random polyline that spreads across the scan box.
    Longer segments and larger total distance than the training windows so
    the zig-zag fills the +/-3 x +/-1.5 mm area instead of clustering."""
    rng = np.random.default_rng(seed)
    xmax, ymax = 3.0, 1.5
    pos = np.array([rng.uniform(-2.8, -1.5), rng.uniform(-1.3, 1.3)])
    ang = rng.uniform(0, 2*np.pi)
    pts = [pos.copy()]
    total, target = 0.0, rng.uniform(16.0, 22.0)
    while total < target and len(pts) < 4000:
        if rng.random() < 0.5:
            dang = np.deg2rad(rng.uniform(110, 165)) * rng.choice([-1, 1])
        else:
            dang = np.deg2rad(rng.uniform(30, 110)) * rng.choice([-1, 1])
        ang += dang
        seglen = rng.uniform(0.6, 1.3)           # longer segments -> spreads out
        nxt = pos + seglen * np.array([np.cos(ang), np.sin(ang)])
        if abs(nxt[0]) > xmax:
            ang = np.pi - ang
            nxt = pos + seglen * np.array([np.cos(ang), np.sin(ang)])
        if abs(nxt[1]) > ymax:
            ang = -ang
            nxt = pos + seglen * np.array([np.cos(ang), np.sin(ang)])
        nxt[0] = np.clip(nxt[0], -xmax, xmax)
        nxt[1] = np.clip(nxt[1], -ymax, ymax)
        pts.append(nxt.copy()); total += seglen; pos = nxt
    pts = np.array(pts)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    tt = np.linspace(0, d[-1], N_PTS)
    return np.interp(tt, d, pts[:, 0]), np.interp(tt, d, pts[:, 1])


def draw_path(ax, x, y, cmap, title, margin=0.25):
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    t = np.linspace(0, 1, len(x))
    lc = LineCollection(segs, cmap=cmap, norm=Normalize(0, 1),
                        linewidth=3.0, capstyle="round")
    lc.set_array(t[:-1])
    ax.add_collection(lc)
    ax.plot(x[0], y[0], "o", color=cmap(0.0), ms=8, mec="k", mew=0.7, zorder=5)
    ax.set_title(title, pad=8)
    ax.set_aspect("equal")
    # per-panel limits from the path extent + margin
    dx = (x.max() - x.min()); dy = (y.max() - y.min())
    mx = margin + 0.05 * dx; my = margin + 0.05 * dy
    ax.set_xlim(x.min() - mx, x.max() + mx)
    ax.set_ylim(y.min() - my, y.max() + my)
    ax.set_xlabel("$x$ (mm)")
    ax.grid(True, ls="--", alpha=0.35)


# ------------------------------------------------------------------ build
cmap_blue   = hue_cmap(C_BLUE,   "blueT")
cmap_orange = hue_cmap(C_ORANGE, "orangeT")
cmap_purple = hue_cmap(C_PURPLE, "purpleT")

# random corner-rich sample each run; seed printed + shown for reproducibility
seed = np.random.randint(0, 100000)
print(f"corner-rich seed = {seed}  (re-run for a different sample; "
      f"set seed=... in the script to lock one)")

xv, yv = get_path("VerticalScanPath")
xs, ys = get_path("SpiralScanPath")
xc, yc = corner_rich_path(seed)
xd, yd = get_path("DiagonalScanPath")

fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))

draw_path(axes[0], xv, yv, cmap_blue,   "Vertical (seen)")
draw_path(axes[1], xs, ys, cmap_blue,   "Spiral (seen)")
draw_path(axes[2], xc, yc, cmap_orange, "Corner-rich (seen)")
draw_path(axes[3], xd, yd, cmap_purple, "Diagonal (unseen)")

axes[2].text(0.02, 0.02, f"seed {seed}", transform=axes[2].transAxes,
             fontsize=8, color="0.5", ha="left", va="bottom")

axes[0].set_ylabel("$y$ (mm)")

# ------------------------------------------------------------------ shared time colorbar
fig.subplots_adjust(left=0.05, right=0.995, top=0.90, bottom=0.24, wspace=0.15)#wspace=0.22)
#cax = fig.add_axes([0.30, 0.09, 0.42, 0.035])
cax = fig.add_axes([0.30, 0.02, 0.42, 0.035])
grad = LinearSegmentedColormap.from_list("startend", [(0.25, 0.25, 0.25),
                                                      (0.85, 0.85, 0.85)])
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=grad),
                  cax=cax, orientation="horizontal")
cb.set_label(r"scan time $t$")
cb.set_ticks([0, 1])
cb.set_ticklabels(["start", "end"])

fig.savefig(OUT / "scanpath_library.pdf", bbox_inches="tight")
print("written", OUT / "scanpath_library.pdf")
