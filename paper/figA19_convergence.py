"""Fig. A.19 (Appendix A): convergence of the reference model.

Inputs (stage G2):
  runs/convergence_G2/<signal>/<config>.npz   (tmax per control step)
  results/convergence_G2/pairs.csv             (successive refinement differences)
Output: convergence_reference_v3.pdf

(a) T_max(t) for the seeded piecewise excitation on the vertical path.
(b) RMS change of T_max over the settled steps (k >= 10) when a direction is
    refined once more, versus the spacing of the coarser level.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import ROOT, OUT                                       # noqa: E402
RUNS = ROOT / "runs" / "convergence_G2"
PAIRS = ROOT / "results" / "convergence_G2" / "pairs.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

DT_MS = 0.125


def tmax(signal, cfg):
    with np.load(RUNS / signal / f"{cfg}.npz", allow_pickle=False) as d:
        return d["tmax"].copy(), d["power"].copy()


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.8, 3.5),
                                 gridspec_kw=dict(width_ratios=[1.75, 1.0], wspace=0.28))

# ---------------- (a) time series ----------------
sig = "pwvert"
# line styles of Fig. 10 (top right): reference blue solid, coarse model grey thin, tested model orange dashed
curves = [
    ("ref_z8_xy2_m2", "6.25 / 50 µm (finest)", dict(color="#1f5fd6", lw=1.6, zorder=3)),
    ("z1_xy1_m2", "50 / 100 µm", dict(color="0.35", lw=1.0, ls="-", zorder=2)),
    ("z4_xy2_m2", "12.5 / 50 µm (production)", dict(color="#e8591a", lw=1.3, ls="--", zorder=4)),
]
for cfg, lab, st in curves:
    T, P = tmax(sig, cfg)
    t = DT_MS * (np.arange(len(T)) + 1)
    ax_a.plot(t, T, label=lab, **st)
ax_a.set_xlim(0, t[-1])
# zoom on the hottest plateau, where the coarse grid differs most
axi = ax_a.inset_axes([0.53, 0.70, 0.30, 0.27])
for cfg, lab, st in curves:
    T, P = tmax(sig, cfg)
    t = DT_MS * (np.arange(len(T)) + 1)
    axi.plot(t, T, **st)
axi.set_xlim(29.5, 33.0); axi.set_ylim(1030, 1170)
axi.tick_params(labelsize=7)
axi.yaxis.tick_right()
axi.grid(alpha=0.3)
ax_a.indicate_inset_zoom(axi, edgecolor="0.4")
ax_a.set_xlabel("Time (ms)")
ax_a.set_ylabel(r"$T_{\max}$ (K)")
ax_a.set_title("(a) Peak temperature, piecewise power on the vertical path", fontsize=9.5)
ax_a.grid(alpha=0.3)
ax_a.set_ylim(450, 1500)
ax_a.legend(loc="upper left", ncol=1, framealpha=0.95, fontsize=7.5,
            title="top cell / in-plane spacing", title_fontsize=7.5)

# ---------------- (b) successive refinement ----------------
rows = list(csv.DictReader(open(PAIRS)))
top_um = {"z1": 50.0, "z2": 25.0, "z4": 12.5, "z8": 6.25}
xy_um = {"xy1": 100.0, "xy2": 50.0, "xy4": 25.0}


def series(direction):
    out = {}
    for r in rows:
        if r["direction"] != direction:
            continue
        z, xy, _ = r["coarse"].split("_")
        h = top_um[z] if direction == "depth" else xy_um[xy]
        out.setdefault(h, []).append(float(r["rms_settled"]))
    hs = np.array(sorted(out))
    v = [np.array(out[h]) for h in hs]
    return hs, np.array([x.mean() for x in v]), np.array([x.min() for x in v]), np.array([x.max() for x in v])


for direction, lab, col, mk in [("depth", "depth (top cell size)", "#1a8a3c", "o"),
                                ("inplane", "in plane (spacing)", "#7b3fd4", "s")]:
    h, m, lo, hi = series(direction)
    ax_b.errorbar(h, m, yerr=[m - lo, hi - m], color=col, marker=mk, ms=6, lw=1.6,
                  capsize=3, label=lab)
hh = np.array([10.0, 60.0])
ax_b.plot(hh, 1.1 * (hh / 12.5) ** 2, color="0.4", lw=1.0, ls="-.", label="slope 2")
ax_b.axhline(2.0, color="#c0392b", lw=1.0, ls="--", label="2 K tolerance")
ax_b.set_xscale("log")
ax_b.set_yscale("log")
ax_b.set_xticks([12.5, 25, 50, 100])
ax_b.set_xticklabels(["12.5", "25", "50", "100"])
ax_b.minorticks_off()
ax_b.set_xlim(8, 130)
ax_b.set_ylim(0.3, 40)
ax_b.set_xlabel("Spacing of the coarser level (µm)")
ax_b.set_ylabel(r"RMS change of $T_{\max}$ (K)")
ax_b.set_title("(b) Change under further refinement", fontsize=9.5)
ax_b.grid(alpha=0.3, which="both")
ax_b.legend(loc="lower right", framealpha=0.95)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "convergence_reference_v3.pdf", bbox_inches="tight")
print("written", OUT / "convergence_reference_v3.pdf")
