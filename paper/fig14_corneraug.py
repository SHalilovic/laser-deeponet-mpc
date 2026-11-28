"""Combined closed-loop figure (Revision 1, Step 14): FDM ground truth and applied power with the corner-augmented
surrogate (seed 0, no margins) on (a) the unseen diagonal and (b) the seen vertical scan path. It replaces the two
time-series figures of the corner-augmented MPC (panels (b) of the former Figs. 14 and 15), in the style of Fig. 18.

Inputs: runs/G6/T2__corner_s0__<path>.npz. Output: cl_corner_s0.pdf.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import ROOT, OUT                                       # noqa: E402
RUNS = ROOT / "runs/G6"
DT = 1.25e-4
T_LOWER, T_UPPER = 760.0, 800.0
C_BLUE = (30 / 255, 100 / 255, 220 / 255)
C_ORANGE = (235 / 255, 90 / 255, 20 / 255)
C_TURN = "#0e5b2a"


def turn_times(c):
    v = np.diff(c, axis=0)
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    turn = np.abs((np.diff(ang) + 180) % 360 - 180)
    idx = np.where(turn > 20)[0] + 1
    groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
    return [DT * g[0] for g in groups if turn[g - 1].sum() > 120]


with plt.rc_context({"font.size": 12.5}):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, path, tag in ((axes[0], "Diagonal", "(a) Diagonal (unseen)"), (axes[1], "Vertical", "(b) Vertical (seen)")):
        z = np.load(RUNS / f"T2__corner_s0__{path}.npz", allow_pickle=False)
        truth, powers = z["truth"], z["P"]
        t = np.arange(1, len(truth) + 1) * DT
        axp = ax.twinx()
        ax.plot(t, truth, color=C_BLUE, linewidth=2, label=r'FDM reference $T_{\max}$')
        ax.axhline(T_LOWER, color='k', linestyle='--', alpha=0.6)
        ax.axhline(T_UPPER, color='k', linestyle='--', alpha=0.6)
        axp.step(t, powers, color=C_ORANGE, linestyle='--', linewidth=2, where='post', label='Laser power')
        if path == "Diagonal":
            for tt in turn_times(z["coords"]):
                ax.axvline(tt, color=C_TURN, linestyle=':', linewidth=1.8, zorder=1)
        ax.set_zorder(axp.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_title(tag, loc='left', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Maximum temperature (K)', color=C_BLUE)
        axp.set_ylabel('Laser power (W)', color=C_ORANGE)
        ax.set_ylim(500, 900)
        axp.set_ylim(8, 20)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axp.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='upper right', framealpha=0.5)
    plt.tight_layout()
    fig.savefig(OUT / "cl_corner_s0.pdf")
print("written", OUT / "cl_corner_s0.pdf")
