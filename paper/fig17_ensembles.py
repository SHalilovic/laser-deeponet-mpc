"""Fig. 18 (Revision 1): FDM reference on the unseen diagonal for the ensemble MPC (O2) and the MSD-H
ensemble MPC with start-up margins (O8), in the style of Figs. 11-16 (MSDeepONet_MPC_Controller_fast_stats.py).

Inputs: runs/O2T/T2__ens__margin__Diagonal.npz and runs/O8BT/T2__msdh_ens__startup__Diagonal.npz.
Output: cl_ens_msdh_Diagonal.pdf.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import ROOT, OUT                                       # noqa: E402
RUN_ENS, RUN_MSDH = ROOT / "runs/O2T/T2__ens__margin__Diagonal.npz", ROOT / "runs/O8BT/T2__msdh_ens__startup__Diagonal.npz"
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
    for ax, f, tag in ((axes[0], RUN_ENS, "(a) Ensemble"), (axes[1], RUN_MSDH, "(b) MSD-H ensemble")):
        z = np.load(f, allow_pickle=False)
        truth, powers = z["truth"], z["P"]
        t = np.arange(1, len(truth) + 1) * DT
        axp = ax.twinx()
        ax.plot(t, truth, color=C_BLUE, linewidth=2, label=r'FDM reference $T_{\max}$')
        ax.axhline(T_LOWER, color='k', linestyle='--', alpha=0.6)
        ax.axhline(T_UPPER, color='k', linestyle='--', alpha=0.6)
        axp.step(t, powers, color=C_ORANGE, linestyle='--', linewidth=2, where='post', label='Laser power')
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
    fig.savefig(OUT / "cl_ens_msdh_Diagonal.pdf")
print("written", OUT / "cl_ens_msdh_Diagonal.pdf")
