"""Fig. 21 (Revision 1, v2): objective cost terms over time on the unseen diagonal for the MPC with the FDM as predictor
(G8) and the surrogate controllers, settled steps k >= 10. (a) cumulative power and smoothness terms J_P of
Eq. (6a) on the applied power, (b) cumulative slack term J_eps = w_eps sum eps_k with eps_k = max(0, 760 K - T_max,k)
from the FDM ground truth (v1 showed sum eps_k * dt in K ms). Style of Figs. 11-18.

Inputs: runs/G8, runs/G6, runs/O2T, runs/O8BT, runs/O8BE. Output: cost_time_Diagonal.pdf.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import ROOT, OUT                                       # noqa: E402
U = str(ROOT / "runs") + "/"
B = str(ROOT / "runs") + "/"
DT = 1.25e-4
RUNS = [  # file, label, color, style
    (U + "G8/OR__Diagonal.npz", "MPC with FDM", "k", "-"),
    (U + "G6/T2__cornerdelta_s0__Diagonal.npz", r"Corner-aug. $+\,\delta$ (seed 0)", (235 / 255, 90 / 255, 20 / 255), "-"),
    (B + "O2T/T2__ens__margin__Diagonal.npz", r"Ensemble $+\,\delta$", "0.55", "-"),
    (B + "O8BT/T2__msdh_ens__startup__Diagonal.npz", r"MSD-H ens. $+\,\delta$", (30 / 255, 100 / 255, 220 / 255), "-"),
    (B + "O8BE/PO__hpol_s0__filter__Diagonal.npz", "MSD-H policy (seed 0)", (130 / 255, 50 / 255, 160 / 255), "--"),
]
C_TURN = "#0e5b2a"


def turn_times(c):
    v = np.diff(c, axis=0)
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    turn = np.abs((np.diff(ang) + 180) % 360 - 180)
    idx = np.where(turn > 20)[0] + 1
    groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
    return [DT * g[0] for g in groups if turn[g - 1].sum() > 120]


with plt.rc_context({"font.size": 12.5}):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for f, lab, col, ls in RUNS:
        z = np.load(f, allow_pickle=False)
        P, T = z["P"], z["truth"]
        Pb = P / 20.0
        econ = Pb ** 2 + 10.0 * np.r_[0.0, np.diff(Pb)] ** 2
        under = 2.0e3 * np.maximum(0.0, 760.0 - T) / 1e6      # w_eps * eps_k (w_eps = 2e3 1/K), in 1e6
        k = np.arange(len(T)); st = k >= 10
        t = (k[st] + 1) * DT
        ax1.plot(t, np.cumsum(econ[st]), color=col, ls=ls, lw=2, label=lab)
        ax2.plot(t, np.cumsum(under[st]), color=col, ls=ls, lw=2, label=lab)
    for tt in turn_times(z["coords"]):
        for ax in (ax1, ax2):
            ax.axvline(tt, color=C_TURN, linestyle=":", linewidth=1.8, zorder=0)
    ax1.set_title("(a) Power and smoothness terms", loc="left", fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(r"Cumulative objective cost $J_P$ (-)")
    ax2.set_title("(b) Slack term (lower bound)", loc="left", fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel(r"Cumulative objective cost $J_\epsilon$ ($\times 10^{6}$)")
    ax2.legend(loc="upper left", framealpha=0.5)
    plt.tight_layout()
    fig.savefig(OUT / "cost_time_Diagonal.pdf")
print("written", OUT / "cost_time_Diagonal.pdf")
