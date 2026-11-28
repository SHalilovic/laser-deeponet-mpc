"""Fig. B.21 (Appendix B): SS-AR baseline in the closed loop, from the run log runs/G6/T3__ssar_s0__Diagonal.npz.
Same function as make_fig_closedloop.py (Figs. 11-15); only the run file and the output name differ.

Original docstring of make_fig_closedloop.py:

Style of the submitted figures: the plotting code of MSDeepONet_MPC_Controller_fast_stats.py
(sections 7 and 9: 'Paper_Figure_<tag>_<path>.png' and 'Spatial_Error_Map_<tag>_<path>.png'),
with the same figure sizes, colors, labels and limits. Changes: vector PDF output, slightly larger
font in the time-series figures, more transparent legend boxes, the 135 deg turns of the diagonal
path marked by green dotted lines (no legend entry), and the power axis widened where the power
leaves the submitted range of 10-20 W.

Output: cl_ssar_Diagonal_s0.pdf.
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
# Paper color scheme (as in MSDeepONet_MPC_Controller_fast_stats.py)
C_BLUE = (30 / 255, 100 / 255, 220 / 255)
C_ORANGE = (235 / 255, 90 / 255, 20 / 255)
C_TURN = "#0e5b2a"          # as the turn marker of Fig. 10 (text color of the 'Apply' box in Fig. 9)
TAG = {"base": "base", "corner": "corneraug"}


def load(model, path):
    return np.load(RUNS / f"T3__{model}_s0__{path}.npz", allow_pickle=False)


def turn_times(z):
    c = z["coords"]
    v = np.diff(c, axis=0)
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    turn = np.abs((np.diff(ang) + 180) % 360 - 180)
    idx = np.where(turn > 20)[0] + 1
    groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
    return [DT * g[0] for g in groups if turn[g - 1].sum() > 120]


def timeseries(model, path, tlim, plim, ptick=None, tight=None):
    z = load(model, path)
    truth, predicted, powers = z["truth"], z["T_pred1"], z["P"]
    time_axis = np.arange(1, len(truth) + 1) * DT
    turns = turn_times(z) if path == "Diagonal" else []
    with plt.rc_context({"font.size": 12.5}):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        # (a) surrogate / MPC internal state
        ax1 = axes[0]
        ax2 = ax1.twinx()
        ax1.plot(time_axis, predicted, color=C_BLUE, linestyle='-', linewidth=2, label=r'1-Step Predicted $\widehat{T}_{\max}$')
        ax1.axhline(T_LOWER, color='k', linestyle='--', alpha=0.6)
        ax1.axhline(T_UPPER, color='k', linestyle='--', alpha=0.6)
        if tight is not None:                                  # bound on the one-step prediction, 800 K - delta_1
            ax1.axhline(T_UPPER - tight, color='k', linestyle=':', linewidth=1.5, alpha=0.8)
        ax2.step(time_axis, powers, color=C_ORANGE, linestyle='--', linewidth=2, where='post', label='Laser power')
        # (b) ground-truth verification
        ax3 = axes[1]
        ax4 = ax3.twinx()
        ax3.plot(time_axis, truth, color=C_BLUE, linewidth=2, label=r'FDM reference $T_{\max}$')
        ax3.axhline(T_LOWER, color='k', linestyle='--', alpha=0.6)
        ax3.axhline(T_UPPER, color='k', linestyle='--', alpha=0.6)
        ax4.step(time_axis, powers, color=C_ORANGE, linestyle='--', linewidth=2, where='post', label='Laser power')
        for ax, axp, tag in ((ax1, ax2, '(a)'), (ax3, ax4, '(b)')):
            for t in turns:
                ax.axvline(t, color=C_TURN, linestyle=':', linewidth=1.8, zorder=1)
            ax.set_zorder(axp.get_zorder() + 1)          # temperature drawn on top of the power
            ax.patch.set_visible(False)
            ax.set_title(tag, loc='left', fontweight='bold')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Maximum temperature (K)', color=C_BLUE)
            axp.set_ylabel('Laser power (W)', color=C_ORANGE)
            ax.set_ylim(*tlim)
            axp.set_ylim(*plim)
            if ptick is not None:
                axp.set_yticks(ptick)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = axp.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc='upper right', framealpha=0.5)
        plt.tight_layout()
        f = OUT / f"cl_{model}_{path}_s0.pdf"
        fig.savefig(f)
        plt.close(fig)
    print("written", f)



timeseries("ssar", "Diagonal", (500, 900), (4, 20), ptick=[4, 8, 12, 16, 20])   # power dips to 5.9 W
