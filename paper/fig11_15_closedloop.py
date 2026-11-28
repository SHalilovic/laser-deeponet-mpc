"""Closed-loop figures of Sections 5.2-5.3 (Revision 1), from the G6 run logs (seed 0).

Style of the submitted figures: the plotting code of MSDeepONet_MPC_Controller_fast_stats.py
(sections 7 and 9: 'Paper_Figure_<tag>_<path>.png' and 'Spatial_Error_Map_<tag>_<path>.png'),
with the same figure sizes, colors, labels and limits. Changes: vector PDF output, slightly larger
font in the time-series figures, more transparent legend boxes, the 135 deg turns of the diagonal
path marked by green dotted lines (no legend entry), and the power axis widened where the power
leaves the submitted range of 10-20 W.

Inputs: runs/G6/T2__<model>_s0__<path>.npz and results/G5/delta.json (delta_1 of seed 0 for Fig. 15).
Outputs: cl_base_Vertical_s0.pdf (Fig. 11), cl_base_Diagonal_s0.pdf (Fig. 12), cl_errmap_<model>_Diagonal_s0_shade.pdf
(Fig. 13), cl_cornerdelta_Diagonal_s0.pdf (Fig. 15).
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
    return np.load(RUNS / f"T2__{model}_s0__{path}.npz", allow_pickle=False)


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


def errmap(model, edge=True, shade=None):
    """edge=True: thin black outline; edge=False: no outline; shade=f: outline in the color of the
    circle, darkened by the factor f (RGB scaled by f)."""
    """Spatial error map at print size (0.49 of the 466 pt text width), text slightly below the caption size."""
    z = load(model, "Diagonal")
    residual = z["T_pred1"] - z["truth"]
    n = len(residual)
    with plt.rc_context({"font.size": 6.3, "axes.labelsize": 6.3, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig = plt.figure(figsize=(3.35, 2.75))
        x_path_mm = z["coords"][1:n + 1, 0] * 1000
        y_path_mm = z["coords"][1:n + 1, 1] * 1000
        max_err_plot = np.max(np.abs(residual))
        if shade is None:
            ec, lw = ('black', 0.12) if edge else ('face', 0.0)
        else:
            rgba = plt.get_cmap('coolwarm')(plt.Normalize(-max_err_plot, max_err_plot)(residual))
            ec = np.column_stack([shade * rgba[:, :3], np.ones(len(rgba))])
            lw = 0.3
        scatter = plt.scatter(x_path_mm, y_path_mm, c=residual, cmap='coolwarm',
                              s=9, vmin=-max_err_plot, vmax=max_err_plot,
                              edgecolor=ec, linewidth=lw, zorder=3)
        cbar = plt.colorbar(scatter)
        cbar.set_label(r'Prediction error $\widehat{T}_{\max} - T_{\max}$ (K)', rotation=90, labelpad=4)
        cbar.ax.tick_params(labelsize=5.8)
        plt.xlabel('$x$ (mm)')
        plt.ylabel('$y$ (mm)')
        plt.grid(True, linestyle='--', linewidth=0.4, alpha=0.6, zorder=0)
        plt.axis('equal')
        f = OUT / (f"cl_errmap_{model}_Diagonal_s0_shade.pdf" if shade is not None else
                   f"cl_errmap_{model}_Diagonal_s0.pdf" if edge else f"cl_errmap_{model}_Diagonal_s0_noedge.pdf")
        plt.savefig(f, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)
    print("written", f, "color limit %.1f K" % max_err_plot)


timeseries("base", "Vertical", (500, 900), (10, 20))
timeseries("base", "Diagonal", (500, 1100), (0, 30), ptick=[0, 5, 10, 15, 20])   # 20 W at the height of 900 K
errmap("base", shade=0.7)
errmap("corner", shade=0.7)
import json                                                         # noqa: E402
DELTA1 = json.load(open(ROOT / "results/G5/delta.json"))["models"]["main_corner_s0"]["delta_K"][0]
timeseries("cornerdelta", "Diagonal", (500, 900), (8, 20), tight=DELTA1)   # bound 800 K - delta_1 (seed 0)
