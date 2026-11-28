"""Offline validation figure (Section 5.1, Revision 1).

Blind-protocol multi-step predictions (non-overlapping Nh = 5 windows, 320 predicted steps) of the
MS-DeepONet trained on D_corner (seed 0) and, in variant B, of the one trained on D_base (seed 0),
against the FDM reference, for realization 0 of the spiral (seen) and diagonal (unseen) test runs.

Inputs: results/G4/offline_traces.npz (predictions and truth) and runs/data_G3/S4 (test runs: power, positions).
Output: offline_validation_r1.pdf (variant B: corner and base model).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import ROOT, OUT                                       # noqa: E402
TRACES, RUNS, VAR = ROOT / "results/G4/offline_traces.npz", ROOT / "runs/data_G3/S4", "B"
DT = 1.25e-4
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm", "font.size": 13,
                     "axes.titlesize": 15, "axes.labelsize": 15, "legend.fontsize": 12,
                     "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})
C_TRUTH, C_CORNER, C_BASE, C_POW = "#1f5fd6", "#e8591a", "0.35", "#7b3fd4"
C_TURN = "#0e5b2a"   # text color of the "Apply" box in Fig. 9 (cOut!70!black, cOut = RGB 20,130,60)

tr = np.load(TRACES)
cases = [("SpiralScanPath", "persistent", "sim_0019_SpiralScanPath_persistent_r0.npz", "Spiral"),
         ("DiagonalScanPath", "persistent", "sim_0028_DiagonalScanPath_persistent_r0.npz", "Diagonal"),
         ("SpiralScanPath", "hf_random", "sim_0022_SpiralScanPath_hf_random_r0.npz", "Spiral"),
         ("DiagonalScanPath", "hf_random", "sim_0031_DiagonalScanPath_hf_random_r0.npz", "Diagonal")]
exc = {"persistent": "Persistent excitation", "hf_random": "High-frequency random excitation"}

fig = plt.figure(figsize=(12.56, 7.92))
gs = fig.add_gridspec(5, 2, height_ratios=[3.0, 0.95, 0.55, 3.0, 0.95], hspace=0.12, wspace=0.22)
for i, (path, prof, fn, name) in enumerate(cases):
    r, c = divmod(i, 2)
    ax = fig.add_subplot(gs[3 * r, c])
    axp = fig.add_subplot(gs[3 * r + 1, c], sharex=ax)
    z = np.load(RUNS / fn, allow_pickle=False)
    truth = tr[f"main_corner_s0__{path}__{prof}__truth"]
    assert np.allclose(truth, z["tmax"][1:1 + len(truth)])          # frames 1..320
    t = DT * (np.arange(len(truth)) + 2)                             # frame j is at t_{j+1}
    ax.plot(t, truth, color=C_TRUTH, lw=1.6, label="FDM reference", zorder=3)
    if VAR == "B":
        ax.plot(t, tr[f"main_base_s0__{path}__{prof}__pred"], color=C_BASE, lw=1.1, ls="-",
                label=r"MS-DeepONet, $\mathcal{D}_{\mathrm{base}}$", zorder=2)
    lab = r"MS-DeepONet, $\mathcal{D}_{\mathrm{corner}}$" if VAR == "B" else "MS-DeepONet"
    ax.plot(t, tr[f"main_corner_s0__{path}__{prof}__pred"], color=C_CORNER, lw=1.5, ls="--", label=lab, zorder=4)
    if path == "DiagonalScanPath":                                   # first 135 deg turn (frame 39)
        pos = z["positions"]
        v = np.diff(pos, axis=0)
        ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        k = int(np.argmax(np.abs((np.diff(ang) + 180) % 360 - 180) > 90)) + 1
        for a in (ax, axp):
            a.axvline(DT * (k + 1), color=C_TURN, lw=1.8, ls=":", zorder=5)
        ax.text(DT * (k + 1) + 4e-4, 0.04, r"$135^\circ$ turn", transform=ax.get_xaxis_transform(),
                fontsize=12.5, color=C_TURN, zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.set_title(f"{name} — {exc[prof]}")
    ax.set_ylabel(r"$T_{\max}$ (K)")
    ax.grid(alpha=0.3)
    plt.setp(ax.get_xticklabels(), visible=False)
    P = z["power"][1:1 + len(truth)]
    axp.step(t, P, where="pre", color=C_POW, lw=1.0)
    axp.set_ylim(-1, 21)
    axp.set_yticks([0, 20])
    axp.set_ylabel(r"$P$ (W)")
    axp.grid(alpha=0.3)
    axp.set_xlim(0, t[-1] + DT)
    if r == 1:
        axp.set_xlabel("Time (s)")
    if i == 0:
        handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=len(labels), frameon=False,
           fontsize=13)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "offline_validation_r1.pdf", bbox_inches="tight")
print("written", OUT / "offline_validation_r1.pdf")
