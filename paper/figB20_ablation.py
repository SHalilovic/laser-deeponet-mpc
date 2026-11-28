"""Fig. B.20 (Appendix B): offline ablations, from results/G4/offline_ablation.json.

Layout and style of the submitted 'ablation_multipath_summary.png' (Ablation_Eval_MultiPath.py, restyled):
horizon RMSE under the blind protocol, seen = mean over horizontal / vertical / spiral with the sample SD over
these three paths as error bar, unseen = diagonal. The deployed model (N_h = 5, temps trunk, p = 100, w = 128)
is main_corner_s0; the ablation models are abl_*_s0 (same data, split and seed). Vector PDF output.

Output: ablation_offline.pdf.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import ROOT, OUT                                       # noqa: E402
D = json.load(open(ROOT / "results/G4/offline_ablation.json"))
C_BLUE = (30 / 255, 100 / 255, 220 / 255)
C_ORANGE = (235 / 255, 90 / 255, 20 / 255)
C_PURPLE = (120 / 255, 60 / 255, 180 / 255)
SEEN = ("HorizontalScanPath", "VerticalScanPath", "SpiralScanPath")


def stats(r):
    v = np.array([r["per_path"][p] for p in SEEN])
    return v.mean(), v.std(ddof=1), r["per_path"]["DiagonalScanPath"]


A = D["ablation"]
hz = {3: stats(A["abl_Nh3_s0"]), 5: stats(A["main_corner_s0"]), 7: stats(A["abl_Nh7_s0"]), 10: stats(A["abl_Nh10_s0"])}
tv = {"temps": stats(A["main_corner_s0"]), "loc": stats(A["abl_trunk_loc_s0"]), "both": stats(A["abl_trunk_both_s0"])}
pw = {"$p=50$": stats(A["abl_p50_s0"]), "$p=100$": stats(A["main_corner_s0"]), "$p=150$": stats(A["abl_p150_s0"]),
      "$w=64$": stats(A["abl_w64_s0"]), "$w=256$": stats(A["abl_w256_s0"])}
NZ = D["noise"]
sig = [float(s) for s in D["noise_sigmas_K"]]

with plt.rc_context({"font.size": 15}):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    a = ax[0, 0]
    ks = sorted(hz)
    a.plot(ks, [hz[k][2] for k in ks], "s--", color=C_ORANGE, lw=2, ms=8, label="Unseen")
    a.errorbar(ks, [hz[k][0] for k in ks], yerr=[hz[k][1] for k in ks], fmt="o-", color=C_BLUE, lw=2, ms=8,
               capsize=5, label="Seen")
    a.set_xlabel("Horizon $N_h$"); a.set_title("(a) Accuracy vs. horizon")
    for b, d, title in ((ax[0, 1], tv, "(b) Trunk variant"), (ax[1, 0], pw, "(c) Basis $p$ / width $w$")):
        xx = np.arange(len(d)); lab = list(d)
        b.bar(xx - .2, [d[k][0] for k in lab], .4, yerr=[d[k][1] for k in lab], capsize=5, color=C_BLUE, alpha=.8,
              label="Seen")
        b.bar(xx + .2, [d[k][2] for k in lab], .4, color=C_ORANGE, alpha=.8, label="Unseen")
        b.set_xticks(xx); b.set_xticklabels(lab); b.set_title(title)
    c = ax[1, 1]
    for name, col, tag in (("main_corner_s0", C_BLUE, "temps"), ("abl_trunk_loc_s0", C_ORANGE, "loc"),
                           ("abl_trunk_both_s0", C_PURPLE, "both")):
        st = [stats(NZ[name][k]) for k in NZ[name]]
        c.plot(sig, [s[2] for s in st], "s--", color=col, lw=2, ms=7, label=f"{tag} unseen")
        c.errorbar(sig, [s[0] for s in st], yerr=[s[1] for s in st], fmt="o-", color=col, lw=2, ms=7, capsize=4,
                   label=f"{tag} seen")
    c.set_xlabel(r"Feedback noise $\sigma$ (K)"); c.set_title("(d) Measurement-noise robustness")
    c.legend(ncol=2, fontsize=12, framealpha=0.5, loc="center right")
    for a_ in ax.flat:
        a_.set_ylabel("Horizon RMSE (K)")
        a_.grid(alpha=.3)
        if a_ is not c:
            a_.legend(framealpha=0.5, ncol=2 if a_ is ax[1, 0] else 1, loc="upper center" if a_ is ax[1, 0] else "best")
        a_.set_ylim(bottom=0)
    ax[1, 0].set_ylim(0, 31)
    plt.tight_layout()
    fig.savefig(OUT / "ablation_offline.pdf")
print("written", OUT / "ablation_offline.pdf")
for k in ks: print("Nh", k, [round(x, 1) for x in hz[k]])
for k in tv: print(k, [round(x, 1) for x in tv[k]])
for k in pw: print(k, [round(x, 1) for x in pw[k]])
for name in NZ: print(name, [(s, round(stats(NZ[name][k])[0], 1), round(stats(NZ[name][k])[2], 1)) for s, k in zip(sig, NZ[name])])
