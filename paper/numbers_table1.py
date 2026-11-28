"""Table 1 (Revision 1, Step 09): offline horizon RMSE per path (mean over the three excitation
classes), mean and sample SD over seeds; worst absolute error over seeds and runs.
Inputs: results/G4/offline_table1.json (main_base, main_corner; 5 seeds) and results/O7M/offline.json
(main_corner, msdh, tide_L10, lstm, ssar)."""
import json, sys
import numpy as np
from _paths import ROOT, OUT                                       # noqa: E402
G4 = json.load(open(ROOT / "results/G4/offline_table1.json"))["table"]
O7 = json.load(open(ROOT / "results/O7M/offline.json"))["models"]
P = ["HorizontalScanPath", "VerticalScanPath", "SpiralScanPath", "DiagonalScanPath"]
C = ["persistent", "hf_random", "bang_bang"]
out = {}
def row(per_path_seed, max_seen, max_unseen, n):
    r = {p: (float(np.mean(v)), float(np.std(v, ddof=1))) for p, v in per_path_seed.items()}
    r["max_seen"], r["max_unseen"], r["n"] = max_seen, max_unseen, n
    return r
for m in ("base", "corner"):
    t = G4[m]
    pps = {p: np.array([np.mean([t[p][c]["per_seed"][s] for c in C]) for s in range(5)]) for p in P}
    for p in P:   # consistency with the stored mean over classes
        assert np.allclose(pps[p], t[p]["mean_over_classes"]["per_seed"]), p
    mx = {p: t[p]["max_abs_K"] for p in P}
    out["MS-DeepONet " + m] = row(pps, mx, None, 5)
for g in ("main_corner", "msdh", "tide_L10", "lstm", "ssar"):
    ms = sorted(k for k in O7 if k.startswith(g + "_s"))
    pps = {p: np.array([np.mean([O7[k]["table1"][p][c] for c in C]) for k in ms]) for p in P}
    ms_seen = max(O7[k]["seen"]["max_abs_K"] for k in ms)
    ms_un = max(O7[k]["unseen"]["max_abs_K"] for k in ms)
    steps_seen = np.mean([O7[k]["seen"]["rmse_per_step_K"] for k in ms], axis=0)
    steps_un = np.mean([O7[k]["unseen"]["rmse_per_step_K"] for k in ms], axis=0)
    r = row(pps, ms_seen, ms_un, len(ms))
    r["steps_seen"], r["steps_unseen"] = steps_seen.tolist(), steps_un.tolist()
    r["pooled_seen"] = (float(np.mean([O7[k]["seen"]["rmse_horizon_K"] for k in ms])), float(np.std([O7[k]["seen"]["rmse_horizon_K"] for k in ms], ddof=1)))
    r["pooled_unseen"] = (float(np.mean([O7[k]["unseen"]["rmse_horizon_K"] for k in ms])), float(np.std([O7[k]["unseen"]["rmse_horizon_K"] for k in ms], ddof=1)))
    r["bias_unseen"] = float(np.mean([O7[k]["unseen"]["mean_signed_K"] for k in ms]))
    out[g] = r
# per-class means (corner, base) for the text
for m in ("base", "corner"):
    for p in P:
        out[f"cls_{m}_{p}"] = [G4[m][p][c]["mean"] for c in C]
json.dump(out, open(OUT / "numbers_table1.json", "w"), indent=1)
for k, r in out.items():
    if k.startswith("cls_"):
        print(k, " ".join(f"{x:.2f}" for x in r)); continue
    s = " | ".join(f"{r[p][0]:.1f} ± {r[p][1]:.1f}" for p in P)
    print(f"{k:22s} n={r['n']} | {s} | max seen {r['max_seen']} unseen {r['max_unseen']}")
    if "steps_seen" in r:
        print("     steps seen", np.round(r["steps_seen"], 1), "unseen", np.round(r["steps_unseen"], 1), "pooled", np.round(r["pooled_seen"], 2), np.round(r["pooled_unseen"], 2), "bias_un %.1f" % r["bias_unseen"])
