"""O2 design preview: does averaging corner models reduce the plan-prediction error?
On the G5 round-1 calibration logs (plans optimized with model s), compare models NOT used in
the optimization: each single model s' != s vs the mean of the 4 models != s (leave-one-out).
Also: normalized score u / sd (sd = spread of the 4) for the uncertainty-scaled margin.
Design preview (15 Nov 2026, CPU): mean of 4 models RMS 10.45 K vs 11.06 K single.
Usage: python scripts/o2_ensemble_offline.py <code folder> <models folder> <v3 folder with runs/G5>"""
import sys, math, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from lmpc.models.store import Surrogate
M = Path(sys.argv[2]); S = Path(sys.argv[3])
PATHS = ["H6x3N2", "H5x3N3", "H4x2N2", "V5x3N2", "V6x2N4", "V4x3N2", "S6N3", "S6N4"]
sur = [Surrogate(M / f"main_corner_s{s}") for s in range(5)]
def q(x, p=0.95):
    x = np.sort(x); n = len(x); return x[min(math.ceil((n + 1) * p), n) - 1]
single, ens, sd_all, own = [], [], [], []
per_path = {p: dict(single=[], ens=[]) for p in PATHS}
for s in range(5):
    for p in PATHS:
        d = np.load(S / f"runs/G5/CAL_r1__main_corner_s{s}__{p}.npz")
        U = np.concatenate([d["P_plan"][..., None], d["rows"]], axis=-1)[10:]
        Y = d["y"][10:]; Tr = d["T_roll"][10:]
        assert np.allclose(sur[s].predict(U, Y), d["T_pred"][10:], atol=1e-6)     # logged predictions = model s
        preds = np.stack([sur[m].predict(U, Y) for m in range(5) if m != s])      # (4, n, Nh)
        own.append(Tr - d["T_pred"][10:])
        single.append((Tr[None] - preds).reshape(-1, 5)); ens.append(Tr - preds.mean(0))
        sd_all.append(preds.std(0, ddof=1))
        per_path[p]["single"].append((Tr[None] - preds).reshape(-1, 5)); per_path[p]["ens"].append(Tr - preds.mean(0))
own, single, ens, sd = map(np.concatenate, (own, single, ens, sd_all))
for name, u in (("model used by the MPC (own)", own), ("other single models", single), ("mean of the 4 others", ens)):
    print(f"{name:30s} RMS per step {np.round(np.sqrt((u**2).mean(0)),2).tolist()}  q95 {np.round([q(u[:,i]) for i in range(5)],1).tolist()}  mean {np.round(u.mean(0),1).tolist()}")
print("ensemble sd (4 models): median", np.round(np.median(sd, 0), 2).tolist(), "p90", np.round(np.percentile(sd, 90, 0), 2).tolist())
z = ens / np.sqrt(sd ** 2 + 1.0)
c = [q(z[:, i]) for i in range(5)]
print("normalized score q95 c_i", np.round(c, 2).tolist(), "-> margin c*sqrt(sd^2+1): median", np.round([np.median(c[i] * np.sqrt(sd[:, i] ** 2 + 1)) for i in range(5)], 1).tolist(),
      "p90", np.round([np.percentile(c[i] * np.sqrt(sd[:, i] ** 2 + 1), 90) for i in range(5)], 1).tolist())
print("corr(|u|, sd) per step", np.round([np.corrcoef(np.abs(ens[:, i]), sd[:, i])[0, 1] for i in range(5)], 2).tolist())
for p in PATHS:
    a = np.concatenate(per_path[p]["single"]); b = np.concatenate(per_path[p]["ens"])
    print(f"  {p:7s} q95 step1 single {q(a[:,0]):5.1f} ens {q(b[:,0]):5.1f} | RMS single {np.sqrt((a**2).mean()):5.1f} ens {np.sqrt((b**2).mean()):5.1f}")
