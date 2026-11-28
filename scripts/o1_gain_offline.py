"""O1 design: bias-correction gain alpha from the G5 calibration logs (calibration scans only).
d_k = (1 - a) d_{k-1} + a (T_max(t_k) - T_hat_raw(k | k-1)),  corrected T_hat_i = T_hat_raw_i + d_k.
Residual along each plan: u_i = T_FDM(k+i | plan_k) - (T_hat_raw_i(k) + d_k), settled k >= 10.
Design record of lmpc/options.py BIAS_GAIN (run on 15 Nov 2026 on a CPU).
Usage: python scripts/o1_gain_offline.py <v3 folder with runs/G5> <round> <comma list of gains>"""
import sys, json, math, numpy as np
from pathlib import Path
S = Path(sys.argv[1]); r = int(sys.argv[2])
PATHS = ["H6x3N2", "H5x3N3", "H4x2N2", "V5x3N2", "V6x2N4", "V4x3N2", "S6N3", "S6N4"]
def q(x, p=0.95):
    x = np.sort(x); n = len(x); return x[min(math.ceil((n + 1) * p), n) - 1]
res = {}
for a in [float(x) for x in sys.argv[3].split(",")]:
    U, B1 = [], []
    for s in range(5):
        for p in PATHS:
            d = np.load(S / f"runs/G5/CAL_r{r}__main_corner_s{s}__{p}.npz")
            Tp, Tr, p1, tr = d["T_pred"], d["T_roll"], d["T_pred1"], d["truth"]
            n = len(tr); dk = np.zeros(n); prev = 0.0
            for k in range(1, n):
                e = tr[k - 1] - p1[k - 1]            # T_max(t_k) - T_hat_raw(k|k-1)
                prev = (1 - a) * prev + a * e; dk[k] = prev
            U.append((Tr - (Tp + dk[:, None]))[10:])
    U = np.concatenate(U)
    res[a] = dict(rms=np.sqrt((U ** 2).mean(0)), mean=U.mean(0), q95=[q(U[:, i]) for i in range(5)], q05=[-q(-U[:, i]) for i in range(5)],
                  rms_h=float(np.sqrt((U ** 2).mean())), width=float(np.mean([q(U[:, i]) - (-q(-U[:, i])) for i in range(5)])))
for a, v in res.items():
    print(f"alpha {a:.1f}: horizon RMS {v['rms_h']:.2f} K | per-step RMS {np.round(v['rms'],1).tolist()} | mean {np.round(v['mean'],1).tolist()} | q95 {np.round(v['q95'],1).tolist()} | q05 {np.round(v['q05'],1).tolist()} | 90% width {v['width']:.1f}")
