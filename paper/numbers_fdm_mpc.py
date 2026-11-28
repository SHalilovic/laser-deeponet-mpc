"""Comparison with the MPC that uses the FDM as its predictor (G8 'oracle'): economic cost (power and smoothness
terms of Eq. (6a) on the applied powers) and time inside the window, settled steps k >= 10."""
import json
import numpy as np
from _paths import ROOT, OUT                                       # noqa: E402
U = str(ROOT / "runs") + "/"
B = U
RUNS = {
    "oracle": U + "G8/OR__{p}.npz",
    "corner_delta_s0": U + "G6/T2__cornerdelta_s0__{p}.npz",
    "ens": B + "O2T/T2__ens__margin__{p}.npz",
    "msdh_ens": B + "O8BT/T2__msdh_ens__startup__{p}.npz",
    "hpol_s0": B + "O8BE/PO__hpol_s0__filter__{p}.npz",
}
def costs(P, T):
    Pb = P / 20.0
    power = Pb ** 2
    smooth = 10.0 * np.r_[0.0, np.diff(Pb)] ** 2
    under = np.maximum(0.0, 760.0 - T)
    return power, smooth, under
out = {}
for p in ("Vertical", "Spiral", "Diagonal"):
    for name, f in RUNS.items():
        z = np.load(f.format(p=p), allow_pickle=False)
        P, T = z["P"], z["truth"]
        pw, sm, un = costs(P, T)
        st = np.arange(len(T)) >= 10
        out[f"{name}|{p}"] = dict(econ=float(pw[st].sum() + sm[st].sum()), inside=float(100 * np.mean((T[st] >= 760) & (T[st] <= 800))),
                                  under_Kms=float(un[st].sum() * 0.125), meanP=float(P[st].mean()), n800=int((T[st] > 800).sum()))
    o = out[f"oracle|{p}"]
    for name in RUNS:
        a = out[f"{name}|{p}"]
        print(f"{p:9s} {name:16s} econ {a['econ']:7.2f} ratio {a['econ']/o['econ']:.3f} inside {a['inside']:5.1f}% under {a['under_Kms']:7.1f} K ms  P {a['meanP']:.2f} n800 {a['n800']}")
json.dump(out, open(OUT / "numbers_fdm_mpc.json", "w"), indent=1)
