"""Table 2 rows for the ensemble, MSD-H ensemble, TiDE ensemble (start-up margins, O8) and LSTM (O6) MPC,
from the run logs, with the definitions of t2_numbers.py (settled k >= 10, sample SD over seeds)."""
import json, numpy as np
from _paths import ROOT, OUT                                       # noqa: E402
B = str(ROOT / "runs") + "/"
SETS = {
    "ens": [B + "O2T/T2__ens__margin__{p}.npz"],
    "msdh_ens": [B + "O8BT/T2__msdh_ens__startup__{p}.npz"],
    "tide_ens": [B + "O8AT/T2__tide_ens__startup__{p}.npz"],
    "lstm": [B + f"O6T/T2__lstm_s{s}__margin__{{p}}.npz" for s in range(3)],
}
out = {}
for name, files in SETS.items():
    for p in ("Vertical", "Spiral", "Diagonal"):
        rows = []
        for f in files:
            z = np.load(f.format(p=p), allow_pickle=False)
            T, p1, P = z["truth"], z["T_pred1"], z["P"]
            st = np.arange(len(T)) >= 10; e = (p1 - T)[st]
            rows.append(dict(maxT=T[st].max(), n800=int((T[st] > 800).sum()), under=100 * np.mean(T[st] < 760),
                             rms=np.sqrt(np.mean(e ** 2)), maxe=np.abs(e).max(), meane=e.mean(), P=P[st].mean(),
                             dP=np.abs(np.diff(P[st])).mean(), solve=1e3 * np.mean(z["solve_s"]),
                             fail=int((~z["success"]).sum()), su_over=int((T[1:10] > 800).sum()), su_max=float(T[:10].max())))
        a = {}
        for k in ("maxT", "under", "rms", "maxe", "meane", "P", "dP", "solve"):
            v = np.array([r[k] for r in rows], float)
            a[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, max=float(v.max()))
        a["n800_total"] = sum(r["n800"] for r in rows); a["fail"] = sum(r["fail"] for r in rows)
        a["su_over"] = sum(r["su_over"] for r in rows); a["su_max"] = max(r["su_max"] for r in rows); a["n"] = len(rows)
        out[f"{name}|{p}"] = a
        f = lambda k: f"{a[k]['mean']:.1f}" + (f"±{a[k]['sd']:.1f}" if a[k]['sd'] is not None else "")
        print(f"{name:9s}{p:9s} n={a['n']} maxT {f('maxT')} n800 {a['n800_total']} under {f('under')} rms {f('rms')} maxe {a['maxe']['max']:.1f} e {a['meane']['mean']:+.1f} P {a['P']['mean']:.2f} dP {a['dP']['mean']:.2f} solve {a['solve']['mean']:.0f} fail {a['fail']} startup>800 {a['su_over']} (max {a['su_max']:.1f})")
json.dump(out, open(OUT / "numbers_table2_ensembles.json", "w"), indent=1)
