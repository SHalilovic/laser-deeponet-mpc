"""Learned controllers (policy + grid safety filter): Table 2 and Table 3 rows from the run logs.
epol: O5 (policy on the ensemble), hpol: O8 (MSD-H ensemble, start-up margins), tpol: O8 (TiDE ensemble)."""
import glob, json, re
import numpy as np
from _paths import ROOT, OUT                                       # noqa: E402
B = str(ROOT / "runs") + "/"
D = {"epol": B + "O5E", "hpol": B + "O8BE", "tpol": B + "O8AE"}
def metr(z):
    T, p1, P = z["truth"], z["T_pred1"], z["P"]
    st = np.arange(len(T)) >= 10; e = (p1 - T)[st]
    lam = z["lam"][st] if "lam" in z.files else np.ones(st.sum())
    return dict(maxT=T[st].max(), n800=int((T[st] > 800).sum()), under=100 * np.mean(T[st] < 760), rms=np.sqrt(np.mean(e ** 2)),
                maxe=np.abs(e).max(), meane=e.mean(), P=P[st].mean(), dP=np.abs(np.diff(P[st])).mean(),
                filt=100 * np.mean(lam < 1.0), su_over=int((T[1:10] > 800).sum()), su_max=float(T[:10].max()))
out = {}
for pol, d in D.items():
    for p in ("Vertical", "Spiral", "Diagonal"):
        R = [metr(np.load(f"{d}/PO__{pol}_s{s}__filter__{p}.npz")) for s in range(3)]
        a = {k: dict(mean=float(np.mean([r[k] for r in R])), sd=float(np.std([r[k] for r in R], ddof=1)), max=float(np.max([r[k] for r in R]))) for k in R[0] if k not in ("n800", "su_over")}
        a["n800_total"] = sum(r["n800"] for r in R); a["su_over"] = sum(r["su_over"] for r in R)
        out[f"{pol}|{p}"] = a
        print(f"{pol} {p:9s} maxT {a['maxT']['mean']:.1f}±{a['maxT']['sd']:.1f} n800 {a['n800_total']} under {a['under']['mean']:.1f}±{a['under']['sd']:.1f} rms {a['rms']['mean']:.1f}±{a['rms']['sd']:.1f} maxe {a['maxe']['max']:.1f} e {a['meane']['mean']:+.1f} P {a['P']['mean']:.2f} dP {a['dP']['mean']:.2f} filter-active {a['filt']['mean']:.1f}% su>800 {a['su_over']}")
    for fam in ("F1", "F2", "F3"):
        fs = sorted(glob.glob(f"{d}/PF__{pol}_s*__filter__{fam}_*.npz"))
        R = [metr(np.load(f)) for f in fs]
        out[f"{pol}|{fam}"] = dict(n=len(R), n_over=sum(r["n800"] for r in R), max_T=max(r["maxT"] for r in R),
                                   pct_under=float(np.mean([r["under"] for r in R])), su_over=sum(r["su_over"] for r in R))
        print("   ", fam, out[f"{pol}|{fam}"])
json.dump(out, open(OUT / "numbers_learned_controllers.json", "w"), indent=1)
