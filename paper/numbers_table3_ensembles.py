"""Family rows (Table 3) for the ensemble (O2), MSD-H and TiDE ensembles with start-up margins (O8), LSTM (O6)."""
import csv, json
import numpy as np
from _paths import ROOT, OUT                                       # noqa: E402
B = str(ROOT / "results") + "/"
src = {
    "ens": (B + "O2S/family.csv", lambda r: r["group"] == "ens margin", "max_T", "n_over", "pct_under"),
    "lstm": (B + "O6S/family.csv", lambda r: r["group"] in ("lstm_s0 margin", "lstm_s1 margin", "lstm_s2 margin"), "max_T", "n_over", "pct_under"),
    "msdh_ens": (B + "O8S/family.csv", lambda r: r["controller"] == "msdh_ens MPC + start-up margin (O8)", "settled_max_T", "settled_n_over", "settled_pct_under"),
    "tide_ens": (B + "O8S/family.csv", lambda r: r["controller"] == "tide_ens MPC + start-up margin (O8)", "settled_max_T", "settled_n_over", "settled_pct_under"),
}
out = {}
for k, (f, sel, mT, no, pu) in src.items():
    R = [r for r in csv.DictReader(open(f)) if sel(r)]
    for fam in ("F1", "F2", "F3"):
        Q = [r for r in R if r["family"] == fam]
        out[f"{k}|{fam}"] = dict(n=len(Q), n_over=int(sum(float(r[no]) for r in Q)), max_T=max(float(r[mT]) for r in Q),
                                 pct_under=float(np.mean([float(r[pu]) for r in Q])))
        print(k, fam, out[f"{k}|{fam}"])
json.dump(out, open(OUT / "numbers_table3_ensembles.json", "w"), indent=1)
