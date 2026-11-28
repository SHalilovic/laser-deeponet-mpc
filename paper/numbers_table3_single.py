"""Geometry family (G7 seed 0; O6V seeds 1-2 of the corner model with margins): per family totals."""
import csv, json
import numpy as np
from _paths import ROOT, OUT                                       # noqa: E402
G7 = ROOT / "results/G7/family.csv"
O6 = ROOT / "results/O6S/family.csv"
rows = []
for x in csv.DictReader(open(G7)):
    rows.append(dict(model=x["model"].rsplit("_s", 1)[0], seed=int(x["model"].rsplit("_s", 1)[1]), **{k: x[k] for k in ("geometry", "family", "param", "max_T", "n_over", "pct_under", "mean_P", "rms", "mean_e", "max_abs_e", "n_fail", "min_T")}))
for x in csv.DictReader(open(O6)):
    if x["source"] == "O6V":
        s = int(x["group"].split("_s")[1].split()[0])
        rows.append(dict(model="cornerdelta", seed=s, **{k: x[k] for k in ("geometry", "family", "param", "max_T", "n_over", "pct_under", "mean_P", "rms", "mean_e", "max_abs_e", "n_fail", "min_T")}))
out = {}
for m in ("base", "corner", "cornerdelta"):
    for f in ("F1", "F2", "F3"):
        R = [r for r in rows if r["model"] == m and r["family"] == f]
        seeds = sorted({r["seed"] for r in R})
        per_seed = {s: [r for r in R if r["seed"] == s] for s in seeds}
        out[f"{m}|{f}"] = dict(
            seeds=seeds, n_geom=len(per_seed[seeds[0]]),
            n_over_total=int(sum(float(r["n_over"]) for r in R)),
            n_over_per_seed=[int(sum(float(r["n_over"]) for r in per_seed[s])) for s in seeds],
            paths_viol_per_seed=[sum(float(r["n_over"]) > 0 for r in per_seed[s]) for s in seeds],
            max_T=max(float(r["max_T"]) for r in R),
            pct_under=float(np.mean([float(r["pct_under"]) for r in R])),
            mean_P=float(np.mean([float(r["mean_P"]) for r in R])),
            rms=float(np.mean([float(r["rms"]) for r in R])), mean_e=float(np.mean([float(r["mean_e"]) for r in R])),
            n_fail=int(sum(float(r["n_fail"]) for r in R)),
            viol_geoms=sorted({r["geometry"] for r in R if float(r["n_over"]) > 0}))
json.dump(dict(summary=out, rows=rows), open(OUT / "numbers_table3_single.json", "w"), indent=1)
for k, v in out.items():
    print(k, "seeds", v["seeds"], "n_over", v["n_over_per_seed"], "paths", v["paths_viol_per_seed"], "maxT %.1f" % v["max_T"], "under %.1f" % v["pct_under"], "P %.2f" % v["mean_P"], "rms %.1f e %.1f fail %d" % (v["rms"], v["mean_e"], v["n_fail"]))
    print("     viol:", v["viol_geoms"])
