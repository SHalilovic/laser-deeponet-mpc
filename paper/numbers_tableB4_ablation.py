"""Table B.4 (Appendix B): closed-loop ablations and the SS-AR baseline, single models without margins, seed 0.
Rows from results/G6/table3.csv. The row N_h = 5 on the spiral path is the corner-augmented model of Table 2
(seed 0, results/G6/table2.csv)."""
import csv
import json

from _paths import ROOT, OUT

COLS = [("max_T", "max T_max (K)", 1), ("n_over", "n>800", 0), ("pct_under", "%<760", 1), ("rms", "RMSE_1 (K)", 1),
        ("mean_e", "mean e (K)", 1), ("solve_ms", "solve (ms)", 0)]
rows = [r for r in csv.DictReader(open(ROOT / "results/G6/table3.csv"))]
t2 = {(r["model"], r["path"]): r for r in csv.DictReader(open(ROOT / "results/G6/table2.csv"))}
s = t2[("corner", "Spiral")]
rows.insert(next(i for i, r in enumerate(rows) if r["setting"] == "Nh=5" and r["path"] == "Diagonal"),
            dict(setting="Nh=5", path="Spiral", **{c: s[c + "_s0"] for c, _, _ in COLS}))
print(f"{'setting':8s} {'path':9s} " + " ".join(f"{h:>13s}" for _, h, _ in COLS))
for r in rows:
    print(f"{r['setting']:8s} {r['path']:9s} " + " ".join(f"{float(r[c]):13.{d}f}" for c, _, d in COLS))
json.dump([{k: r[k] for k in ["setting", "path"] + [c for c, _, _ in COLS]} for r in rows],
          open(OUT / "numbers_tableB4_ablation.json", "w"), indent=1)
