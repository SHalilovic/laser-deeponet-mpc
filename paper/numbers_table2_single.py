"""Table 2 (single models) from the G6 run logs: per (model, path) mean and sample SD over 5 seeds,
totals and worst cases. Settled steps k >= 10 as in the paper. Read-only."""
import numpy as np, json
from _paths import ROOT, OUT                                       # noqa: E402
R = str(ROOT / "runs/G6") + "/"
DT = 0.125
out = {}
for m in ("base", "corner", "cornerdelta"):
    for p in ("Vertical", "Spiral", "Diagonal"):
        rows = []
        for s in range(5):
            z = np.load(R + f"T2__{m}_s{s}__{p}.npz")
            T, p1, P = z["truth"], z["T_pred1"], z["P"]
            k = np.arange(len(T)); st = k >= 10; e = (p1 - T)[st]
            over = np.where(st & (T > 800))[0]
            rows.append(dict(maxT=T[st].max(), n800=len(over), under=100 * np.mean(T[st] < 760),
                             rms=np.sqrt(np.mean(e ** 2)), maxe=np.abs(e).max(), mine=e.min(), meane=e.mean(),
                             P=P[st].mean(), dP=np.abs(np.diff(P[st])).mean(), minT=T[st].max() * 0 + T[st].min(),
                             t_over=[float((i + 1) * DT) for i in over], t_maxT=float((np.argmax(np.where(st, T, 0)) + 1) * DT),
                             t_mine=float((np.argmin(np.where(st, p1 - T, 1e9)) + 1) * DT),
                             fail=int((~z["success"]).sum()), solve=float(np.mean(z["solve_s"]) * 1e3)))
        agg = {}
        for key in ("maxT", "n800", "under", "rms", "maxe", "mine", "meane", "P", "dP", "minT", "solve"):
            v = np.array([r[key] for r in rows], float)
            agg[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()), per_seed=v.tolist())
        agg["n800_total"] = int(sum(r["n800"] for r in rows))
        agg["seeds_viol"] = int(sum(r["n800"] > 0 for r in rows))
        agg["s0"] = {k: v for k, v in rows[0].items()}
        agg["fail_total"] = int(sum(r["fail"] for r in rows))
        out[f"{m}|{p}"] = agg
json.dump(out, open(OUT / "numbers_table2_single.json", "w"), indent=1)
for k, a in out.items():
    f = lambda x: f"{a[x]['mean']:.1f}±{a[x]['sd']:.1f}"
    print(f"{k:22s} maxT {f('maxT')} [{a['maxT']['min']:.1f},{a['maxT']['max']:.1f}] n800 {a['n800_total']} ({a['seeds_viol']} seeds) under {f('under')} rms {f('rms')} maxe {f('maxe')} [{a['maxe']['max']:.1f}] meane {f('meane')} P {a['P']['mean']:.2f} dP {a['dP']['mean']:.2f} minT {a['minT']['mean']:.0f} solve {a['solve']['mean']:.1f} fail {a['fail_total']}")
