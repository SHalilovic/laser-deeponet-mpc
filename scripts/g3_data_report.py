#!/usr/bin/env python3
"""Gate G3, step 4: data report (composition, coverage, pairing, temperature range).

    python scripts/g3_data_report.py [--runs runs/data_G3] [--g2-runs <old bundle>/runs/convergence_G2]

Writes results/G3/data_report.json and results/G3/data_report.png.
--g2-runs (optional): compares the production solver with the G2 run z4_xy2_m2 on the
published vertical closed-loop power sequence (expected difference <= 0.2 K, i.e. the
sub-step change m = 26 -> 13 found converged at G2).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json   # noqa: E402
from lmpc.data.windows import load_run                       # noqa: E402

LOW_TURN = 20.0


def straight_runs(turn, run_ids):
    """Length (in windows) of the current straight stretch for every window."""
    out = np.zeros(len(turn), dtype=int)
    c, prev = 0, None
    for i, (t, r) in enumerate(zip(turn, run_ids)):
        if r != prev:
            c, prev = 0, r
        c = c + 1 if t < LOW_TURN else 0
        out[i] = c
    return out


def coverage(w):
    t, ph = w["turn_max_deg"], w["preheat_max"]
    sr = straight_runs(t, w["run"])
    corner = t > 90
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
    return dict(n_windows=int(len(t)), share_turn_gt90=float(corner.mean()),
                turn_p50=q(t, 50), turn_p90=q(t, 90), turn_max=float(t.max()),
                preheat_at_corners_p50=q(ph[corner], 50), preheat_at_corners_p95=q(ph[corner], 95),
                straight_run_max=int(sr.max()), straight_run_p95=q(sr, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "data_G3")
    ap.add_argument("--g2-runs", type=Path, default=None)
    a = ap.parse_args()
    man = read_json(ROOT / "data" / "manifest_G3.json")
    rep = {"composition": {}, "coverage": {}, "tmax": {}, "pairing": {}, "provenance": provenance()}
    for s in ("S1", "S2", "S3", "S4"):
        runs = man[s]
        rep["composition"][s] = dict(n_runs=len(runs), paths=dict(Counter(r["path_type"] for r in runs)),
                                     profiles=dict(Counter(r["profile"] for r in runs)),
                                     joint={f"{p}|{q}": n for (p, q), n in
                                            Counter((r["path_type"], r["profile"]) for r in runs).items()})
    hist = {}
    for s in ("S1", "S2", "S3", "S4"):
        tm, wall = [], []
        for r in man[s]:
            d = load_run(a.runs / r["file"])
            tm.append(d["tmax"])
            wall.append(d["meta"].get("wall_s_batch", np.nan) / max(1, d["meta"].get("batch_size", 1)))
        tm = np.concatenate(tm)
        hist[s] = tm
        rep["tmax"][s] = dict(min=float(tm.min()), p50=float(np.median(tm)), p99=float(np.percentile(tm, 99)),
                              max=float(tm.max()), share_above_1700K=float((tm > 1700).mean()),
                              wall_s_per_run_mean=float(np.nanmean(wall)))
    for s in ("S1", "S2", "S3"):
        w = np.load(ROOT / "data" / "windows" / f"{s}_Nh5_temps.npz")
        rep["coverage"][s] = coverage(w)
    # pairing S1 <-> S2: same power sequence run by run; identical file for smooth S1 runs
    pw_equal, same_file = [], 0
    for r1, r2 in zip(man["S1"], man["S2"]):
        p1, p2 = load_run(a.runs / r1["file"])["power"], load_run(a.runs / r2["file"])["power"]
        pw_equal.append(bool(np.array_equal(p1, p2)))
        same_file += r1["file"] == r2["file"]
    rep["pairing"] = dict(all_power_sequences_equal=all(pw_equal), n_shared_runs=same_file,
                          n_resimulated=len(man["S2"]) - same_file)
    if a.g2_runs is not None:
        ref = load_run(a.g2_runs / "clvert" / "z4_xy2_m2.npz")
        new = ROOT / "runs" / "check_G3" / "clvert_production.npz"
        if new.exists():
            d = load_run(new)["tmax"]
            diff = d - ref["tmax"]
            rep["production_vs_G2_z4_xy2_m2"] = dict(max_abs_K=float(np.abs(diff).max()),
                                                     mean_K=float(diff.mean()))
    write_json(ROOT / "results" / "G3" / "data_report.json", rep)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        for s, c in (("S1", "tab:blue"), ("S2", "tab:orange"), ("S3", "tab:green")):
            ax[0].hist(hist[s], 80, density=True, histtype="step", color=c, label=s)
            w = np.load(ROOT / "data" / "windows" / f"{s}_Nh5_temps.npz")
            ax[1].hist(w["turn_max_deg"], 60, density=True, histtype="step", color=c, label=s)
            ax[2].hist(w["preheat_max"][w["turn_max_deg"] > 90], 60, density=True, histtype="step",
                       color=c, label=s)
        ax[0].set_xlabel("T_max (K)"); ax[1].set_xlabel("max in-window turn (deg)")
        ax[2].set_xlabel("pre-heat at corners (K)")
        for x in ax:
            x.legend(); x.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(ROOT / "results" / "G3" / "data_report.png", dpi=150)
    except Exception as exc:                                   # figure is optional
        print("figure skipped:", exc)
    print(f"composition: { {k: v['paths'] for k, v in rep['composition'].items()} }")
    print(f"pairing: {rep['pairing']}")
    print(f"T_max: { {k: (round(v['min'], 1), round(v['max'], 1)) for k, v in rep['tmax'].items()} }")
    print("saved results/G3/data_report.json")


if __name__ == "__main__":
    main()
