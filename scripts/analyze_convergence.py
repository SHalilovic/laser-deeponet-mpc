#!/usr/bin/env python3
"""Analyze the G2 convergence study (jobs/convergence_G2.json).

    python scripts/analyze_convergence.py [--jobs jobs/convergence_G2.json]

Writes results/convergence_G2/summary.json, levels.csv, pairs.csv and figures.

Quantity: T_max(t), the maximum over the 100 um camera pixels after each
control interval. "Settled" means control steps k >= 10 (as in the paper).
For each refinement direction (depth, in-plane, time) and signal:
  pairs  : change between consecutive levels (RMS and max over settled steps,
           max over all steps, change of the settled mean and of the peak)
  order  : observed order p and GCI_fine (Celik et al. 2008, F_s = 1.25) of the
           settled mean, from the three finest levels of the direction
  rule   : production choice = coarsest level whose change to the next finer
           level is <= 2 K RMS and <= 5 K max (settled) for every signal
           (pre-registered, implementation strategy Section 5)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = {
    "depth": ["z1_xy1_m2", "z2_xy1_m2", "z4_xy1_m2", "z8_xy1_m2"],
    "inplane": ["z4_xy1_m2", "z4_xy2_m2", "z4_xy4_m2"],
    "time": ["z4_xy1_m1", "z4_xy1_m2", "z4_xy1_m4", "z4_xy1_m8"],
}
REF = "ref_z8_xy2_m2"
K0 = 10
RMS_TOL, MAX_TOL = 2.0, 5.0


def gci(phi, r=2.0, Fs=1.25):
    """phi = [coarse, medium, fine] -> observed order, extrapolated value, GCI_fine (K)."""
    f3, f2, f1 = phi
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0 or e32 == 0:
        return dict(p=float("nan"), phi_ext=f1, gci_fine_K=0.0, oscillatory=False)
    p = abs(math.log(abs(e32 / e21))) / math.log(r)
    ext = (r**p * f1 - f2) / (r**p - 1)
    return dict(p=p, phi_ext=ext, gci_fine_K=Fs * abs(e21) / (r**p - 1),
                oscillatory=bool(np.sign(e32) != np.sign(e21)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, default=ROOT / "jobs" / "convergence_G2.json")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    spec = json.loads(a.jobs.read_text())
    runs = a.out_dir or (a.jobs.resolve().parent.parent / "runs" / spec["name"])
    res_dir = ROOT / "results" / spec["name"]
    res_dir.mkdir(parents=True, exist_ok=True)

    tmax, missing = {}, []
    for j in spec["jobs"]:
        sig, ck = j["id"].split("__")
        f = runs / j["out"]
        if f.exists():
            with np.load(f) as d:
                tmax[(sig, ck)] = d["tmax"]
        else:
            missing.append(j["id"])
    signals = sorted({s for s, _ in tmax})
    if missing:
        print(f"warning: {len(missing)} runs missing, e.g. {missing[:3]}")

    levels, pairs, orders = [], [], []
    for (sig, ck), t in sorted(tmax.items()):
        row = dict(signal=sig, config=ck, settled_mean=float(t[K0:].mean()), peak=float(t[K0:].max()),
                   n_above_800=int((t[K0:] > 800).sum()))
        if (sig, REF) in tmax:
            d = t - tmax[(sig, REF)]
            row.update(diff_ref_rms=float(np.sqrt((d[K0:] ** 2).mean())), diff_ref_max=float(np.abs(d[K0:]).max()),
                       diff_ref_mean=float(d[K0:].mean()), diff_ref_max_all=float(np.abs(d).max()))
        levels.append(row)

    rule = {}
    for dname, seq in DIRECTIONS.items():
        ok_levels = []
        for i in range(len(seq) - 1):
            all_ok, complete = True, True
            for sig in signals:
                if (sig, seq[i]) not in tmax or (sig, seq[i + 1]) not in tmax:
                    complete = False
                    continue
                d = tmax[(sig, seq[i])] - tmax[(sig, seq[i + 1])]
                rms, mx = float(np.sqrt((d[K0:] ** 2).mean())), float(np.abs(d[K0:]).max())
                pairs.append(dict(direction=dname, signal=sig, coarse=seq[i], fine=seq[i + 1], rms_settled=rms,
                                  max_settled=mx, max_all=float(np.abs(d).max()),
                                  d_mean=float(d[K0:].mean()), d_peak=float(tmax[(sig, seq[i])][K0:].max()
                                                                            - tmax[(sig, seq[i + 1])][K0:].max())))
                all_ok &= rms <= RMS_TOL and mx <= MAX_TOL
            if complete:
                ok_levels.append((seq[i], all_ok))
        rule[dname] = next((lv for lv, ok in ok_levels if ok), None)
        for sig in signals:
            fine3 = [c for c in seq if (sig, c) in tmax][-3:]
            if len(fine3) == 3:
                phi = [float(tmax[(sig, c)][K0:].mean()) for c in fine3]
                orders.append(dict(direction=dname, signal=sig, levels=fine3, **gci(phi)))

    for name, rows in (("levels", levels), ("pairs", pairs)):
        if rows:
            keys = sorted({k for r in rows for k in r})
            with open(res_dir / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    summary = dict(rule=dict(rms_tol_K=RMS_TOL, max_tol_K=MAX_TOL, settled_from_step=K0, chosen=rule),
                   orders=orders, missing=missing, reference=REF)
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["rule"], indent=1))
    for o in orders:
        print(f"{o['direction']:8s} {o['signal']:8s} p = {o['p']:.2f}  GCI_fine = {o['gci_fine_K']:.2f} K"
              f"{'  (oscillatory)' if o['oscillatory'] else ''}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for sig in signals:
            fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
            for ck in DIRECTIONS["depth"] + ["legacy", REF]:
                if (sig, ck) in tmax:
                    ax[0].plot(tmax[(sig, ck)], lw=1, label=ck)
                    if (sig, REF) in tmax and ck != REF:
                        ax[1].plot(tmax[(sig, ck)] - tmax[(sig, REF)], lw=1, label=ck)
            ax[0].axhspan(760, 800, color="0.9")
            ax[0].set_ylabel("T_max (K)")
            ax[1].set_ylabel("difference to reference (K)")
            ax[1].set_xlabel("control step")
            ax[0].legend(fontsize=7, ncol=3)
            fig.tight_layout()
            fig.savefig(res_dir / f"tmax_{sig}.png", dpi=150)
            plt.close(fig)
    except ImportError:
        print("matplotlib not installed; figures skipped")


if __name__ == "__main__":
    sys.exit(main())
