#!/usr/bin/env python3
"""Gate G5, step 3: closed-loop calibration of the per-step margins (rule in lmpc/mpc/calibrate.py).

    python scripts/g5_closed_loop_delta.py next                       # prints the next round or "done"
    python scripts/g5_closed_loop_delta.py run --round r [--shard i --nshards n] [--device cuda] [--compile]
    python scripts/g5_closed_loop_delta.py reduce --round r           # margins from the residuals of round r
    python scripts/g5_closed_loop_delta.py finalize                   # writes results/G5/delta.json
    python scripts/g5_closed_loop_delta.py list --round r

Per round: 5 corner models x 8 calibration scans = 40 closed loops of 320 steps, each step
with an FDM rollout of the plan (6 plant steps per control step). Finished runs
(results/G5/runs/<id>.json) are skipped on restart.
Outputs: results/G5/calibration/round<r>.json, results/G5/delta.json,
results/G5/calibration/summary.csv; per-step logs in runs/G5/.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json          # noqa: E402
from lmpc.mpc import calibrate as C                                 # noqa: E402


def cmd_next(a):
    print(C.next_round())


def cmd_list(a):
    for j in C.cal_jobs(a.round):
        d = j["delta"]
        print(j["id"], d if isinstance(d, float) else "[" + ", ".join(f"{v:.2f}" for v in d) + "]")


def cmd_run(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from lmpc.mpc.jobs import run_jobs
    jobs = C.cal_jobs(a.round)
    if a.n_sim:                                     # smoke tests only
        for j in jobs:
            j["n_sim"] = a.n_sim
    run_jobs(jobs, C.GATE, a.shard, a.nshards, a.device, a.compile)


def cmd_reduce(a):
    r = a.round
    used = C.margins_for_round(r)
    out, changes, checks = {}, [], []
    for m in C.CAL_MODELS:
        per_path, check, runs = C.load_residuals(r, m, settle=min(C.SETTLE, a.settle))
        for p, v in runs.items():                 # the runs used exactly the margins of this round
            if not np.allclose(np.atleast_1d(v["delta_K"]), np.atleast_1d(used[m]), atol=0, rtol=0):
                raise SystemExit(f"{m} {p}: run used delta {v['delta_K']}, round {r} expects {used[m]}")
        s = C.summarize_model(per_path, used[m])
        s.update(rollout_step1_vs_plant_max_abs_K=check, closed_loop=runs)
        out[m] = s
        checks.append(check)
        if r >= 1:
            changes.append(s["change_K"])
        print(f"round {r} {m}: delta used {np.round(s['delta_used_K'], 2).tolist()} -> next "
              f"{np.round(s['delta_next_K'], 2).tolist()} K (change {s['change_K']:.2f} K), joint coverage "
              f"{s['joint_coverage_of_delta_next']:.3f}, rollout check {check:.1e} K", flush=True)
    converged = r >= 1 and max(changes) <= C.TOL_K
    final = converged or r >= C.MAX_ROUNDS - 1
    write_json(C.round_file(r), dict(round=r, models=out, converged=bool(converged), final=bool(final),
                                     max_change_K=max(changes) if changes else None, tol_K=C.TOL_K,
                                     max_rounds=C.MAX_ROUNDS, max_rollout_check_K=max(checks),
                                     provenance=provenance()))
    print(f"round {r}: " + ("converged" if converged else "not converged") + ("; final round" if final else
                                                                              "; next round needed"), flush=True)
    if max(checks) > 1e-6:
        print(f"WARNING: rollout of the applied step differs from the plant step by {max(checks):.2e} K")


def cmd_finalize(a):
    rounds = []
    r = 0
    while C.round_file(r).exists():
        rounds.append(read_json(C.round_file(r)))
        r += 1
    if not rounds or not rounds[-1].get("final"):
        raise SystemExit("calibration not finished (run the rounds first)")
    last = rounds[-1]
    ol = {}
    ol_file = ROOT / "results" / "G5" / "delta_open_loop.json"
    if ol_file.exists():
        ol = read_json(ol_file)["models"]
    models = {}
    for m in C.CAL_MODELS:
        s = last["models"][m]
        models[m] = dict(delta_K=C.deployed_margins(last, m), delta_from_last_round_K=s["delta_next_K"],
                         bootstrap90_K=s["bootstrap90_K"],
                         delta_bonferroni_K=s["delta_bonferroni_K"],
                         joint_coverage_calibration=s["joint_coverage_of_delta_next"], n=s["n"], n_scans=s["n_scans"],
                         history_K=[rd["models"][m]["delta_used_K"] for rd in rounds] + [s["delta_next_K"]],
                         open_loop_S3_delta_K=ol.get(m, {}).get("delta_K"))
    write_json(ROOT / "results" / "G5" / "delta.json", dict(
        rule="closed-loop split conformal: per horizon step i the ceil((n+1) 0.95)-th order statistic of "
             "u_i = T_FDM(k+i | plan_k) - T_hat(k+i | k) over settled steps of the MPC on 8 calibration scans; "
             "clipped at 0; rounds until every margin changes by <= 2 K (at most 3; if not converged, the "
             "elementwise max of the last two); lmpc/mpc/calibrate.py",
        deployed="main_corner_s0", rounds_run=len(rounds), converged=bool(last.get("converged")),
        calibration_paths=C.CAL_PATHS, models=models, provenance=provenance()))
    rows = []
    for m, v in models.items():
        for i, d in enumerate(v["delta_K"]):
            rows.append(dict(model=m, step=i + 1, delta_K=round(d, 3), boot5_K=round(v["bootstrap90_K"][0][i], 3),
                             boot95_K=round(v["bootstrap90_K"][1][i], 3),
                             bonferroni_K=round(v["delta_bonferroni_K"][i], 3),
                             open_loop_S3_K=v["open_loop_S3_delta_K"]))
    with open(C.CAL_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for m, v in models.items():
        print(f"{m}: delta = {np.round(v['delta_K'], 2).tolist()} K (open loop S3: {v['open_loop_S3_delta_K']})")
    print(f"written results/G5/delta.json ({len(rounds)} rounds, converged: {last.get('converged')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["next", "run", "reduce", "finalize", "list"])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--n-sim", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--settle", type=int, default=10, help="(smoke tests only)")
    a = ap.parse_args()
    {"next": cmd_next, "run": cmd_run, "reduce": cmd_reduce, "finalize": cmd_finalize, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
