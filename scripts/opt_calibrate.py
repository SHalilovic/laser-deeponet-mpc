#!/usr/bin/env python3
"""Closed-loop calibration of the option's margins (rule: lmpc/mpc/calib_opt.py).

    python scripts/opt_calibrate.py next                 # next round or "done"
    python scripts/opt_calibrate.py reduce --round r     # margins from the residuals of round r
    python scripts/opt_calibrate.py finalize             # results/<O>C/delta.json, summary.csv
(the runs of a round: python scripts/opt_run.py --step cal --round r ...)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import options as O                                       # noqa: E402
from lmpc.common import provenance, read_json, write_json          # noqa: E402
from lmpc.mpc import calib_opt as CO                               # noqa: E402
from lmpc.mpc import calibrate as C                                # noqa: E402


def cmd_reduce(opt, r, settle):
    out, changes, checks = {}, [], []
    used = CO.margins_for_round(opt, r)
    for name in CO.controllers(opt):
        s = CO.summarize(opt, r, name, settle=settle)
        for p, v in s["closed_loop"].items():               # runs used the margins of this round
            u = used[name]
            if CO.source_id(opt, r, name, p) == CO.job_id(r, name, p):
                if not np.allclose(np.atleast_1d(v["delta_K"]), np.atleast_1d(u["delta"]), atol=0, rtol=0):
                    raise SystemExit(f"{name} {p}: run used delta {v['delta_K']}, round {r} expects {u['delta']}")
                if (u["sd_scale"] is None) != (v["sd_scale"] is None) or (
                        u["sd_scale"] is not None and not np.allclose(v["sd_scale"], u["sd_scale"], atol=0, rtol=0)):
                    raise SystemExit(f"{name} {p}: run used sd_scale {v['sd_scale']}, round {r} expects {u['sd_scale']}")
                ul, vl = u.get("learned"), v.get("learned_c")
                if (ul is None) != (vl is None) or (ul is not None and not np.allclose(vl, ul, atol=0, rtol=0)):
                    raise SystemExit(f"{name} {p}: run used learned c {vl}, round {r} expects {ul}")
        out[name] = s
        checks.append(s["rollout_step1_vs_plant_max_abs_K"])
        if r >= 1:
            changes.append(s["change_K"])
        if s["mode"] == "learned":
            print(f"round {r} {name}: c used {np.round(s['c_used'], 2).tolist()} -> next {np.round(s['c_next'], 2).tolist()} K "
                  f"(change {s['change_K']:.2f} K), mean margin {np.round(s['mean_margin_next_K'], 1).tolist()} K, "
                  f"joint coverage {s['joint_coverage_of_c_next']:.3f} (conformal scans, n = {s['n']})", flush=True)
        elif s["mode"] == "constant":
            print(f"round {r} {name}: delta used {np.round(np.atleast_1d(s['delta_used_K']), 2).tolist()} -> next "
                  f"{np.round(s['delta_next_K'], 2).tolist()} K (change {s['change_K']:.2f} K), joint coverage "
                  f"{s['joint_coverage_of_delta_next']:.3f}, rollout check {s['rollout_step1_vs_plant_max_abs_K']:.1e} K",
                  flush=True)
        else:
            print(f"round {r} {name}: c used {np.round(s['c_used'], 2).tolist()} -> next {np.round(s['c_next'], 2).tolist()} "
                  f"(change {s['change_K']:.2f} K at the median spread), median margin "
                  f"{np.round(s['median_margin_next_K'], 1).tolist()} K, joint coverage {s['joint_coverage_of_c_next']:.3f}",
                  flush=True)
    converged = r >= 1 and max(changes) <= C.TOL_K
    final = converged or r >= C.MAX_ROUNDS - 1
    write_json(CO.round_file(opt, r), dict(round=r, option=opt, models=out, converged=bool(converged), final=bool(final),
                                           max_change_K=max(changes) if changes else None, tol_K=C.TOL_K,
                                           max_rounds=C.MAX_ROUNDS, max_rollout_check_K=max(checks),
                                           provenance=provenance()))
    print(f"round {r}: " + ("converged" if converged else "not converged") + ("; final round" if final else
                                                                              "; next round needed"), flush=True)
    if max(checks) > 1e-6:
        print(f"WARNING: rollout of the applied step differs from the plant step by {max(checks):.2e} K")


def cmd_finalize(opt):
    rounds, r = [], 0
    while CO.round_file(opt, r).exists():
        rounds.append(read_json(CO.round_file(opt, r)))
        r += 1
    if not rounds or not rounds[-1].get("final"):
        raise SystemExit("calibration not finished (run the rounds first)")
    last = rounds[-1]
    models, rows = {}, []
    for name in CO.controllers(opt):
        s = last["models"][name]
        dep = CO.deployed(last, name)
        hist_key = "delta_used_K" if s["mode"] == "constant" else "c_used"
        nxt_key = "delta_next_K" if s["mode"] == "constant" else "c_next"
        if s["mode"] == "learned":
            models[name] = dict(mode="learned", **dep, history=[rd["models"][name]["c_used"] for rd in rounds] + [s["c_next"]],
                                n=s["n"], n_scans=s["n_scans"], bootstrap90_c=s["bootstrap90_c"],
                                joint_coverage_calibration=s["joint_coverage_of_c_next"],
                                mean_margin_calibration_K=s["mean_margin_next_K"])
            for i, v in enumerate(dep["c"]):
                rows.append(dict(controller=name, mode="learned", step=i + 1, value=round(v, 4)))
            continue
        models[name] = dict(mode=s["mode"], **dep, history=[rd["models"][name][hist_key] for rd in rounds] + [s[nxt_key]],
                            n=s["n"], n_scans=s["n_scans"])
        if s["mode"] == "constant":
            models[name].update(bootstrap90_K=s["bootstrap90_K"], delta_bonferroni_K=s["delta_bonferroni_K"],
                                joint_coverage_calibration=s["joint_coverage_of_delta_next"])
            vals = dep["delta_K"]
        else:
            models[name].update(bootstrap90_c=s["bootstrap90_c"], c_bonferroni=s["c_bonferroni"],
                                joint_coverage_calibration=s["joint_coverage_of_c_next"],
                                median_margin_K=s["median_margin_next_K"], p90_margin_K=s["p90_margin_next_K"])
            vals = dep["sd_scale"]
        for i, v in enumerate(vals):
            rows.append(dict(controller=name, mode=s["mode"], step=i + 1, value=round(v, 4)))
    write_json(O.delta_file(opt), dict(rule="v3 closed-loop rule (lmpc/mpc/calibrate.py) applied to the option's "
                                            "controllers; lmpc/mpc/calib_opt.py", option=opt, rounds_run=len(rounds),
                                       converged=bool(last.get("converged")),
                                       calibration_paths={n: list(CO.scans(opt, n)) for n in CO.controllers(opt)},
                                       models=models, provenance=provenance()))
    with open(CO.cal_dir(opt) / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name, v in models.items():
        if v["mode"] == "learned":
            print(f"{name}: learned margins, variant {v['variant']}, c = {np.round(v['c'], 2).tolist()} K, floor "
                  f"{np.round(v['floor_K'], 2).tolist()} K")
            continue
        print(f"{name}: " + (f"delta = {np.round(v['delta_K'], 2).tolist()} K" if v["mode"] == "constant"
                             else f"c = {np.round(v['sd_scale'], 2).tolist()} (median margin {np.round(v['median_margin_K'], 1).tolist()} K)"))
    print(f"written {O.delta_file(opt).relative_to(ROOT)} ({len(rounds)} rounds, converged: {last.get('converged')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["next", "reduce", "finalize"])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--option", default=None)
    ap.add_argument("--settle", type=int, default=10, help="(smoke tests only)")
    a = ap.parse_args()
    opt = a.option or O.option()
    if a.cmd == "next":
        print(CO.next_round(opt))
    elif a.cmd == "reduce":
        cmd_reduce(opt, a.round, min(C.SETTLE, a.settle))
    else:
        cmd_finalize(opt)


if __name__ == "__main__":
    main()
