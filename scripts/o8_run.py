#!/usr/bin/env python3
"""Option O8: calibrated start-up margins (lmpc/startup.py). All closed loops run in lock-step batches.

    python scripts/o8_run.py next        --variant V --ctrl C          next start-up round of controller C (or 'done')
    python scripts/o8_run.py su-run      --variant V --ctrl C --round r [--shard i --nshards n --batch B --device --compile]
    python scripts/o8_run.py su-reduce   --variant V --ctrl C --round r
    python scripts/o8_run.py su-finalize --variant V --ctrl C
    python scripts/o8_run.py run         --variant V --step check|table2|family|eval [--shard ... --batch ...]
    python scripts/o8_run.py check-reduce --variant V
    python scripts/o8_run.py list        --variant V --step su|check|table2|family|eval [--ctrl C --round r]
V = msdh | tide;  C = msdh_ens | hpol (MSD-H) or tide_ens | tpol (TiDE).
Gates: <opt>U start-up calibration, <opt>K settled check, <opt>T Table 2, <opt>F family, <opt>E policies.
Finished runs (results/<gate>/runs/<id>.json) are skipped on restart.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import startup as S                          # noqa: E402
from lmpc.common import provenance, read_json, write_json  # noqa: E402


def step_jobs(v, step, n_sim=None):
    g = S.gates(v)
    if step == "check":
        return S.check_jobs(v, n_sim), g["check"]
    if step == "table2":
        return S.table2_jobs(v, n_sim), g["table2"]
    if step == "family":
        return S.family_jobs(v, n_sim), g["family"]
    if step == "eval":
        return S.eval_jobs(v, n_sim), g["eval"]
    raise ValueError(step)


def run(jobs, gate, a):
    from lmpc.mpc.batch_runner import run_jobs_batched
    run_jobs_batched(jobs, gate, a.shard, a.nshards, a.device, a.compile, batch=a.batch, policy_device="cpu")


def cmd_su_reduce(a):
    s = S.summarize_round(a.variant, a.ctrl, a.round)
    s["provenance"] = provenance()
    write_json(S.su_round_file(a.variant, a.ctrl, a.round), s)
    f = lambda x: "[" + ", ".join(f"{v:.2f}" for v in x) + "]"
    print(f"round {a.round} {a.ctrl}: used {f(s['delta_su_used_K']) if s['delta_su_used_K'] else '(settled only)'} -> "
          f"next {f(s['delta_su_next_K'])} K (settled {f(s['delta_settled_K'])}, unclipped q95 {f(s['quantile_unclipped_K'])}); "
          f"change {s['change_K'] if s['change_K'] is None else round(s['change_K'], 2)} K; n {s['n']} from {s['n_runs']} runs; "
          f"start-up steps > 800 K: {s['startup']['n_steps_over_800']} in {s['startup']['runs_over_800']} runs "
          f"(max {s['startup']['max_T_K']:.1f} K); converged {s['converged']}, final {s['final']}")


def cmd_su_finalize(a):
    rounds = []
    r = 0
    while S.su_round_file(a.variant, a.ctrl, r).exists():
        rounds.append(read_json(S.su_round_file(a.variant, a.ctrl, r)))
        r += 1
    if not rounds or not rounds[-1].get("final"):
        raise SystemExit("the start-up calibration has not finished")
    d = S.deployed_from(rounds)
    d["provenance"] = provenance()
    write_json(S.su_file(a.variant, a.ctrl), d)
    print(f"deployed start-up margins of {a.ctrl}: {[round(x, 2) for x in d['delta_su_K']]} K "
          f"(settled {[round(x, 2) for x in d['delta_settled_K']]} K), rounds {d['rounds_run']}, converged {d['converged']}")


def cmd_check_reduce(a):
    """v3 rule on the settled steps of the check runs (reported next to the O7 margins; nothing is deployed)."""
    import numpy as np
    from lmpc.mpc import calibrate as C
    g = S.gates(a.variant)["check"]
    settle = int(os.environ.get("SMOKE_SETTLE", C.SETTLE))
    per_u, per_su, runs = {}, {}, {}
    for j in S.check_jobs(a.variant):
        with np.load(ROOT / "runs" / g / f"{j['id']}.npz") as d:
            u = d["T_roll"] - d["T_pred"]
            per_u[j["path_name"]], per_su[j["path_name"]] = u[settle:], u[:S.K_SU]
        m = read_json(ROOT / "results" / g / "runs" / f"{j['id']}.json")["metrics"]
        runs[j["path_name"]] = dict(n_over_800=m["constraint"]["n_steps_over_upper"], max_T=m["constraint"]["max_tmax_K"],
                                    pct_under_760=m["constraint"]["pct_under_lower"], startup=m["startup"])
    delta = S.settled(a.variant)
    s = C.summarize_model(per_u, delta)
    out = dict(variant=a.variant, rule="v3 closed-loop rule (lmpc/mpc/calibrate.py) on the settled steps, reported only",
               delta_o7_K=delta, delta_check_K=s["delta_next_K"], change_K=s["change_K"], within_tol=s["change_K"] <= C.TOL_K,
               check=s, startup_quantile_on_scans_K=[S.conformal_quantile(np.concatenate(list(per_su.values()))[:, i])
                                                      for i in range(len(delta))],
               closed_loop=runs, provenance=provenance())
    write_json(ROOT / "results" / g / "settled_check.json", out)
    print(f"settled check {a.variant}: O7 margins {[round(x, 2) for x in delta]} K, with start-up margin "
          f"{[round(x, 2) for x in s['delta_next_K']]} K, change {s['change_K']:.2f} K (tolerance {C.TOL_K} K)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["next", "su-run", "su-reduce", "su-finalize", "run", "check-reduce", "list"])
    ap.add_argument("--variant", choices=list(S.VARIANTS), required=True)
    ap.add_argument("--ctrl", default=None)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--step", default=None, choices=["su", "check", "table2", "family", "eval"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--n-sim", type=int, default=None, help="override (smoke tests only)")
    a = ap.parse_args()
    if a.ctrl is not None and a.ctrl not in S.controllers(a.variant):
        raise SystemExit(f"--ctrl must be one of {list(S.controllers(a.variant))}")
    if a.cmd == "next":
        print(S.next_round(a.variant, a.ctrl))
    elif a.cmd == "su-run":
        if a.round != S.next_round(a.variant, a.ctrl):
            raise SystemExit(f"round {a.round} is not the next round of {a.ctrl}")
        jobs = S.su_jobs(a.variant, a.ctrl, a.round, S.used_in_round(a.variant, a.ctrl, a.round))
        run(jobs, S.gates(a.variant)["su"], a)
    elif a.cmd == "su-reduce":
        cmd_su_reduce(a)
    elif a.cmd == "su-finalize":
        cmd_su_finalize(a)
    elif a.cmd == "run":
        jobs, gate = step_jobs(a.variant, a.step, a.n_sim)
        run(jobs, gate, a)
    elif a.cmd == "check-reduce":
        cmd_check_reduce(a)
    elif a.cmd == "list":
        if a.step == "su":
            jobs = S.su_jobs(a.variant, a.ctrl, a.round, None)
        else:
            jobs, _ = step_jobs(a.variant, a.step, a.n_sim)
        for j in jobs:
            print(j["id"])
        print(f"{len(jobs)} jobs")


if __name__ == "__main__":
    main()
