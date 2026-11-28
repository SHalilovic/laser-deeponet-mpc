#!/usr/bin/env python3
"""Closed-loop runs of the current stage (LMPC_OPTION, lmpc/options.py).

    python scripts/opt_run.py --step cal --round r [--shard i --nshards n] [--device cuda] [--compile]
    python scripts/opt_run.py --step table2|family|data [--shard i --nshards n] ...
    python scripts/opt_run.py --step table2 --list
    --batch B (option O7): lock-step batches of up to B runs on one batched plant (lmpc/mpc/batch_runner.py)

Steps (gates): cal -> results/<O>C (calibration round r), table2 -> results/<O>T,
family -> results/<O>F, data -> results/O3D (closed-loop training data of option O3),
v3fam -> results/O6V (option O6: v3 corner MPC seeds 1-2 on the family).
Finished runs (results/<gate>/runs/<id>.json) are skipped on restart.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import options as O                        # noqa: E402


def jobs_for(step, r, opt):
    g = O.gates(opt)
    if step == "cal":
        from lmpc.mpc import calib_opt as CO
        return CO.cal_jobs(opt, r), g["cal"]
    if step == "table2":
        return O.table2_jobs(opt), g["table2"]
    if step == "family":
        return O.family_jobs(opt), g["family"]
    if step == "v3fam":
        if opt != "O6":
            raise SystemExit("the v3 family completion belongs to option O6")
        return O.v3fam_jobs(), "O6V"
    if step == "data":
        if opt != "O3":
            raise SystemExit("closed-loop training data belong to option O3")
        from lmpc.data.cl_data import data_jobs
        return data_jobs(g["data"]), g["data"]
    raise ValueError(step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["cal", "table2", "family", "data", "v3fam"])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--option", default=None, help="default: LMPC_OPTION")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--n-sim", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--batch", type=int, default=1, help="lock-step batch size (1 = the batch-1 runner)")
    a = ap.parse_args()
    opt = a.option or O.option()
    jobs, gate = jobs_for(a.step, a.round, opt)
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["id"] in keep]
    if a.n_sim:
        for j in jobs:
            j["n_sim"] = min(int(j["n_sim"]), a.n_sim)
    if a.list:
        for j in jobs:
            print(j["id"], j.get("delta"), j.get("sd_scale", ""))
        print(f"{len(jobs)} jobs ({gate})")
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    if a.batch > 1:
        from lmpc.mpc.batch_runner import run_jobs_batched
        run_jobs_batched(jobs, gate, a.shard, a.nshards, a.device, a.compile, batch=a.batch)
        return
    from lmpc.mpc.jobs import run_jobs
    run_jobs(jobs, gate, a.shard, a.nshards, a.device, a.compile)


if __name__ == "__main__":
    main()
