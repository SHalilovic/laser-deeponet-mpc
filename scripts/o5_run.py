#!/usr/bin/env python3
"""Closed-loop evaluation of the O5 policies (list lmpc/policy/o5.py eval_jobs = the v3 G9 list).

    python scripts/o5_run.py [--shard i --nshards n] [--device cuda] [--compile] [--list] [--n-sim N]

Writes results/O5E/runs/<id>.json and runs/O5E/<id>.npz; finished runs are skipped on restart.
The plant runs on the GPU (batch 1 per process); the policy and filter run on the CPU in float64.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.policy import o5 as C                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--n-sim", type=int, default=None, help="override (smoke tests only)")
    a = ap.parse_args()
    jobs = C.all_eval_jobs()
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["id"] in keep]
    if a.n_sim:
        for j in jobs:
            j["n_sim"] = min(int(j["n_sim"]), a.n_sim)
    if a.list:
        for j in jobs:
            print(j["id"])
        print(f"{len(jobs)} jobs ({C.GATE_E})")
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from lmpc.mpc.jobs import run_jobs
    run_jobs(jobs, C.GATE_E, a.shard, a.nshards, a.device, a.compile, policy_device="cpu")


if __name__ == "__main__":
    main()
