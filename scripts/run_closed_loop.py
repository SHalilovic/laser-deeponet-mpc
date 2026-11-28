#!/usr/bin/env python3
"""Closed-loop experiments of gates G6-G9 (lists in lmpc/experiments.py).

    python scripts/run_closed_loop.py --gate G6 [--shard i --nshards n] [--device cuda] [--compile]
    python scripts/run_closed_loop.py --gate G6 --list          # print the job ids

G6 Table 2, Table 3, delta sweep, ReLU comparison, exact Hessian (73 runs)
G7 geometry family (69 runs)
G8 FDM-in-the-loop oracle (3 runs, GPU)
G9 learned policy (needs results/G9/policies.json from g9_policy.py train)
The IPOPT solves run on the CPU (one core per shard); the plant runs on --device.
Finished jobs (results/<gate>/runs/<id>.json) are skipped on restart.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import experiments as E                   # noqa: E402
from lmpc.common import read_json                    # noqa: E402


def jobs_for(gate):
    if gate == "G6":
        return E.g6_jobs()
    if gate == "G7":
        return E.g7_jobs()
    if gate == "G8":
        return E.g8_jobs()
    if gate == "G9":
        pols = read_json(ROOT / "results" / "G9" / "policies.json")["policies"]
        return E.g9_eval_jobs(pols)
    raise ValueError(gate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, choices=["G6", "G7", "G8", "G9"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of job ids")
    ap.add_argument("--n-sim", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--verbose-every", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = jobs_for(a.gate)
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["id"] in keep]
    if a.n_sim:
        for j in jobs:
            j["n_sim"] = a.n_sim
    if a.list:
        for j in jobs:
            print(j["id"])
        print(f"{len(jobs)} jobs")
        return
    import torch
    torch.set_num_threads(1)
    from lmpc.mpc.jobs import run_jobs
    run_jobs(jobs, a.gate, a.shard, a.nshards, a.device, a.compile, verbose_every=a.verbose_every)


if __name__ == "__main__":
    main()
