"""Data sets of Revision 1 (implementation strategy WP3), all seeded.

S1  D_corner      320 runs, Revision 0 schedule (seed 12345): H/V/S/CR = 64/64/64/128
S2  D_base        320 runs paired with S1: run i has the power sequence of S1 run i;
                  runs on smooth paths are identical to S1 (not simulated twice); the
                  128 corner-rich runs get smooth paths, giving H/V/S = 107/107/106
S3  calibration    64 runs from the S1 generator with a new seed (margin delta only)
S4  offline test   36 runs: 4 paths (H, V, S, diagonal) x 3 excitation classes x 3
                  realizations, levels U(0, P_max) as in training, 330 steps
"""
from __future__ import annotations

from typing import Dict, List

from .generators import (N_FRAMES, corner_rich_runs, offline_test_runs, paired_base_runs)

SEEDS = {"S1": 12345, "S2_pairing": 54321, "S3": 20260, "S4": 40000}
N_RUNS = {"S1": 320, "S3": 64}
S4_STEPS = 330          # 320 evaluated steps + horizon; the diagonal path is valid to 385


def run_name(r: dict) -> str:
    return f"sim_{r['sim_id']:04d}_{r['path_type']}_{r['profile']}"


def build_sets() -> Dict[str, List[dict]]:
    s1 = corner_rich_runs(N_RUNS["S1"], SEEDS["S1"])
    s2 = paired_base_runs(s1, SEEDS["S2_pairing"])
    s3 = corner_rich_runs(N_RUNS["S3"], SEEDS["S3"])
    s4 = offline_test_runs(SEEDS["S4"], n_real=3, n_steps=S4_STEPS)
    for r in s1:
        r["file"] = f"S1/{run_name(r)}.npz"
    for r in s2:
        # identical runs are shared with S1 (same path and power -> same trajectory)
        r["file"] = (f"S2/{run_name(r)}.npz" if r["paired_from_corner"]
                     else f"S1/{run_name(r)}.npz")
    for r in s3:
        r["file"] = f"S3/{run_name(r)}.npz"
    for r in s4:
        r["file"] = f"S4/sim_{r['sim_id']:04d}_{r['path_type']}_{r['profile']}_r{r['realization']}.npz"
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4}


def jobs_for(sets: Dict[str, List[dict]], solver_key: str = "production") -> List[dict]:
    """One simulation job per distinct file."""
    jobs, seen = [], set()
    for name in ("S1", "S2", "S3", "S4"):
        for r in sets[name]:
            if r["file"] in seen:
                continue
            seen.add(r["file"])
            n = len(r["power"])
            jobs.append({"id": r["file"][:-4].replace("/", "__"), "solver": solver_key,
                         "set": r["file"].split("/")[0], "sim_id": r["sim_id"],
                         "path_type": r["path_type"], "profile": r["profile"],
                         "path": r["path"], "power": {"values": [float(v) for v in r["power"]]},
                         "n_steps": n, "store_frames": True, "out": r["file"]})
    return jobs


def manifest(sets: Dict[str, List[dict]]) -> dict:
    """Run lists per set (without the large arrays), for windows and reports."""
    out = {}
    for name, runs in sets.items():
        out[name] = [{k: v for k, v in r.items() if k not in ("power", "power_full", "path")}
                     | {"path_kind": r["path"]["kind"]} for r in runs]
    out["seeds"] = SEEDS
    out["n_frames_training"] = N_FRAMES
    out["s4_steps"] = S4_STEPS
    return out
