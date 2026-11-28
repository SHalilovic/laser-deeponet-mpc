#!/usr/bin/env python3
"""Gate G3, step 1: build the simulation jobs for the data sets S1-S4.

    python scripts/g3_make_data_jobs.py        -> jobs/data_G3.json, data/manifest_G3.json

All sets use the production discretization fixed at gate G2
(configs/solver_production.json). Outputs of the runs go to runs/data_G3/<set>/.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.data.sets import build_sets, jobs_for, manifest   # noqa: E402
from lmpc.solver import SolverConfig                         # noqa: E402


def main():
    cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
    sets = build_sets()
    jobs = jobs_for(sets)
    (ROOT / "jobs").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    spec = {"name": "data_G3", "solver_configs": {"production": cfg.to_dict()}, "jobs": jobs}
    (ROOT / "jobs" / "data_G3.json").write_text(json.dumps(spec))
    (ROOT / "data" / "manifest_G3.json").write_text(json.dumps(manifest(sets), indent=1))
    # consistency check against gate G2: production solver on the published vertical sequence
    check = {"name": "check_G3", "solver_configs": {"production": cfg.to_dict()}, "jobs": [{
        "id": "clvert_production", "solver": "production",
        "path": {"kind": "legacy", "type": "VerticalScanPath",
                 "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2,
                            "x_center": 0.0, "y_center": 0.0}},
        "power": {"csv": "legacy:results for the paper/timeseries_corneraug_VerticalScanPath_tight13.csv",
                  "column": "power_W"},
        "n_steps": 320, "store_frames": False, "out": "clvert_production.npz"}]}
    (ROOT / "jobs" / "check_G3.json").write_text(json.dumps(check, indent=1))
    for name, runs in sets.items():
        print(f"{name}: {len(runs)} runs | paths {dict(Counter(r['path_type'] for r in runs))} | "
              f"profiles {dict(Counter(r['profile'] for r in runs))}")
    print(f"{len(jobs)} simulation jobs (S2 shares its smooth-path runs with S1) -> jobs/data_G3.json")


if __name__ == "__main__":
    main()
