#!/usr/bin/env python3
"""Time per control interval of the solver for several grids and batch sizes.

    python scripts/benchmark_solver.py --device cuda --batches 1 8 32 [--compile]

Writes results/benchmark_solver_<device>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.solver import FVHeatSolver, SolverConfig, make_path      # noqa: E402
from lmpc.solver.io import environment                             # noqa: E402

PATH = {"kind": "legacy", "type": "VerticalScanPath",
        "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2, "x_center": 0.0, "y_center": 0.0}}
CONFIGS = {
    "legacy": SolverConfig.legacy(),
    "candidate_dz25": SolverConfig.candidate(),
    "dz12.5": SolverConfig.candidate(dz_top=12.5e-6),
}

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--compile", action="store_true")
a = ap.parse_args()

out = dict(environment=environment(), device=a.device, compile=a.compile, results=[])
for name, cfg in CONFIGS.items():
    for B in a.batches:
        s = FVHeatSolver(cfg, batch=B, device=a.device, compile_rhs=a.compile)
        s.set_paths([make_path(PATH, cfg.dt_control)] * B, a.steps + 3)
        for _ in range(3):                                   # warm-up (and compilation)
            s.step(np.full(B, 15.0))
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(a.steps):
            s.step(np.full(B, 15.0))
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms = 1e3 * (time.time() - t0) / a.steps
        r = dict(config=name, batch=B, nodes=s.grid.n_nodes, substeps=s.m, ms_per_step_batch=ms,
                 ms_per_step_per_run=ms / B, s_per_400_step_run=0.4 * ms / B)
        out["results"].append(r)
        print(f"{name:15s} B={B:3d} nodes {s.grid.n_nodes/1e6:.2f} M m={s.m:3d}: "
              f"{ms:8.1f} ms/step (batch), {ms / B:7.2f} ms/step/run, {0.4 * ms / B:6.1f} s per 400-step run")
        del s
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / f"benchmark_solver_{a.device.replace(':', '')}{'_compile' if a.compile else ''}.json").write_text(json.dumps(out, indent=1))
