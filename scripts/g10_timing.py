#!/usr/bin/env python3
"""Gate G10: timing benchmarks on the stated hardware (implementation strategy WP12).

    python scripts/g10_timing.py [--device cuda]

  FDM: time per control interval, batch 1, of the Revision 0 scheme and of the production
       solver, CPU and GPU (GPU eager and compiled); and an Nh-step horizon
  surrogate: forward pass of the deployed model, CPU, batch 1 (PyTorch float32/float64, CasADi)
  MPC: solve time over 300 validation states (limited-memory and exact Hessian)
  policy, policy + filter, oracle: from results/G9/policy_diagnostics.json and results/G8
Writes results/G10/timing.json. Every ratio used in the paper is computed from this file.
"""
import argparse
import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json          # noqa: E402
from lmpc.models.registry import model_dir                           # noqa: E402
from lmpc.models.store import Surrogate                              # noqa: E402
from lmpc.mpc.casadi_export import casadi_predictor                  # noqa: E402
from lmpc.mpc.controller import MPCConfig, SurrogateMPC              # noqa: E402
from lmpc.mpc.jobs import resolve_delta                              # noqa: E402
from lmpc.mpc.plant import Plant                                     # noqa: E402
from lmpc.solver import SolverConfig                                 # noqa: E402

SPEC = {"kind": "legacy", "type": "VerticalScanPath",
        "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2, "x_center": 0.0, "y_center": 0.0}}
DT = 1.25e-4


def fdm_step_ms(cfg, device, compile_rhs, n_warm=5, n=20):
    p = Plant(cfg, SPEC, n_warm + n + 1, device=device, compile_rhs=compile_rhs)
    for _ in range(n_warm):
        p.step(14.0)
    t0 = time.perf_counter()
    for _ in range(n):
        p.step(14.0)
    return 1e3 * (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-states", type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = {}
    prod = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
    leg = SolverConfig.legacy()
    fdm = {}
    for tag, cfg in (("revision0_scheme", leg), ("production", prod)):
        fdm[f"{tag}_cpu_1thread_ms"] = fdm_step_ms(cfg, "cpu", False, n=5 if tag == "production" else 20)
        if a.device.startswith("cuda") and torch.cuda.is_available():
            fdm[f"{tag}_gpu_eager_ms"] = fdm_step_ms(cfg, a.device, False)
            try:
                fdm[f"{tag}_gpu_compiled_ms"] = fdm_step_ms(cfg, a.device, True)
            except Exception as exc:
                fdm[f"{tag}_gpu_compiled_error"] = repr(exc)
    out["fdm_per_control_interval"] = fdm
    sur = Surrogate(model_dir("main_corner_s0"), device="cpu", dtype=torch.float32)
    with np.load(ROOT / "data" / "windows" / "S1_Nh5_temps.npz") as w:
        sp = read_json(ROOT / "data" / "splits_G3.json")["splits"]["0"]
        idx = np.where(np.isin(w["run"], sp["val"]))[0]
        idx = np.random.default_rng(0).choice(idx, size=a.n_states, replace=False)
        U, Y, Pp = w["U"][idx], w["Y"][idx], w["p_prev"][idx]
    Ut, Yt = torch.as_tensor(U[:1], dtype=torch.float32), torch.as_tensor(Y[:1], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(100):
            sur.forward_t(Ut, Yt)
        ts = []
        for _ in range(2000):
            t0 = time.perf_counter(); sur.forward_t(Ut, Yt); ts.append(time.perf_counter() - t0)
    f = casadi_predictor(Surrogate(model_dir("main_corner_s0"), device="cpu"))
    u0, y0 = U[0].ravel(), Y[0]
    for _ in range(100):
        f(u0, y0)
    tc = []
    for _ in range(2000):
        t0 = time.perf_counter(); f(u0, y0); tc.append(time.perf_counter() - t0)
    out["surrogate_forward_cpu_batch1_ms"] = dict(pytorch_float32_median=1e3 * float(np.median(ts)),
                                                  casadi_median=1e3 * float(np.median(tc)))
    sur64 = Surrogate(model_dir("main_corner_s0"), device="cpu")
    delta = resolve_delta("cal", "main_corner_s0")
    for hess in ("limited-memory", "exact"):
        mpc = SurrogateMPC(sur64, MPCConfig(delta=delta, hessian=hess))
        st, it, ok = [], [], []
        for i in range(len(idx)):
            r = mpc.solve(Y[i], U[i][:, 1:].reshape(-1), float(Pp[i]))
            st.append(r["solve_s"]); it.append(r["iters"]); ok.append(r["success"])
        st = 1e3 * np.array(st)
        out[f"mpc_solve_{hess}_ms"] = dict(mean=float(st.mean()), median=float(np.median(st)),
                                           p95=float(np.percentile(st, 95)), max=float(st.max()),
                                           mean_iters=float(np.mean(it)), n_not_converged=int(np.sum(~np.array(ok))))
    fdm_h = fdm.get("production_gpu_compiled_ms", fdm.get("production_gpu_eager_ms", fdm["production_cpu_1thread_ms"]))
    out["ratios"] = dict(
        control_interval_ms=1e3 * DT,
        surrogate_over_interval=out["surrogate_forward_cpu_batch1_ms"]["pytorch_float32_median"] / (1e3 * DT),
        mpc_over_interval=out["mpc_solve_limited-memory_ms"]["mean"] / (1e3 * DT),
        fdm_horizon_over_surrogate=5 * fdm_h / out["surrogate_forward_cpu_batch1_ms"]["pytorch_float32_median"])
    for name, f_ in (("policy", ROOT / "results" / "G9" / "policy_diagnostics.json"),
                     ("oracle", ROOT / "results" / "G8" / "oracle_comparison.json")):
        if f_.exists():
            out[name] = read_json(f_)
    write_json(ROOT / "results" / "G10" / "timing.json", dict(out, provenance=provenance(device=a.device)))
    print({k: v for k, v in out.items() if k not in ("policy", "oracle")})


if __name__ == "__main__":
    main()
