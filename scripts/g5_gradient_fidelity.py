#!/usr/bin/env python3
"""Gate G5: gradient fidelity of the embedded surrogate (Sec. 4.1, Revision 0 protocol).

    python scripts/g5_gradient_fidelity.py [--device cuda] [--model main_corner_s0]

At 12 operating points along the spiral path (FDM heated at 13 W), compare the analytic
dT_hat_{k+1}/dP_{k+1} of the CasADi graph with a central difference of the FDM
(production solver, dP = 0.25 W). Writes results/G5/gradient_fidelity.json.
"""
import argparse
import sys
from pathlib import Path

import casadi as ca
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, write_json                 # noqa: E402
from lmpc.models.registry import model_dir                      # noqa: E402
from lmpc.models.store import Surrogate                         # noqa: E402
from lmpc.mpc.casadi_export import casadi_predictor             # noqa: E402
from lmpc.mpc.plant import Plant, path_coords, path_rows, trunk_temps  # noqa: E402
from lmpc.solver import SolverConfig                            # noqa: E402

SPEC = {"kind": "legacy", "type": "SpiralScanPath",
        "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2, "x_center": 0.0, "y_center": 0.0}}
N_T, N_POINTS, BASE_P, DP = 160, 12, 13.0, 0.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="main_corner_s0")
    a = ap.parse_args()
    sur = Surrogate(model_dir(a.model))
    Nh = sur.Nh
    f = casadi_predictor(sur)
    u = ca.MX.sym("u", Nh * 5)
    y = ca.MX.sym("y", int(sur.spec["trunk_dim"]))
    jac = ca.Function("J", [u, y], [ca.jacobian(f(u, y)[0], u)[0]])
    cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
    ks = np.linspace(10, N_T - Nh - 5, N_POINTS).astype(int)
    coords = path_coords(SPEC, N_T, Nh, cfg.dt_control)
    plant = Plant(cfg, SPEC, N_T + 2, device=a.device)
    states = {}
    for k in range(max(ks) + 1):
        if k in ks:
            states[k] = (plant.state(), plant.field())
        plant.step(BASE_P)
    pert = Plant(cfg, [SPEC, SPEC], N_T + 2, device=a.device)
    rows = []
    for k in ks:
        (T, n), field = states[k]
        y_k = trunk_temps(field, float(field.max()), coords, k, Nh, plant.x_pix, plant.y_pix)
        rw = path_rows(coords, k, Nh, cfg.dt_control)
        uk = np.column_stack([np.full(Nh, BASE_P), rw]).ravel()
        g_ana = float(jac(uk, y_k))
        pert.set_state(T.expand((2,) + tuple(T.shape[1:])).clone(), n)
        tm = pert.step([BASE_P + DP, BASE_P - DP])
        g_fdm = float((tm[0] - tm[1]) / (2 * DP))
        rows.append(dict(k=int(k), analytic_K_per_W=g_ana, fdm_K_per_W=g_fdm))
        print(f"k={k:3d}  analytic {g_ana:7.3f}  FDM {g_fdm:7.3f} K/W")
    A = np.array([r["analytic_K_per_W"] for r in rows])
    F = np.array([r["fdm_K_per_W"] for r in rows])
    err = np.abs(A - F)
    res = dict(points=rows, sign_agreement=float(np.mean(np.sign(A) == np.sign(F))),
               mean_abs_err_K_per_W=float(err.mean()), median_abs_err_K_per_W=float(np.median(err)),
               median_abs_fdm_K_per_W=float(np.median(np.abs(F))), model=a.model,
               protocol=dict(path="SpiralScanPath", base_power_W=BASE_P, dP_W=DP, n_points=N_POINTS),
               provenance=provenance(device=a.device))
    write_json(ROOT / "results" / "G5" / "gradient_fidelity.json", res)
    print(f"sign agreement {100 * res['sign_agreement']:.0f} %, mean |err| {res['mean_abs_err_K_per_W']:.2f} K/W, "
          f"median |FDM| {res['median_abs_fdm_K_per_W']:.2f} K/W")


if __name__ == "__main__":
    main()
