"""Closed-loop training data of option O3 (fixed before any O3 run).

Paths: training classes only, new instances, disjoint from every evaluation path (Table 2,
family, oracle), every calibration scan and the v3 policy paths' role:
  - 46 corner-rich polylines from the S1 generator (lmpc.data.generators) with the new seed
    CL_SEED (same segment lengths, turn distribution and wall reflection as S1);
  - 54 runs on 9 new sizes / spacings of the H, V and S scans (6 runs each), all continuous
    over the run (no restart jump) and inside the 6 x 3 mm path area.
Controller: the v3 MPC (corner model s = run index mod 5, with its v3 calibrated margins)
plus exploration noise on the applied power: piecewise-constant offsets, segments of 5-20
steps, 0 with probability 1/3, otherwise N(0, (1.5 W)^2), clipped to [0, 20] W
(lmpc.mpc.closed_loop.exploration_noise). 320 steps per run.
Windows (windows_from_log): the closed-loop log has, at step k, the trunk y_k (measured T_max
and look-ahead temperatures at t_k), the path rows of the window and the applied powers, so
the window anchored at frame j = k - 1 of lmpc.data.windows.build_windows is
    U_k = [P_k .. P_{k+Nh-1} | rows_k],  Y_k = y_k,  S_k = truth[k .. k+Nh-1],  p_prev = P_{k-1}
for k = 1 .. n_sim - Nh (test P19 checks the equality with build_windows on recorded frames).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .generators import corner_rich_runs

CL_SEED = 70707
N_CR = 46
N_PER_SCAN = 6
N_SIM = 320
NOISE = dict(sigma=1.5, p_zero=1 / 3, seg=(5, 20))
SCANS = {  # name: (kind, length_x, length_y, num_interval)
    "H5x2N3": ("Horizontal", 0.005, 0.002, 3), "H4x3N4": ("Horizontal", 0.004, 0.003, 4),
    "H6x2N4": ("Horizontal", 0.006, 0.002, 4),
    "V5x2N4": ("Vertical", 0.005, 0.002, 4), "V4x3N3": ("Vertical", 0.004, 0.003, 3),
    "V6x2N3": ("Vertical", 0.006, 0.002, 3),
    "S5x3N4": ("Spiral", 0.005, 0.003, 4), "S4x3N5": ("Spiral", 0.004, 0.003, 5),
    "S6x2N5": ("Spiral", 0.006, 0.002, 5),
}


def _scan(kind, lx, ly, n) -> dict:
    return {"kind": "legacy", "type": f"{kind}ScanPath",
            "params": {"length_x": lx, "length_y": ly, "num_interval": n, "x_center": 0.0, "y_center": 0.0}}


def cl_runs() -> List[dict]:
    """The 100 run definitions (path, path type, controller seed, noise seed)."""
    runs = []
    cr = corner_rich_runs(N_CR, CL_SEED, path_ratios={"CornerRichPath": 1.0})
    for r in cr:
        runs.append(dict(path=r["path"], path_type="CornerRichPath", path_name=f"CR{r['sim_id']:02d}"))
    for name, (kind, lx, ly, n) in SCANS.items():
        for j in range(N_PER_SCAN):
            runs.append(dict(path=_scan(kind, lx, ly, n), path_type=f"{kind}ScanPath", path_name=f"{name}_{j}"))
    for i, r in enumerate(runs):
        r.update(index=i, model=f"main_corner_s{i % 5}", noise_seed=CL_SEED + 1000 + i)
    return runs


def data_jobs(gate: str = "O3D") -> List[dict]:
    return [dict(id=f"CL_{r['index']:03d}__{r['path_name']}", kind="mpc", model=r["model"], path=r["path"],
                 path_name=r["path_name"], path_type=r["path_type"], delta="cal", n_sim=N_SIM, block="cl_data",
                 explore=dict(seed=r["noise_seed"], **NOISE), cl_index=r["index"]) for r in cl_runs()]


def windows_from_log(log: Dict[str, np.ndarray], Nh: int = 5) -> Dict[str, np.ndarray]:
    """Training windows (U (n, Nh, 5), Y, S, p_prev, anchor) of one closed-loop log."""
    P, rows, y, truth = (np.asarray(log[k], dtype=float) for k in ("P", "rows", "y", "truth"))
    n = len(P)
    ks = np.arange(1, n - Nh + 1)
    J = ks[:, None] + np.arange(Nh)[None, :]
    U = np.concatenate([P[J][..., None], rows[ks]], axis=-1)
    return dict(U=U, Y=y[ks], S=truth[J], p_prev=P[ks - 1], anchor=ks - 1)
