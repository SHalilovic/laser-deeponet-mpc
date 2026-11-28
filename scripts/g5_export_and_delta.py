#!/usr/bin/env python3
"""Gate G5, steps 1-2: CasADi export check (WP6) and the open-loop margins (v2 rule, reported).

    python scripts/g5_export_and_delta.py

Export check, for every model used in closed loop: CasADi graph vs PyTorch (float64) on
10^4 validation windows of S1 and 10^4 Gaussian inputs in standardized space.
Pass criterion: outputs below 1e-9 K, Jacobians below 1e-8 relative (smooth activations).
For the ReLU comparison model the difference is the deviation of the smooth ReLU
(Eq. 10 of the submission) from the exact network (R2.5).

Open-loop margin (pre-registered rule of the v2 bundle, kept for comparison; the deployed
margins come from the closed-loop calibration, scripts/g5_closed_loop_delta.py):
delta_OL = the ceil((n + 1) 0.95)-th order statistic of the one-step under-prediction
r = T_FDM(k+1) - T_hat(k+1|k) over all windows of the calibration set S3 (split conformal),
for each model. Also a 90 % interval by a trajectory-block bootstrap (2000 resamples of the
64 runs), the same quantile for the horizon maximum, and the quantile on the smooth-path
runs and on the corner-rich runs of S3 separately.
Writes results/G5/export_check.json and results/G5/delta_open_loop.json.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json      # noqa: E402
from lmpc.mpc.casadi_export import export_check                 # noqa: E402
from lmpc.models.registry import model_dir, model_list, selected_activation  # noqa: E402
from lmpc.models.store import Surrogate, is_complete            # noqa: E402

CL_MODELS = ([f"main_corner_s{s}" for s in range(5)] + [f"main_base_s{s}" for s in range(5)]
             + ["abl_Nh3_s0", "abl_Nh7_s0", "abl_Nh10_s0", "ssar_s0", "sel_relu_S1_s0"])
Q = 0.95


def conformal_quantile(r, q=Q):
    r = np.sort(np.asarray(r))
    n = len(r)
    k = math.ceil((n + 1) * q)
    return float(r[min(k, n) - 1])


def main():
    act = selected_activation()
    splits = read_json(ROOT / "data" / "splits_G3.json")["splits"]
    out = {}
    rng = np.random.default_rng(0)
    cache = {}
    for name in CL_MODELS:
        d = model_dir(name)
        if not is_complete(d):
            continue
        sur = Surrogate(d, device="cpu")
        Nh = sur.Nh
        key = f"S1_Nh{Nh}_temps"
        if key not in cache:
            with np.load(ROOT / "data" / "windows" / f"{key}.npz") as w:
                cache[key] = {k: w[k] for k in ("U", "Y", "S", "run")}
        W = cache[key]
        val_runs = splits[str(sur.meta.get("split_seed", 0))]["val"]
        idx = np.where(np.isin(W["run"], val_runs))[0]
        idx = rng.choice(idx, size=min(10000, len(idx)), replace=False)
        U, Y = W["U"][idx], W["Y"][idx]
        res = {"validation_windows": export_check(sur, U, Y)}
        # Gaussian inputs in standardized space
        if sur.kind == "msdeeponet":
            un = rng.standard_normal((10000, Nh * 5))
            yn = rng.standard_normal((10000, Y.shape[1]))
            Ug = (un * sur.norm["u_std"] + sur.norm["u_mean"]).reshape(-1, Nh, 5)
            Yg = yn * sur.norm["y_std"] + sur.norm["y_mean"]
            res["gaussian_inputs"] = export_check(sur, Ug, Yg)
        act_m = sur.spec.get("activation")
        smooth = act_m != "relu"
        ok = all(v["max_abs_output_diff_K"] < 1e-9 and v["max_rel_jacobian_diff"] < 1e-8 for v in res.values())
        res.update(activation=act_m, criterion_applies=smooth, passed=bool(ok) if smooth else None)
        out[name] = res
        print(f"{name:18s} {act_m:5s} out {res['validation_windows']['max_abs_output_diff_K']:.2e} K, "
              f"jac {res['validation_windows']['max_rel_jacobian_diff']:.2e}" + ("" if smooth else "  (smooth ReLU)"))
    write_json(ROOT / "results" / "G5" / "export_check.json", dict(models=out, provenance=provenance(activation=act)))

    # ---- margin on S3
    with np.load(ROOT / "data" / "windows" / "S3_Nh5_temps.npz") as w:
        W3 = {k: w[k] for k in ("U", "Y", "S", "run")}
        cr_run = np.asarray(w["path_type"]) == "CornerRichPath"
    is_cr = cr_run[W3["run"]]
    deltas = {}
    for name in [f"main_corner_s{s}" for s in range(5)] + [f"main_base_s{s}" for s in range(5)]:
        d = model_dir(name)
        if not is_complete(d):
            continue
        sur = Surrogate(d, device="cpu")
        pred = sur.predict(W3["U"], W3["Y"])
        r1 = W3["S"][:, 0] - pred[:, 0]
        rmax = (W3["S"] - pred).max(axis=1)
        runs = np.unique(W3["run"])
        boot = []
        brng = np.random.default_rng(1)
        by_run = {r: r1[W3["run"] == r] for r in runs}
        for _ in range(2000):
            pick = brng.choice(runs, size=len(runs), replace=True)
            boot.append(conformal_quantile(np.concatenate([by_run[r] for r in pick])))
        deltas[name] = dict(delta_K=conformal_quantile(r1), n=int(len(r1)), n_runs=int(len(runs)),
                            bootstrap90_K=[float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
                            delta_horizon_max_K=conformal_quantile(rmax),
                            mean_signed_r1_K=float(r1.mean()), share_underpredicted=float(np.mean(r1 > 0)),
                            q99_K=float(np.quantile(r1, 0.99)),
                            delta_smooth_runs_K=conformal_quantile(r1[~is_cr]) if (~is_cr).any() else None,
                            delta_corner_rich_runs_K=conformal_quantile(r1[is_cr]) if is_cr.any() else None,
                            share_corner_rich_windows=float(is_cr.mean()))
        print(f"{name}: open-loop delta = {deltas[name]['delta_K']:.2f} K (90 % bootstrap {deltas[name]['bootstrap90_K'][0]:.2f}"
              f"-{deltas[name]['bootstrap90_K'][1]:.2f} K), horizon max {deltas[name]['delta_horizon_max_K']:.2f} K")
    write_json(ROOT / "results" / "G5" / "delta_open_loop.json",
               dict(rule="open loop (v2 rule, not deployed): split conformal 95 % quantile of the one-step "
                         "under-prediction on all S3 windows (ceil((n+1) 0.95)-th order statistic)",
                    models=deltas, provenance=provenance(activation=act)))


if __name__ == "__main__":
    main()
