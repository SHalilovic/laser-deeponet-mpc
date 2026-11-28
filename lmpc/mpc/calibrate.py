"""Closed-loop calibration of per-step safety margins (gate G5, fixed before the runs).

Why: the open-loop rule of the v2 bundle (95 % quantile of the one-step under-prediction on
the random-excitation windows of S3) gave delta = 36-40 K, the width of the 760-800 K window,
because 39 % of the S3 windows come from corner-rich runs and random power steps of up to
20 W, neither of which occurs under the controller. The margin is therefore calibrated on the
errors the controller actually meets.

Rule
1. Calibration scans: CAL_PATHS, eight scan paths of the three seen geometry classes
   (horizontal, vertical, spiral) with other sizes and line or arm spacings. None is used in
   any evaluation (Table 2/3, delta sweep, family, policy); all stay inside the path area
   and run 320 steps without the periodic restart of the legacy scan functions.
2. For each corner model (main_corner_s0..s4) the MPC runs in closed loop with the FDM plant
   on every calibration scan. At every step k the whole plan P_k..P_{k+Nh-1} is also
   simulated with the FDM from the current true state, which gives the true T_max at
   t_{k+1..k+Nh} under exactly the inputs the surrogate predicted for.
3. Per-step under-prediction u_{k,i} = T_FDM(k+i | plan_k) - T_hat(k+i | k), i = 1..Nh,
   settled steps k >= 10, pooled over the eight scans (8 x 310 values per step).
4. delta_i = max(0, the ceil((n + 1) 0.95)-th order statistic of u_{., i}) (split conformal,
   95 % per step; a margin never loosens the 800 K bound).
5. The margins change the closed loop, so the calibration is repeated: round 0 with
   delta = 0, round r >= 1 with the margins from round r - 1. Stop after round r >= 1 when
   every margin of every model changed by at most TOL_K, or after round MAX_ROUNDS - 1.
   Deployed: the margins from the residuals of the last round; if the last round did not
   converge, the elementwise maximum of the margins used in it and computed from it.
Reported with each margin: a 90 % interval by a scan-level bootstrap (2000 resamples of the
eight scans), the joint coverage of all Nh steps on the calibration data, the per-step 99 %
quantile (Bonferroni version with joint coverage >= 95 %, not deployed), and the check that
the rollout of the applied step equals the plant step.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..common import ROOT, read_json

CAL_MODELS = [f"main_corner_s{s}" for s in range(5)]
N_SIM = 320
SETTLE = 10
Q = 0.95
TOL_K = 2.0
MAX_ROUNDS = 3
N_BOOT = 2000
GATE = "G5"
CAL_DIR = ROOT / "results" / GATE / "calibration"


def _scan(kind: str, lx: float, ly: float, n: int) -> dict:
    return {"kind": "legacy", "type": f"{kind}ScanPath",
            "params": {"length_x": lx, "length_y": ly, "num_interval": n, "x_center": 0.0, "y_center": 0.0}}


CAL_PATHS: Dict[str, dict] = {
    "H6x3N2": _scan("Horizontal", 0.006, 0.003, 2),   # the training horizontal scan (not evaluated in closed loop)
    "H5x3N3": _scan("Horizontal", 0.005, 0.003, 3),
    "H4x2N2": _scan("Horizontal", 0.004, 0.002, 2),
    "V5x3N2": _scan("Vertical", 0.005, 0.003, 2),
    "V6x2N4": _scan("Vertical", 0.006, 0.002, 4),
    "V4x3N2": _scan("Vertical", 0.004, 0.003, 2),
    "S6N3": _scan("Spiral", 0.006, 0.003, 3),
    "S6N4": _scan("Spiral", 0.006, 0.003, 4),
}


def conformal_quantile(r, q: float = Q) -> float:
    r = np.sort(np.asarray(r, dtype=float))
    n = len(r)
    k = math.ceil((n + 1) * q)
    return float(r[min(k, n) - 1])


def round_file(r: int) -> Path:
    return CAL_DIR / f"round{r}.json"


def job_id(r: int, model: str, path: str) -> str:
    return f"CAL_r{r}__{model}__{path}"


def margins_for_round(r: int) -> Dict[str, object]:
    if r == 0:
        return {m: 0.0 for m in CAL_MODELS}
    prev = read_json(round_file(r - 1))["models"]
    return {m: [float(v) for v in prev[m]["delta_next_K"]] for m in CAL_MODELS}


def cal_jobs(r: int) -> List[dict]:
    d = margins_for_round(r)
    return [dict(id=job_id(r, m, p), kind="mpc", model=m, path=spec, path_name=p, delta=d[m], n_sim=N_SIM,
                 rollout=True, block="calibration", round=r)
            for m in CAL_MODELS for p, spec in CAL_PATHS.items()]


def next_round() -> object:
    """Next round to run, or 'done'."""
    r = 0
    while round_file(r).exists():
        if read_json(round_file(r)).get("final"):
            return "done"
        r += 1
    return r


def load_residuals(r: int, model: str, settle: int = SETTLE):
    """u (n_k, Nh) per scan, the rollout check and the run metrics."""
    per_path, check, runs = {}, 0.0, {}
    for p in CAL_PATHS:
        jid = job_id(r, model, p)
        f = ROOT / "runs" / GATE / f"{jid}.npz"
        j = ROOT / "results" / GATE / "runs" / f"{jid}.json"
        if not f.exists() or not j.exists():
            raise FileNotFoundError(f"calibration run {jid} is missing (see results/{GATE}/runs/{jid}.failed.json)")
        with np.load(f) as d:
            per_path[p] = (d["T_roll"] - d["T_pred"])[settle:]
            check = max(check, float(np.max(np.abs(d["T_roll"][:, 0] - d["truth"]))))
        res = read_json(j)
        m = res["metrics"]
        runs[p] = dict(delta_K=res["delta_K"], max_T=m["constraint"]["max_tmax_K"], n_over_800=m["constraint"]["n_steps_over_upper"],
                       pct_under_760=m["constraint"]["pct_under_lower"], mean_P=m["control_effort"]["mean_power_W"],
                       n_not_converged=m["timing"].get("n_not_converged", 0))
    return per_path, check, runs


def summarize_model(per_path: Dict[str, np.ndarray], delta_used, seed: int = 1) -> dict:
    U = np.concatenate(list(per_path.values()))
    Nh = U.shape[1]
    q_raw = [conformal_quantile(U[:, i]) for i in range(Nh)]
    delta_next = [max(0.0, v) for v in q_raw]
    q_bonf = 1.0 - (1.0 - Q) / Nh
    rng = np.random.default_rng(seed)
    names = list(per_path)
    boot = np.empty((N_BOOT, Nh))
    for b in range(N_BOOT):
        pick = rng.choice(len(names), size=len(names), replace=True)
        Ub = np.concatenate([per_path[names[i]] for i in pick])
        boot[b] = [max(0.0, conformal_quantile(Ub[:, i])) for i in range(Nh)]
    dn = np.asarray(delta_next)
    du = np.atleast_1d(np.asarray(delta_used, dtype=float))
    du = np.full(Nh, float(du[0])) if du.size == 1 else du
    return dict(
        delta_used_K=du.tolist(), delta_next_K=delta_next, quantile_unclipped_K=q_raw,
        change_K=float(np.max(np.abs(dn - du))),
        bootstrap90_K=[np.percentile(boot, 5, axis=0).tolist(), np.percentile(boot, 95, axis=0).tolist()],
        delta_bonferroni_K=[max(0.0, conformal_quantile(U[:, i], q_bonf)) for i in range(Nh)], q_bonferroni=q_bonf,
        joint_coverage_of_delta_next=float(np.mean((U <= dn[None, :]).all(axis=1))),
        coverage_of_delta_used_per_step=(U <= du[None, :]).mean(axis=0).tolist(),
        mean_underprediction_K=U.mean(axis=0).tolist(), rms_underprediction_K=np.sqrt((U ** 2).mean(axis=0)).tolist(),
        n=int(len(U)), n_scans=len(names),
        per_scan_q95_K={p: [float(np.quantile(per_path[p][:, i], Q)) for i in range(Nh)] for p in names})


def deployed_margins(last_round: dict, model: str) -> list:
    """Margins to deploy from the final round file (rule 5)."""
    s = last_round["models"][model]
    if last_round.get("converged") or last_round["round"] == 0:
        return [float(v) for v in s["delta_next_K"]]
    return [float(max(a, b)) for a, b in zip(s["delta_used_K"], s["delta_next_K"])]
