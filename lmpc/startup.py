"""Option O8 (v4): calibrated start-up margins for the history-aware controllers of O7.

Decided on 25 Nov 2026, after the O7 results and before any O8 run.

Why. In O7 every metric counts the settled steps k >= 10 only (as in the submitted paper), and the margins were
calibrated on those steps. In the first 10 steps the past data of TiDE and MSD-H are padded with the cold start,
and the O7 logs show a few start-up steps above 800 K (steps 1-3, family paths that start near the plate centre;
step-1 under-predictions of 16-31 K), while O2 and O5 had none. The 8 calibration scans all start at a corner of the
path area: their start-up residuals give only about 10 K at step 1 (MSD-H), so the start-up margin is calibrated
on start-ups from varied start points instead (user decision, 25 Nov 2026).

Rule (fixed before the runs)
1. Start-up steps k = 0 .. K_SU - 1, K_SU = 10 (= the history length L, during which the past data are padded,
   = the settle window of all metrics). For k >= K_SU the deployed O7 margins delta_i are kept unchanged.
2. Start-up paths: N_SU = 96 new corner-rich polylines of the S1 generator (lmpc/data/generators.py: random start
   point and heading inside the path area, segments of 0.12-0.25 mm, turns of 30-170 deg), seed SU_SEED. They are
   training-class paths and none of them is an evaluation, family or calibration path. A start-up run lasts K_SU
   steps; at every step the whole plan is rolled out with the FDM from the true state (as the v3 calibration).
3. Controllers, each calibrated in its own closed loop:
     <variant>_ens   the O7 ensemble MPC (settled margins delta of O7)
     <prefix>        the O7 learned controllers <prefix>_s0..s2 with the grid filter on the same ensemble and the same
                     settled margins; one start-up margin for the three seeds (3 x 96 runs pooled)
4. Residuals u_{k,i} = T_FDM(k+i | plan_k) - T_hat(k+i | k), k < K_SU, i = 1..Nh, for the plan the bound acts on (the
   MPC plan; the filtered plan of the policy) and its ensemble prediction, pooled over the runs of the round.
5. delta_SU_i = max(delta_i, the ceil((n + 1) 0.95)-th order statistic of u_{., i}) (split conformal, 95 % per step;
   never smaller than the settled margin).
6. Rounds (the margin changes the closed loop): round 0 without start-up margin, round r >= 1 with the start-up margins
   computed in round r - 1; stop after round r >= 1 when every start-up margin changed by at most TOL_K = 2 K, at most
   MAX_ROUNDS = 3 rounds (0-2). If the last round did not converge, the elementwise maximum of the margins used in it
   and computed from it (the v3 rule).
Deployed: upper bound 800 K - delta_SU_i at the steps k < 10 and 800 K - delta_i at k >= 10, in the MPC constraint and
in the policy filter. The policies are not retrained.

Evaluation (lmpc/startup.py job lists): the ensemble MPC on the Table 2 paths and the 23 family paths (with plan
rollouts, as O7), the learned controllers s0-s2 with filter on the same paths (the runs without filter do not depend on
the margins and are not repeated), and a settled check: one round of the v3 rule (8 calibration scans, settled steps)
with the start-up margin in place, reported next to the O7 margins (the settled margins are kept). Metrics: settled
steps k >= 10 (as every table), start-up steps k < 10, all steps. References: the same O7 controllers without the
start-up margin (ref_o7), O2 'ens' (ref_o2) and the O5 policy (ref_o5).

Gates of an O8 sub-option (O8A = TiDE, O8B = MSD-H): <opt>U start-up calibration, <opt>K settled check, <opt>T Table 2,
<opt>F family, <opt>E policy evaluation; summary O8S.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .common import ROOT, read_json, ref_dir

K_SU = 10
N_SU = int(os.environ.get("SMOKE_NSU", 96))          # 96 (the environment variable is for smoke tests only)
SU_SEED = 88000
Q = 0.95
TOL_K = 2.0
MAX_ROUNDS = 3
N_BOOT = 2000
POLICY_SEEDS = (0, 1, 2)
GATE_S = "O8S"
REF_O7 = ref_dir("o7")

VARIANTS: Dict[str, dict] = {
    "msdh": dict(o7="O7B", option="O8B", ens="msdh_ens", prefix="hpol", title="MSD-H ensemble (msdh_s0..s4)"),
    "tide": dict(o7="O7A", option="O8A", ens="tide_ens", prefix="tpol", title="TiDE ensemble (tide_L10_s0..s4)"),
}


def gates(variant: str) -> dict:
    o = VARIANTS[variant]["option"]
    return dict(su=f"{o}U", check=f"{o}K", table2=f"{o}T", family=f"{o}F", eval=f"{o}E")


def controllers(variant: str) -> Dict[str, str]:
    """Start-up controllers of a variant: {name: 'mpc' | 'policy'}."""
    v = VARIANTS[variant]
    return {v["ens"]: "mpc", v["prefix"]: "policy"}


def policy_names(variant: str) -> List[str]:
    return [f"{VARIANTS[variant]['prefix']}_s{s}" for s in POLICY_SEEDS]


def variant_of_option(opt: str) -> str:
    return next(k for k, v in VARIANTS.items() if v["option"] == opt)


# ------------------------------------------------------------------------------------------ margins
def o7_delta_file(variant: str) -> Path:
    return REF_O7 / "results" / f"{VARIANTS[variant]['o7']}C" / "delta.json"


def settled(variant: str) -> List[float]:
    """Deployed O7 margins of the variant's ensemble MPC (also the margins of its policies), K."""
    v = VARIANTS[variant]
    d = read_json(o7_delta_file(variant))
    if d.get("option") != v["o7"]:
        raise ValueError(f"{o7_delta_file(variant)} is not the calibration of {v['o7']}")
    return [float(x) for x in d["models"][v["ens"]]["delta_K"]]


def su_dir(variant: str) -> Path:
    return ROOT / "results" / gates(variant)["su"] / "calibration"


def su_round_file(variant: str, ctrl: str, r: int) -> Path:
    return su_dir(variant) / f"{ctrl}_round{r}.json"


def su_file(variant: str, ctrl: str) -> Path:
    """Deployed start-up margins of one controller (written by finalize)."""
    return ROOT / "results" / gates(variant)["su"] / f"startup_{ctrl}.json"


def deployed_su(variant: str, ctrl: str) -> List[float]:
    d = read_json(su_file(variant, ctrl))
    if d.get("controller") != ctrl or d.get("variant") != variant:
        raise ValueError(f"{su_file(variant, ctrl)} is not the start-up calibration of {ctrl}")
    return [float(x) for x in d["delta_su_K"]]


def ctrl_of_job(job: dict) -> str:
    """Start-up controller of a job: the ensemble MPC, or the policy prefix for every seed."""
    v = VARIANTS[job["variant"]]
    return v["prefix"] if job.get("kind") == "o8_policy" else v["ens"]


def resolve(job: dict):
    """(settled margins, start-up margins or None) of an O8 job. delta: 'o7cal' or a list; startup: None, a list, or
    'o8cal' (the deployed start-up margins of the job's controller)."""
    variant = job["variant"]
    d = job.get("delta", "o7cal")
    delta = settled(variant) if d == "o7cal" else [float(x) for x in d]
    s = job.get("startup")
    if s is None:
        su = None
    elif s == "o8cal":
        su = deployed_su(variant, ctrl_of_job(job))
    else:
        su = [float(x) for x in s]
    if su is not None:
        if len(su) != len(delta):
            raise ValueError("start-up and settled margins need the same horizon")
        if any(a < b - 1e-12 for a, b in zip(su, delta)):
            raise ValueError("a start-up margin is smaller than the settled margin")
    return delta, su


def conformal_quantile(r, q: float = Q) -> float:
    r = np.sort(np.asarray(r, dtype=float))
    n = len(r)
    k = math.ceil((n + 1) * q)
    return float(r[min(k, n) - 1])


def su_margins(U: np.ndarray, delta) -> tuple:
    """(start-up margins, unclipped quantiles) from the pooled start-up residuals U (n, Nh)."""
    q = np.array([conformal_quantile(U[:, i]) for i in range(U.shape[1])])
    return np.maximum(np.asarray(delta, float), q), q


# ------------------------------------------------------------------------------------------ paths and jobs
def su_paths() -> Dict[str, dict]:
    """The N_SU start-up paths {name: spec}."""
    from .data.generators import corner_rich_runs
    runs = corner_rich_runs(N_SU, SU_SEED, path_ratios={"CornerRichPath": 1.0})
    return {f"SU{i:03d}": r["path"] for i, r in enumerate(runs)}


def su_job_id(r: int, name: str, path: str) -> str:
    return f"SU_r{r}__{name}__{path}"


def _mpc_job(variant: str, **kw) -> dict:
    from .options import controller_job
    v = VARIANTS[variant]
    return controller_job(v["option"], v["ens"], variant=variant, delta="o7cal", **kw)


def _pol_job(variant: str, pol: str, **kw) -> dict:
    return dict(kind="o8_policy", policy=pol, variant=variant, filter=True, delta="o7cal", **kw)


def su_jobs(variant: str, ctrl: str, r: int, used: Optional[List[float]], n_sim: int = K_SU) -> List[dict]:
    """Start-up runs of one controller in round r (used: start-up margins of the round, None in round 0)."""
    kind = controllers(variant)[ctrl]
    jobs = []
    for p, spec in su_paths().items():
        base = dict(path=spec, path_name=p, n_sim=n_sim, rollout=True, startup=used, block="startup_calibration",
                    round=r)
        if kind == "mpc":
            jobs.append(_mpc_job(variant, id=su_job_id(r, ctrl, p), **base))
        else:
            jobs += [_pol_job(variant, pol, id=su_job_id(r, pol, p), **base) for pol in policy_names(variant)]
    return jobs


def check_jobs(variant: str, n_sim: Optional[int] = None) -> List[dict]:
    """Settled check: the ensemble MPC with the deployed start-up margin on the 8 calibration scans (v3 rule)."""
    from .mpc import calibrate as C
    v = VARIANTS[variant]
    return [_mpc_job(variant, id=f"CK__{v['ens']}__{p}", path=spec, path_name=p, n_sim=n_sim or C.N_SIM, rollout=True,
                     startup="o8cal", block="settled_check") for p, spec in C.CAL_PATHS.items()]


def table2_jobs(variant: str, n_sim: Optional[int] = None) -> List[dict]:
    from .experiments import EVAL_PATHS, N_SIM
    from .options import PATHS3
    v = VARIANTS[variant]
    return [_mpc_job(variant, id=f"T2__{v['ens']}__startup__{p}", path=EVAL_PATHS[p], path_name=p, n_sim=n_sim or N_SIM,
                     rollout=True, startup="o8cal", block="table2") for p in PATHS3]


def family_jobs(variant: str, n_sim: Optional[int] = None) -> List[dict]:
    from .data.family import family_paths
    v = VARIANTS[variant]
    return [_mpc_job(variant, id=f"F__{g['name']}__{v['ens']}__startup", path=g["path"], path_name=g["name"],
                     n_sim=n_sim or g["n_sim"], rollout=True, startup="o8cal", block="family", family=g["family"],
                     param=g["param"], corner_steps=g["corner_steps"]) for g in family_paths()]


def eval_jobs(variant: str, n_sim: Optional[int] = None) -> List[dict]:
    """The learned controllers s0-s2 with filter and the deployed start-up margin: Table 2 paths and family
    (the ids of the O7 runs with filter)."""
    from .data.family import family_paths
    from .experiments import EVAL_PATHS, N_SIM
    jobs = []
    for pol in policy_names(variant):
        for p in EVAL_PATHS:
            jobs.append(_pol_job(variant, pol, id=f"PO__{pol}__filter__{p}", path=EVAL_PATHS[p], path_name=p,
                                 n_sim=n_sim or N_SIM, startup="o8cal", block="policy"))
        for g in family_paths():
            jobs.append(_pol_job(variant, pol, id=f"PF__{pol}__filter__{g['name']}", path=g["path"], path_name=g["name"],
                                 n_sim=n_sim or g["n_sim"], startup="o8cal", block="policy_family", family=g["family"],
                                 param=g["param"], corner_steps=g["corner_steps"]))
    return jobs


# ------------------------------------------------------------------------------------------ rounds
def next_round(variant: str, ctrl: str):
    r = 0
    while su_round_file(variant, ctrl, r).exists():
        if read_json(su_round_file(variant, ctrl, r)).get("final"):
            return "done"
        r += 1
    return r


def used_in_round(variant: str, ctrl: str, r: int) -> Optional[List[float]]:
    if r == 0:
        return None
    return [float(x) for x in read_json(su_round_file(variant, ctrl, r - 1))["delta_su_next_K"]]


def run_names(variant: str, ctrl: str) -> List[str]:
    return [ctrl] if controllers(variant)[ctrl] == "mpc" else policy_names(variant)


def load_round(variant: str, ctrl: str, r: int, k_su: int = K_SU):
    """Per run: start-up residuals u (k_su, Nh) and start-up statistics."""
    gate = gates(variant)["su"]
    per_u, stats, check = {}, {}, 0.0
    for name in run_names(variant, ctrl):
        for p in su_paths():
            jid = su_job_id(r, name, p)
            f = ROOT / "runs" / gate / f"{jid}.npz"
            if not f.exists() or not (ROOT / "results" / gate / "runs" / f"{jid}.json").exists():
                raise FileNotFoundError(f"start-up run {jid} is missing")
            with np.load(f) as d:
                per_u[jid] = (d["T_roll"] - d["T_pred"])[:k_su]
                t = d["truth"][:k_su]
                stats[jid] = dict(n_over_800=int((t > 800.0).sum()), max_T=float(t.max()),
                                  n_under_760=int((t < 760.0).sum()), mean_P=float(d["P"][:k_su].mean()))
                check = max(check, float(np.max(np.abs(d["T_roll"][:, 0] - d["truth"]))))
    return per_u, stats, check


def summarize_round(variant: str, ctrl: str, r: int, k_su: int = K_SU, seed: int = 1) -> dict:
    delta = np.asarray(settled(variant), float)
    used = used_in_round(variant, ctrl, r)
    per_u, stats, check = load_round(variant, ctrl, r, k_su)
    names = list(per_u)
    U = np.concatenate([per_u[j] for j in names])
    nxt, q = su_margins(U, delta)
    used_arr = delta if used is None else np.asarray(used, float)
    rng = np.random.default_rng(seed)
    boot = np.empty((N_BOOT, U.shape[1]))
    for b in range(N_BOOT):
        pick = rng.choice(len(names), size=len(names), replace=True)
        Ub = np.concatenate([per_u[names[i]] for i in pick])
        boot[b] = [conformal_quantile(Ub[:, i]) for i in range(U.shape[1])]
    S = list(stats.values())
    out = dict(variant=variant, controller=ctrl, kind=controllers(variant)[ctrl], round=r, k_su=k_su,
               delta_settled_K=delta.tolist(), delta_su_used_K=(None if used is None else list(used)),
               quantile_unclipped_K=q.tolist(), delta_su_next_K=nxt.tolist(),
               change_K=float(np.max(np.abs(nxt - used_arr))) if r > 0 else None,
               bootstrap90_quantile_K=[np.percentile(boot, 5, axis=0).tolist(), np.percentile(boot, 95, axis=0).tolist()],
               coverage_of_used_per_step=(U <= used_arr[None, :]).mean(axis=0).tolist(),
               coverage_of_settled_per_step=(U <= delta[None, :]).mean(axis=0).tolist(),
               mean_underprediction_K=U.mean(axis=0).tolist(), n=int(len(U)), n_runs=len(names),
               startup=dict(n_steps_over_800=int(sum(s["n_over_800"] for s in S)),
                            runs_over_800=int(sum(s["n_over_800"] > 0 for s in S)),
                            max_T_K=float(max(s["max_T"] for s in S)),
                            pct_under_760=float(100.0 * sum(s["n_under_760"] for s in S) / (k_su * len(S))),
                            mean_P_W=float(np.mean([s["mean_P"] for s in S]))),
               rollout_step1_vs_plant_max_abs_K=check)
    if r > 0:
        conv = out["change_K"] <= TOL_K
        last = r >= MAX_ROUNDS - 1
        out.update(converged=bool(conv), final=bool(conv or last))
    else:
        out.update(converged=False, final=False)
    return out


def deployed_from(rounds: List[dict]) -> dict:
    last = rounds[-1]
    if last["converged"]:
        d = last["delta_su_next_K"]
    else:
        d = [max(a, b) for a, b in zip(last["delta_su_used_K"], last["delta_su_next_K"])]
    return dict(variant=last["variant"], controller=last["controller"], k_su=last["k_su"],
                delta_settled_K=last["delta_settled_K"], delta_su_K=[float(x) for x in d],
                rounds_run=len(rounds), converged=bool(last["converged"]),
                history=[x["delta_su_used_K"] for x in rounds] + [last["delta_su_next_K"]],
                rule=("start-up margins (lmpc/startup.py): conformal 95 % quantile of the start-up residuals k < 10 on "
                      f"{N_SU} corner-rich polylines (seed {SU_SEED}), at least the settled margin; rounds until <= 2 K"))
