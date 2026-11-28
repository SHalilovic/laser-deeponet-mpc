"""Closed-loop calibration of the margins of an option's controllers (v4 options O1-O3).

The rule is the v3 rule of lmpc/mpc/calibrate.py (same 8 calibration scans, 320 steps,
settled steps k >= 10, conformal 95 % quantile per horizon step, clipped at 0, rounds until
every margin changes by at most 2 K, at most 3 rounds, non-convergence rule, scan-level
bootstrap, Bonferroni variant), applied to each controller of the option:
  constant margins   u_i = T_FDM(k+i | plan_k) - T_hat(k+i | k)   (T_hat as used in the
                     constraints, i.e. including the O1 shift d_k), delta_i = q95(u_i)
  normalized margins z_i = u_i / sqrt(s_i^2 + floor^2) (s_i = ensemble spread of the plan),
                     c_i = q95(z_i); converged when max_i |c_i - c_i,prev| * median_i(sqrt(s^2 + floor^2))
                     <= 2 K (the same 2 K at the typical spread)
  learned margins     (O4) m_i(x) = max(floor_i, max(0, q_i(x) + c_i)) (lmpc/mpc/learned_margin.py);
                     scores u_i - q_i(x) on the conformal scans CONF_SCANS only (the networks were
                     trained on the other 5 scans), c_i = q95 of the scores (not clipped; the margin
                     is clipped at 0 and floored); round 0 uses c0 from the existing logs (meta.json
                     of the networks); converged when max_i |c_i - c_i,prev| <= 2 K
Round 0 runs every controller without margin (learned mode: with c0). A controller with
round0_from = other uses the round-0 runs of 'other' (same controller without margin: identical NLP).
Files: results/<O>C/calibration/round<r>.json, results/<O>C/delta.json, summary.csv;
runs/<O>C/<id>.npz.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..common import ROOT, read_json
from ..options import OPTIONS, controller_job, gates
from . import calibrate as C
from . import learned_margin as LM

SD_FLOOR = 1.0


def cal_dir(opt):
    return ROOT / "results" / gates(opt)["cal"] / "calibration"


def round_file(opt, r):
    return cal_dir(opt) / f"round{r}.json"


def job_id(r, ctrl, path):
    return f"CAL_r{r}__{ctrl}__{path}"


def controllers(opt) -> Dict[str, dict]:
    return OPTIONS[opt]["controllers"]


def scans(opt, ctrl) -> Dict[str, dict]:
    """Calibration scans of a controller: the 8 v3 scans; the 3 conformal scans in learned mode."""
    if controllers(opt)[ctrl]["mode"] == "learned":
        return {p: C.CAL_PATHS[p] for p in LM.CONF_SCANS}
    return dict(C.CAL_PATHS)


def learned_c0(opt, ctrl):
    meta = read_json(LM.margin_folder(ROOT, controllers(opt)[ctrl]["margin"]) / "meta.json")
    return [float(v) for v in meta["c0"]]


def margins_for_round(opt, r) -> Dict[str, dict]:
    """{controller: dict(delta=..., sd_scale=..., learned=...)} used in round r."""
    out = {}
    prev = read_json(round_file(opt, r - 1))["models"] if r > 0 else None
    for name, spec in controllers(opt).items():
        if spec["mode"] == "learned":
            out[name] = dict(delta=0.0, sd_scale=None,
                             learned=learned_c0(opt, name) if r == 0 else [float(v) for v in prev[name]["c_next"]])
        elif r == 0:
            out[name] = dict(delta=0.0, sd_scale=None)
        elif spec["mode"] == "constant":
            out[name] = dict(delta=[float(v) for v in prev[name]["delta_next_K"]], sd_scale=None)
        else:
            out[name] = dict(delta=0.0, sd_scale=[float(v) for v in prev[name]["c_next"]])
    return out


def source_id(opt, r, ctrl, path):
    """Run that holds the residuals of (round, controller, scan)."""
    spec = controllers(opt)[ctrl]
    if r == 0 and spec.get("round0_from"):
        return job_id(0, spec["round0_from"], path)
    return job_id(r, ctrl, path)


def cal_jobs(opt, r) -> List[dict]:
    m = margins_for_round(opt, r)
    jobs = []
    for name, spec in controllers(opt).items():
        if r == 0 and spec.get("round0_from"):
            continue
        for p, ps in scans(opt, name).items():
            j = controller_job(opt, name, id=job_id(r, name, p), path=ps, path_name=p, delta=m[name]["delta"],
                               n_sim=C.N_SIM, rollout=True, block="calibration", round=r)
            if m[name]["sd_scale"] is not None:
                j["sd_scale"] = m[name]["sd_scale"]
            if m[name].get("learned") is not None:
                j["learned"] = m[name]["learned"]
            jobs.append(j)
    return jobs


def next_round(opt):
    r = 0
    while round_file(opt, r).exists():
        if read_json(round_file(opt, r)).get("final"):
            return "done"
        r += 1
    return r


def load(opt, r, ctrl, settle=C.SETTLE):
    """Per scan: u (n, Nh), s (n, Nh) spread, plus the rollout check and run metrics."""
    gate = gates(opt)["cal"]
    per_u, per_s, check, runs = {}, {}, 0.0, {}
    learned = controllers(opt)[ctrl]["mode"] == "learned"
    for p in scans(opt, ctrl):
        jid = source_id(opt, r, ctrl, p)
        f = ROOT / "runs" / gate / f"{jid}.npz"
        j = ROOT / "results" / gate / "runs" / f"{jid}.json"
        if not f.exists() or not j.exists():
            raise FileNotFoundError(f"calibration run {jid} is missing")
        with np.load(f) as d:
            per_u[p] = (d["T_roll"] - d["T_pred"])[settle:]
            if learned:                       # per_s holds the networks' quantile q(x) and per_s[p + "|m"] the margin
                per_s[p] = d["qhat"][settle:]
                per_s[p + "|m"] = d["margin"][settle:]
            else:
                per_s[p] = np.sqrt(d["T_sd"][settle:] ** 2 + SD_FLOOR ** 2) if "T_sd" in d.files else np.ones_like(per_u[p])
            check = max(check, float(np.max(np.abs(d["T_roll"][:, 0] - d["truth"]))))
        res = read_json(j)
        m = res["metrics"]
        runs[p] = dict(run=jid, delta_K=res["delta_K"], sd_scale=res.get("sd_scale"),
                       learned_c=(res.get("learned") or {}).get("c"),
                       max_T=m["constraint"]["max_tmax_K"], n_over_800=m["constraint"]["n_steps_over_upper"],
                       pct_under_760=m["constraint"]["pct_under_lower"], mean_P=m["control_effort"]["mean_power_W"],
                       n_not_converged=m["timing"].get("n_not_converged", 0))
    return per_u, per_s, check, runs


def summarize(opt, r, ctrl, settle=C.SETTLE) -> dict:
    spec = controllers(opt)[ctrl]
    per_u, per_s, check, runs = load(opt, r, ctrl, settle)
    used = margins_for_round(opt, r)[ctrl]
    if spec["mode"] == "constant":
        s = C.summarize_model(per_u, used["delta"])
    elif spec["mode"] == "learned":
        s = summarize_learned(opt, ctrl, per_u, per_s, used["learned"])
    else:
        per_z = {p: per_u[p] / per_s[p] for p in per_u}
        s0 = C.summarize_model(per_z, 0.0 if used["sd_scale"] is None else used["sd_scale"])
        S = np.concatenate(list(per_s.values()))
        med = np.median(S, axis=0)
        cu = np.asarray(s0["delta_used_K"]); cn = np.asarray(s0["delta_next_K"])
        U = np.concatenate(list(per_u.values()))
        s = dict(c_used=cu.tolist(), c_next=cn.tolist(), quantile_unclipped=s0["quantile_unclipped_K"],
                 change_K=float(np.max(np.abs(cn - cu) * med)), median_spread_K=med.tolist(),
                 bootstrap90_c=s0["bootstrap90_K"], c_bonferroni=s0["delta_bonferroni_K"], q_bonferroni=s0["q_bonferroni"],
                 joint_coverage_of_c_next=float(np.mean((U <= cn[None, :] * S).all(axis=1))),
                 median_margin_next_K=np.median(cn[None, :] * S, axis=0).tolist(),
                 p90_margin_next_K=np.percentile(cn[None, :] * S, 90, axis=0).tolist(),
                 mean_underprediction_K=U.mean(axis=0).tolist(), n=int(len(U)), n_scans=len(per_u))
    s.update(rollout_step1_vs_plant_max_abs_K=check, closed_loop=runs, mode=spec["mode"])
    return s


def summarize_learned(opt, ctrl, per_u, per_s, c_used, seed=1) -> dict:
    """Conformal correction of the learned margins from the scores u_i - q_i(x) on the conformal scans."""
    names = list(per_u)
    U = np.concatenate([per_u[p] for p in names])
    Q = np.concatenate([per_s[p] for p in names])
    Mused = np.concatenate([per_s[p + "|m"] for p in names])
    Nh = U.shape[1]
    S = U - Q
    cn = np.array([C.conformal_quantile(S[:, i]) for i in range(Nh)])
    cu = np.asarray(c_used, dtype=float)
    meta = read_json(LM.margin_folder(ROOT, controllers(opt)[ctrl]["margin"]) / "meta.json")
    floor = np.asarray(meta["floor_K"], dtype=float)
    Mnext = np.maximum(floor[None, :], np.maximum(0.0, Q + cn[None, :]))
    rng = np.random.default_rng(seed)
    boot = np.empty((C.N_BOOT, Nh))
    for b in range(C.N_BOOT):
        pick = rng.choice(len(names), size=len(names), replace=True)
        Sb = np.concatenate([per_u[names[i]] - per_s[names[i]] for i in pick])
        boot[b] = [C.conformal_quantile(Sb[:, i]) for i in range(Nh)]
    return dict(c_used=cu.tolist(), c_next=cn.tolist(), change_K=float(np.max(np.abs(cn - cu))), floor_K=floor.tolist(),
                variant=meta["variant"], bootstrap90_c=[np.percentile(boot, 5, axis=0).tolist(),
                                                        np.percentile(boot, 95, axis=0).tolist()],
                coverage_used_per_step=(U <= Mused).mean(axis=0).tolist(),
                joint_coverage_used=float(np.mean((U <= Mused).all(axis=1))),
                coverage_next_per_step=(U <= Mnext).mean(axis=0).tolist(),
                joint_coverage_of_c_next=float(np.mean((U <= Mnext).all(axis=1))),
                mean_margin_next_K=Mnext.mean(axis=0).tolist(), median_margin_next_K=np.median(Mnext, axis=0).tolist(),
                frac_learned_above_floor=(np.maximum(0.0, Q + cn[None, :]) > floor[None, :]).mean(axis=0).tolist(),
                mean_underprediction_K=U.mean(axis=0).tolist(), n=int(len(U)), n_scans=len(names))


def deployed(last_round: dict, ctrl: str) -> dict:
    s = last_round["models"][ctrl]
    conv = last_round.get("converged") or last_round["round"] == 0
    if s["mode"] == "learned":
        c = s["c_next"] if conv else [max(a, b) for a, b in zip(s["c_used"], s["c_next"])]
        return dict(delta_K=[0.0] * len(c), c=[float(v) for v in c], floor_K=s["floor_K"], variant=s["variant"])
    if s["mode"] == "constant":
        d = s["delta_next_K"] if conv else [max(a, b) for a, b in zip(s["delta_used_K"], s["delta_next_K"])]
        return dict(delta_K=[float(v) for v in d])
    c = s["c_next"] if conv else [max(a, b) for a, b in zip(s["c_used"], s["c_next"])]
    return dict(delta_K=[0.0] * len(c), sd_scale=[float(v) for v in c])
