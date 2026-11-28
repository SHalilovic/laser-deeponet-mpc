"""Closed-loop jobs (gates G6-G9): one function runs a job of any kind and writes
    results/<gate>/runs/<id>.json   metrics, job, provenance
    runs/<gate>/<id>.npz            per-step log (applied power, truth, predictions, plans,
                                    solver status, iterations, solve time, cost terms, y_k, rows)
Job keys: id, kind ("mpc" | "policy" | "oracle" | "ens_policy" (O5) | "o7_policy" (O7) | "o8_policy" (O8)), model (surrogate folder name), path (spec),
path_name, delta (number, list of per-step values, or a spec of lmpc/mpc/margins.py:
"cal", "cal0", "cal0x<f>", "ol0"), n_sim, optional rollout (FDM rollout of every plan for the
per-step coverage, lmpc/mpc/closed_loop.py), mpc (MPCConfig overrides), policy (policy
folder), meta.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

from ..common import ROOT, provenance, read_json, write_json
from ..eval.cl_metrics import closed_loop_metrics, horizon_coverage
from ..models.registry import model_dir
from ..models.store import Surrogate
from ..solver import SolverConfig
from .closed_loop import (explore_controller, exploration_noise, learned_margin_controller, mpc_controller,
                          run_closed_loop, startup_mpc_controller)
from .controller import MPCConfig, SurrogateMPC
from .margins import DELTA_FILE, fmt, resolve_delta          # noqa: F401  (re-exported)
from .plant import Plant, path_coords

PATH_STEPS_EXTRA = 12      # path positions beyond n_sim (plan rollouts at the last steps, Nh <= 10)


class PlantCache:
    """One batch-1 plant per process, reset for every job (keeps a compiled kernel)."""

    def __init__(self, device, compile_rhs):
        self.device, self.compile = device, compile_rhs
        self.cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
        self.plant = None

    def get(self, path_spec, n_steps):
        if self.plant is None:
            self.plant = Plant(self.cfg, path_spec, n_steps, device=self.device, compile_rhs=self.compile)
        else:
            self.plant.reset(path_spec, n_steps)
        return self.plant


def run_job(job: dict, gate: str, plants: PlantCache, policy_device="cpu", verbose_every=0) -> dict:
    t0 = time.time()
    n_sim = int(job.get("n_sim", 320))
    plant = plants.get(job["path"], n_sim + PATH_STEPS_EXTRA)
    ctx = prepare_job(job, plants.cfg, plants.device, plants.compile, policy_device=policy_device, plant=plant)
    log = run_closed_loop(ctx["ctrl"], plant, ctx["coords"], n_sim, ctx["Nh"], plants.cfg.T0, plants.cfg.dt_control,
                          p_init=ctx["mcfg"].P_init, verbose_every=verbose_every, rollout=bool(job.get("rollout", False)))
    return finish_job(job, gate, ctx, log, plants.cfg, plants.device, plants.compile, t0)


def prepare_job(job: dict, cfg, device, compile_rhs, policy_device="cpu", plant=None) -> dict:
    """Controller and settings of a job (shared by run_job and the lock-step runner lmpc/mpc/batch_runner.py).
    plant: the job's plant (only the FDM oracle needs it)."""
    n_sim = int(job.get("n_sim", 320))
    kind = job.get("kind", "mpc")
    info = {}
    sd_scale = None
    learned = None
    coords = None
    if kind == "mpc":
        if job.get("ensemble"):                                   # v4 option O2 (O7: TiDE or MSD-H members)
            from ..models.ensemble import EnsembleSurrogate
            sur = EnsembleSurrogate.from_names(job["ensemble"])
        else:
            from ..models.loader import load_surrogate               # Surrogate, or TiDEHist (option O7)
            sur = load_surrogate(job["model"], device="cpu")
        su = None
        if str(job.get("option", "")).startswith("O8"):            # v4 option O8: settled O7 margins + start-up margins
            from ..startup import resolve as resolve_startup
            delta, su = resolve_startup(job)
        elif job.get("option"):                                   # v4 options: margins of the option
            from ..options import resolve_margins
            delta, sd_scale = resolve_margins(job)
            delta = resolve_delta(delta, job["model"])
        else:
            delta = resolve_delta(job.get("delta", 0.0), job["model"])
        mover = dict(job.get("mpc", {}))
        if sd_scale is not None:
            mover["sd_scale"] = [float(v) for v in sd_scale]
        mcfg = MPCConfig(delta=delta, **mover)
        if job.get("learned") is not None:                        # v4 option O4: learned margins
            from ..options import resolve_learned
            from .learned_margin import LearnedMargin, margin_folder
            variant, c = resolve_learned(job)
            lm = LearnedMargin(margin_folder(ROOT, variant), c=c)
            learned = dict(variant=variant, c=c, floor_K=lm.floor.tolist())
            coords = path_coords(job["path"], n_sim, sur.Nh, cfg.dt_control, cfg.sigma)
            ctrl = learned_margin_controller(SurrogateMPC(sur, mcfg), lm, coords)
        elif su is not None:                                      # v4 option O8: start-up margins at k < K_SU
            from ..startup import K_SU
            ctrl = startup_mpc_controller(SurrogateMPC(sur, mcfg), su, K_SU)
            info.update(startup_K=list(su), k_su=K_SU)
        else:
            ctrl = mpc_controller(SurrogateMPC(sur, mcfg), bias_gain=mcfg.bias_gain)
        from ..models.history import history_wrap, needs_history
        if needs_history(sur):                                    # v4 option O7: extended trunk from the past
            ctrl = history_wrap(ctrl, T0=cfg.T0)
        if job.get("explore"):                                    # v4 option O3 data generation
            ex = dict(job["explore"])
            ctrl = explore_controller(ctrl, exploration_noise(n_sim + 1, seed=ex.pop("seed"), **ex), P_max=mcfg.P_max)
        Nh = sur.Nh
    elif kind == "oracle":
        from .oracle import OracleMPC
        delta = 0.0
        mcfg = MPCConfig(delta=0.0, **job.get("mpc", {}))
        Nh = int(job.get("Nh", 5))
        if plant is None:
            raise ValueError("the oracle needs its own plant (run_job)")
        orc = OracleMPC(cfg, job["path"], n_sim, Nh=Nh, device=device, cfg=mcfg, compile_rhs=compile_rhs)
        ctrl = orc.controller(plant)
    elif kind == "policy":
        from ..policy.store import load_policy, policy_controller
        pol = load_policy(job["policy"], device=policy_device)
        sur = pol["sur"]
        delta = resolve_delta(job.get("delta", "cal0"), pol["meta"]["surrogate"])
        mcfg = MPCConfig(delta=delta)
        ctrl = policy_controller(pol, delta, use_filter=job.get("filter", True), device=policy_device)
        Nh = sur.Nh
        info["policy"] = job["policy"]
    elif kind == "ens_policy":                                    # v4 option O5: policy on the O2 ensemble
        from ..policy.o5 import ens_policy_controller, load_ens_policy, o2_margins
        pol = load_ens_policy(job["policy"], device=policy_device)
        sur = pol["sur"]
        if job.get("delta") != "o2ens":
            raise ValueError("O5 policy jobs use the O2 'ens' margins (delta = 'o2ens')")
        delta = o2_margins()
        mcfg = MPCConfig(delta=delta)
        ctrl = ens_policy_controller(pol, delta, use_filter=job.get("filter", True), device=policy_device)
        Nh = sur.Nh
        info.update(policy=job["policy"], filter=("grid" if job.get("filter", True) else None),
                    members=pol["meta"]["members"])
    elif kind == "o7_policy":                                    # v4 option O7: policy on a history-aware ensemble
        from ..policy import o7 as O7
        pol = O7.load_policy(job["policy"], device=policy_device)
        sur = pol["sur"]
        if job.get("delta") != "o7ens" or pol["meta"]["variant"] != job["variant"]:
            raise ValueError("O7 policy jobs use the margins of their variant's ensemble MPC (delta = 'o7ens')")
        delta = O7.margins(job["variant"])
        if [float(v) for v in pol["meta"]["delta_K"]] != delta:
            raise ValueError("policy trained with other margins than the deployed ensemble margins")
        mcfg = MPCConfig(delta=delta)
        ctrl = O7.policy_controller(pol, delta, use_filter=job.get("filter", True), device=policy_device, T0=cfg.T0)
        Nh = sur.Nh
        info.update(policy=job["policy"], variant=job["variant"], filter=("grid" if job.get("filter", True) else None),
                    members=pol["meta"]["members"])
    elif kind == "o8_policy":                                    # v4 option O8: O7 policy with start-up margins
        from ..policy import o8 as O8
        from ..startup import K_SU, resolve as resolve_startup
        delta, su = resolve_startup(job)
        pol = O8.load_policy(job["policy"], job["variant"], delta, device=policy_device)
        sur = pol["sur"]
        mcfg = MPCConfig(delta=delta)
        ctrl = O8.startup_policy_controller(pol, delta, su, K_SU, use_filter=job.get("filter", True),
                                            device=policy_device, T0=cfg.T0)
        Nh = sur.Nh
        info.update(policy=job["policy"], variant=job["variant"], filter=("grid" if job.get("filter", True) else None),
                    members=pol["meta"]["members"])
        if su is not None:
            info.update(startup_K=list(su), k_su=K_SU)
    else:
        raise ValueError(kind)
    if coords is None:
        coords = path_coords(job["path"], n_sim, Nh, cfg.dt_control, cfg.sigma)
    return dict(ctrl=ctrl, coords=coords, Nh=Nh, mcfg=mcfg, delta=delta, sd_scale=sd_scale, learned=learned,
                info=info, kind=kind, startup=info.get("startup_K"),
                o8=(kind == "o8_policy" or str(job.get("option", "")).startswith("O8")))


def finish_job(job: dict, gate: str, ctx: dict, log: dict, cfg, device, compile_rhs, t0: float,
               extra_provenance: dict = None) -> dict:
    """Metrics of a finished closed loop; writes results/<gate>/runs/<id>.json and runs/<gate>/<id>.npz."""
    mcfg, delta, sd_scale, learned, info, kind = (ctx[k] for k in ("mcfg", "delta", "sd_scale", "learned", "info", "kind"))
    coords = ctx["coords"]
    rollout = bool(job.get("rollout", False))
    per_time = sd_scale is not None or learned is not None or ctx.get("startup") is not None   # step-dependent margins
    settle = 10 if len(log["truth"]) > 10 else 0                 # O8 start-up runs (10 steps): all steps
    m = closed_loop_metrics(log["truth"], log["T_pred1"], log["P"], dt=cfg.dt_control, settle=settle,
                            T_lower=mcfg.T_lower, T_upper=mcfg.T_upper, delta=delta,
                            solve_s=log.get("solve_s", log["ctrl_s"]), iters=log.get("iters"),
                            success=log.get("success"), fallback=log.get("fallback"), coords=coords,
                            P_max=mcfg.P_max, slack_max=mcfg.slack_max, w_P=mcfg.w_P, w_dP=mcfg.w_dP,
                            w_eps=mcfg.w_eps, p_init=mcfg.P_init,
                            margin1=(log["margin"][:, 0] if per_time else None))
    m["timing"].update(mean_ctrl_ms=float(1e3 * np.mean(log["ctrl_s"])), mean_plant_step_ms=float(1e3 * np.mean(log["plant_s"])),
                       wall_s=float(time.time() - t0))
    if rollout:
        m["horizon"] = horizon_coverage(log["T_roll"], log["T_pred"], log["margin"] if per_time else delta,
                                        settle=settle)
        m["horizon"]["rollout_step1_vs_plant_max_abs_K"] = float(np.max(np.abs(log["T_roll"][:, 0] - log["truth"])))
        m["timing"]["mean_rollout_ms"] = float(1e3 * np.mean(log["rollout_s"]))
    if "bias" in log:
        b = np.asarray(log["bias"], dtype=float)
        m["bias"] = dict(mean_K=float(b[settle:].mean()), min_K=float(b.min()), max_K=float(b.max()))
    if "margin" in log and sd_scale is not None:
        mg = np.asarray(log["margin"], dtype=float)[10:]
        m["normalized_margin"] = dict(median_K=np.median(mg, axis=0).tolist(), p90_K=np.percentile(mg, 90, axis=0).tolist(),
                                      max_K=mg.max(axis=0).tolist())
    if ctx.get("o8"):                                             # option O8: start-up and all-step metrics
        from ..startup import K_SU
        m["startup"] = startup_metrics(log["truth"], log["T_pred1"], log["P"], K_SU, mcfg.T_lower, mcfg.T_upper)
    if kind in ("ens_policy", "o7_policy", "o8_policy"):
        lam = np.asarray(log["lam"], dtype=float)
        dec = 1e6 * np.asarray(log["decide_s"], dtype=float)
        m["policy"] = dict(filter_active_share=float(np.mean(lam[settle:] < 1.0)), mean_lambda=float(lam[settle:].mean()),
                           decide_us_median_float64_python=float(np.median(dec)))
    if learned is not None:
        mg = np.asarray(log["margin"], dtype=float)[10:]
        fl = np.asarray(learned["floor_K"])
        m["learned_margin"] = dict(median_K=np.median(mg, axis=0).tolist(), mean_K=mg.mean(axis=0).tolist(),
                                   p90_K=np.percentile(mg, 90, axis=0).tolist(), max_K=mg.max(axis=0).tolist(),
                                   frac_above_floor=(mg > fl[None, :] + 1e-12).mean(axis=0).tolist(),
                                   min_reentry_mm=float(np.min(log["reentry_mm"])))
    res = dict(job=job, delta_K=delta, sd_scale=sd_scale, learned=learned, metrics=m, mpc=mcfg.__dict__, info=info,
               provenance=provenance(solver_config_hash=cfg.hash(), device=device, compiled=compile_rhs,
                                     **(extra_provenance or {})))
    write_json(ROOT / "results" / gate / "runs" / f"{job['id']}.json", res)
    arrays = {k: v for k, v in log.items() if isinstance(v, np.ndarray) and v.dtype != object}
    if "status" in log:
        arrays["status"] = np.asarray([str(s) for s in log["status"]])
    out = ROOT / "runs" / gate / f"{job['id']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, coords=coords, **arrays)
    return res


def startup_metrics(truth, T_pred1, P, k_su: int, T_lower=760.0, T_upper=800.0) -> dict:
    """Constraint metrics of the start-up steps k < k_su and of all steps (option O8); the settled steps are in
    closed_loop_metrics."""
    t = np.asarray(truth, dtype=float)
    e = t - np.asarray(T_pred1, dtype=float)
    out = {}
    for tag, sl in (("startup", slice(0, k_su)), ("all", slice(0, len(t)))):
        x = t[sl]
        out[tag] = dict(n_steps_over_upper=int((x > T_upper).sum()), max_tmax_K=float(x.max()),
                        pct_under_lower=float(100.0 * (x < T_lower).mean()),
                        pct_in_window=float(100.0 * ((x >= T_lower) & (x <= T_upper)).mean()),
                        max_overshoot_K=float(max(0.0, x.max() - T_upper)), rms_err1_K=float(np.sqrt(np.mean(e[sl] ** 2))),
                        max_underprediction1_K=float(e[sl].max()), mean_power_W=float(np.asarray(P, float)[sl].mean()))
    out["k_su"] = int(k_su)
    return out


def run_jobs(jobs, gate, shard_idx, nshards, device, compile_rhs, verbose_every=0, policy_device="cpu"):
    from ..common import shard
    mine = shard(jobs, shard_idx, nshards)
    plants = PlantCache(device, compile_rhs)
    done = 0
    print(f"[shard {shard_idx}/{nshards}] {len(mine)} of {len(jobs)} jobs", flush=True)
    for job in mine:
        out = ROOT / "results" / gate / "runs" / f"{job['id']}.json"
        if out.exists():
            done += 1
            continue
        try:
            r = run_job(job, gate, plants, policy_device=policy_device, verbose_every=verbose_every)
            c, t = r["metrics"]["constraint"], r["metrics"]["timing"]
            print(f"  {job['id']} (delta {fmt(r['delta_K'])}): max T {c['max_tmax_K']:.1f} K, n>800 {c['n_steps_over_upper']}, "
                  f"<760 {c['pct_under_lower']:.1f} %, solve {t['mean_solve_ms']:.1f} ms, "
                  f"plant {t['mean_plant_step_ms']:.1f} ms, {t['wall_s']:.0f} s", flush=True)
        except Exception as exc:
            fail = ROOT / "results" / gate / "runs" / f"{job['id']}.failed.json"
            write_json(fail, dict(job=job, error=repr(exc), trace=traceback.format_exc()))
            print(f"  {job['id']}: FAILED {exc!r}", flush=True)
    print(f"[shard {shard_idx}] finished ({done} were done before)", flush=True)
