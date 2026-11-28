"""Lock-step closed loops on one batched plant (v4 option O7, 21 Nov 2026).

Why: in the O6 GPU run the batch-1 plants of 8 parallel closed loops took 100-185 ms per step each
(the GPU was saturated at about 20 ms per run-step), while the batched plant of the data generation
(gate G3) reached about 5 ms per run-step. Here B jobs with the same number of steps advance together:
at every step each controller decides on its own run (sequentially, on the CPU), the FDM rollouts of
all plans (coverage and calibration residuals) are one batched rollout, and the applied powers are one
batched plant step.

Equivalence: the runs of a batch are independent (the solver has no coupling between batch members;
every operation is per member), the measurement, the controller calls, the rollout and the logs are
those of lmpc/mpc/closed_loop.py run_closed_loop, and the job set-up and metrics are the same functions
(lmpc/mpc/jobs.py prepare_job, finish_job). Test P36 compares the logs with run_closed_loop; the O7 chain
repeats that comparison on the GPU with the production solver before the runs (scripts/o7_models.py
check-runner). Timing fields: plant_s and rollout_s are the times of the batched operations (shared by
the B runs of a batch); ctrl_s is the run's own controller time.

Jobs are grouped by n_sim and cut into batches of at most `batch` in a fixed order computed from the full
job list, so the shards of a gate partition the batches deterministically; finished runs are skipped.
"""
from __future__ import annotations

import time
import traceback
from collections import defaultdict
from typing import Callable, List, Sequence

import numpy as np

from ..common import ROOT, write_json
from .jobs import PATH_STEPS_EXTRA, finish_job, prepare_job
from .margins import fmt
from .plant import Plant, path_rows, trunk_temps


def run_closed_loop_batch(ctrls: Sequence[Callable], plant, coords: Sequence[np.ndarray], n_sim: int, Nh: int,
                          T0: float, dt: float, p_init: Sequence[float], rollout: Sequence[bool]) -> List[dict]:
    B = len(ctrls)
    if plant.solver.B != B:
        raise ValueError("plant batch size must equal the number of controllers")
    logs = [{"P": [], "T_pred1": [], "truth": [], "tmax_k": [], "y": [], "rows": [], "plant_s": [], "ctrl_s": []}
            for _ in range(B)]
    extra = [dict() for _ in range(B)]
    for b in range(B):
        if rollout[b]:
            logs[b].update(T_roll=[], rollout_s=[])
    any_roll = any(rollout)
    p_prev = [float(v) for v in p_init]
    t_wall = time.time()
    s = plant.solver
    for k in range(n_sim):
        F = plant.fields()
        P = np.empty(B)
        plans = np.empty((B, Nh))
        for b in range(B):
            field = F[b]
            tmax_k = float(field.max()) if k > 0 else T0
            rows = path_rows(coords[b], k, Nh, dt)
            y_k = trunk_temps(field, tmax_k, coords[b], k, Nh, plant.x_pix, plant.y_pix)
            t0 = time.perf_counter()
            dec = ctrls[b](k, y_k, rows, p_prev[b])
            logs[b]["ctrl_s"].append(time.perf_counter() - t0)
            P[b] = float(dec["P"])
            plan = np.asarray(dec.get("P_plan", np.full(Nh, P[b])), dtype=float).reshape(-1)
            plans[b] = plan[:Nh] if len(plan) >= Nh else np.concatenate([plan, np.full(Nh - len(plan), plan[-1])])
            for key, v in (("P", P[b]), ("T_pred1", float(dec["T_pred1"])), ("tmax_k", tmax_k), ("y", y_k), ("rows", rows)):
                logs[b][key].append(v)
            for key, v in dec.items():
                if key in ("P", "T_pred1"):
                    continue
                extra[b].setdefault(key, []).append(v)
        if any_roll:
            t2 = time.perf_counter()
            T, n = s.state()
            roll = np.empty((B, Nh))
            for i in range(Nh):
                s.step(plans[:, i])
                roll[:, i] = s.tmax().cpu().numpy()
            s.set_state(T, n)
            dt_roll = time.perf_counter() - t2
            for b in range(B):
                if rollout[b]:
                    logs[b]["T_roll"].append(roll[b].copy())
                    logs[b]["rollout_s"].append(dt_roll)
        t1 = time.perf_counter()
        tm = plant.step(P)
        dt_plant = time.perf_counter() - t1
        for b in range(B):
            logs[b]["truth"].append(float(tm[b]))
            logs[b]["plant_s"].append(dt_plant)
            p_prev[b] = float(P[b])
    wall = time.time() - t_wall
    out = []
    for b in range(B):
        o = {k: np.asarray(v) for k, v in logs[b].items()}
        for key, v in extra[b].items():
            try:
                o[key] = np.asarray(v)
            except Exception:
                o[key] = np.asarray(v, dtype=object)
        o["wall_s"] = wall
        out.append(o)
    return out


def _key(j):
    return str(j.get("controller") or j.get("policy") or "")


def make_batches(jobs: Sequence[dict], batch: int) -> List[List[dict]]:
    """Deterministic batches: jobs grouped by n_sim (in order of first appearance); inside a group the
    controllers are interleaved round-robin (so slow and fast controllers share batches and the batches take
    similar times), then cut into chunks of `batch`."""
    groups = defaultdict(list)
    order = []
    for j in jobs:
        n = int(j.get("n_sim", 320))
        if n not in groups:
            order.append(n)
        groups[n].append(j)
    out = []
    for n in order:
        by, keys = defaultdict(list), []
        for j in groups[n]:
            if _key(j) not in by:
                keys.append(_key(j))
            by[_key(j)].append(j)
        g, i = [], 0
        while len(g) < len(groups[n]):
            for k in keys:
                if i < len(by[k]):
                    g.append(by[k][i])
            i += 1
        out += [g[i:i + batch] for i in range(0, len(g), batch)]
    return out


class BatchPlants:
    """One plant per batch size and process, reset for every batch (keeps compiled kernels)."""

    def __init__(self, device, compile_rhs):
        from ..solver import SolverConfig
        self.device, self.compile = device, compile_rhs
        self.cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
        self.plants = {}

    def get(self, specs, n_steps):
        B = len(specs)
        if B not in self.plants:
            self.plants[B] = Plant(self.cfg, list(specs), n_steps, device=self.device, compile_rhs=self.compile)
        else:
            self.plants[B].reset(list(specs), n_steps)
        return self.plants[B]


def run_batch(batch_jobs: Sequence[dict], gate: str, plants: BatchPlants, policy_device="cpu") -> List[dict]:
    t0 = time.time()
    cfg = plants.cfg
    ctxs, ok_jobs = [], []
    for j in batch_jobs:
        if j.get("kind", "mpc") == "oracle":
            raise ValueError("the FDM oracle cannot run in a lock-step batch")
        try:
            ctxs.append(prepare_job(j, cfg, plants.device, plants.compile, policy_device=policy_device))
            ok_jobs.append(j)
        except Exception as exc:
            write_json(ROOT / "results" / gate / "runs" / f"{j['id']}.failed.json",
                       dict(job=j, error=repr(exc), trace=traceback.format_exc()))
            print(f"  {j['id']}: FAILED in set-up {exc!r}", flush=True)
    if not ok_jobs:
        return []
    n_sim = int(ok_jobs[0].get("n_sim", 320))
    Nh = ctxs[0]["Nh"]
    if any(int(j.get("n_sim", 320)) != n_sim for j in ok_jobs) or any(c["Nh"] != Nh for c in ctxs):
        raise ValueError("a lock-step batch needs one n_sim and one horizon")
    plant = plants.get([j["path"] for j in ok_jobs], n_sim + PATH_STEPS_EXTRA)
    try:
        logs = run_closed_loop_batch([c["ctrl"] for c in ctxs], plant, [c["coords"] for c in ctxs], n_sim, Nh, cfg.T0,
                                     cfg.dt_control, [c["mcfg"].P_init for c in ctxs],
                                     [bool(j.get("rollout", False)) for j in ok_jobs])
    except Exception as exc:
        for j in ok_jobs:
            write_json(ROOT / "results" / gate / "runs" / f"{j['id']}.failed.json",
                       dict(job=j, error=repr(exc), trace=traceback.format_exc(), batch=[x["id"] for x in ok_jobs]))
        print(f"  batch {[x['id'] for x in ok_jobs]}: FAILED {exc!r}", flush=True)
        return []
    out = []
    for j, c, log in zip(ok_jobs, ctxs, logs):
        r = finish_job(j, gate, c, log, cfg, plants.device, plants.compile, t0,
                       extra_provenance=dict(runner="lock-step batch (lmpc/mpc/batch_runner.py)", batch_size=len(ok_jobs)))
        out.append(r)
        cm, t = r["metrics"]["constraint"], r["metrics"]["timing"]
        print(f"  {j['id']} (delta {fmt(r['delta_K'])}): max T {cm['max_tmax_K']:.1f} K, n>800 {cm['n_steps_over_upper']}, "
              f"<760 {cm['pct_under_lower']:.1f} %, solve {t['mean_solve_ms']:.1f} ms", flush=True)
    print(f"  batch of {len(ok_jobs)} ({n_sim} steps) in {time.time() - t0:.0f} s", flush=True)
    return out


def run_jobs_batched(jobs, gate, shard_idx, nshards, device, compile_rhs, batch=8, policy_device="cpu"):
    batches = make_batches(jobs, batch)
    mine = [b for i, b in enumerate(batches) if i % nshards == shard_idx]
    plants = BatchPlants(device, compile_rhs)
    n_jobs = sum(len(b) for b in mine)
    print(f"[shard {shard_idx}/{nshards}] {len(mine)} batches ({n_jobs} of {len(jobs)} jobs, batch <= {batch})", flush=True)
    done = 0
    for b in mine:
        todo = [j for j in b if not (ROOT / "results" / gate / "runs" / f"{j['id']}.json").exists()]
        done += len(b) - len(todo)
        if todo:
            run_batch(todo, gate, plants, policy_device=policy_device)
    print(f"[shard {shard_idx}] finished ({done} were done before)", flush=True)
