"""Generic closed loop: measurement -> controller -> plant step (Algorithm 1).

The controller is a callable ctrl(k, y_k, rows, p_prev) -> dict with at least
'P' (applied power) and 'T_pred1' (its one-step prediction of T_max(t_{k+1}));
other entries are logged per step. Used for the MPC, the learned policy and the
FDM-in-the-loop oracle, so that all of them are scored identically.

rollout=True (margin calibration of gate G5 and the coverage checks of G6/G7): at every
step the controller's whole plan P_plan is also simulated with the FDM from a copy of the
current plant state; the true T_max at t_{k+1}, ..., t_{k+Nh} is logged as T_roll (n, Nh)
and the plant is restored before the applied step. T_roll[k, 0] therefore equals truth[k]
(checked by the tests). The rollout time is logged separately and is not part of ctrl_s.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from .plant import path_rows, trunk_temps

LOG_KEYS_ARRAY = ("P_plan", "T_pred", "J_terms")


def plan_rollout(plant, plan) -> np.ndarray:
    """True T_max after each step of the plan, simulated from a copy of the plant state
    (batch-1 plant); the plant state is restored afterwards."""
    s = plant.solver
    T, n = s.state()
    out = np.empty(len(plan))
    for i, p in enumerate(np.asarray(plan, dtype=float)):
        s.step(np.atleast_1d(p))
        out[i] = float(s.tmax()[0])
    s.set_state(T, n)
    return out


def run_closed_loop(ctrl: Callable, plant, coords: np.ndarray, n_sim: int, Nh: int, T0: float,
                    dt: float, p_init: float = 12.0, verbose_every: int = 0, rollout: bool = False) -> dict:
    log = {"P": [], "T_pred1": [], "truth": [], "tmax_k": [], "y": [], "rows": [], "plant_s": [], "ctrl_s": []}
    if rollout:
        log.update(T_roll=[], rollout_s=[])
    extra = {}
    p_prev = p_init
    t_wall = time.time()
    for k in range(n_sim):
        field = plant.field()
        tmax_k = float(field.max()) if k > 0 else T0
        rows = path_rows(coords, k, Nh, dt)
        y_k = trunk_temps(field, tmax_k, coords, k, Nh, plant.x_pix, plant.y_pix)
        t0 = time.perf_counter()
        dec = ctrl(k, y_k, rows, p_prev)
        log["ctrl_s"].append(time.perf_counter() - t0)
        P = float(dec["P"])
        if rollout:
            t2 = time.perf_counter()
            log["T_roll"].append(plan_rollout(plant, dec["P_plan"]))
            log["rollout_s"].append(time.perf_counter() - t2)
        t1 = time.perf_counter()
        tm = float(plant.step(P)[0])
        log["plant_s"].append(time.perf_counter() - t1)
        for key, v in (("P", P), ("T_pred1", float(dec["T_pred1"])), ("truth", tm), ("tmax_k", tmax_k),
                       ("y", y_k), ("rows", rows)):
            log[key].append(v)
        for key, v in dec.items():
            if key in ("P", "T_pred1"):
                continue
            extra.setdefault(key, []).append(v)
        p_prev = P
        if verbose_every and (k + 1) % verbose_every == 0:
            print(f"    step {k + 1:4d}/{n_sim} P {P:6.2f} W  T_max {tm:7.1f} K  pred {dec['T_pred1']:7.1f} K",
                  flush=True)
    out = {k: np.asarray(v) for k, v in log.items()}
    for key, v in extra.items():
        try:
            out[key] = np.asarray(v)
        except Exception:
            out[key] = np.asarray(v, dtype=object)
    out["wall_s"] = time.time() - t_wall
    return out


def mpc_controller(mpc, bias_gain: float = 0.0) -> Callable:
    """Wrap a SurrogateMPC as a closed-loop controller.

    bias_gain a > 0 (option O1, offset-free MPC with an output-disturbance model): at step k
    the measured T_max(t_k) = y_k[0] is compared with the raw one-step prediction made at
    k - 1, and the disturbance estimate is updated as
        d_k = (1 - a) d_{k-1} + a (T_max(t_k) - T_hat_raw(k | k-1)),   d_0 = 0;
    all predictions of the plan are shifted by d_k (constraints and logs). a = 1 is the
    classical DMC correction; a < 1 is a first-order filter of the innovation.
    The logged T_pred / T_pred1 are the shifted predictions the constraints act on;
    T_pred_raw and bias are logged as well."""
    a = float(bias_gain)
    st = {"d": 0.0, "prev_raw": None}

    def ctrl(k, y_k, rows, p_prev):
        if a > 0.0 and st["prev_raw"] is not None:
            st["d"] = (1.0 - a) * st["d"] + a * (float(y_k[0]) - st["prev_raw"])
        r = mpc.solve(y_k, rows.reshape(-1), p_prev, shift=st["d"])
        st["prev_raw"] = float(r["T_pred_raw"][0])
        return dict(P=float(r["P_plan"][0]), T_pred1=float(r["T_pred"][0]), P_plan=r["P_plan"],
                    T_pred=r["T_pred"], T_pred_raw=r["T_pred_raw"], T_sd=r["T_sd"], bias=r["shift"],
                    margin=mpc.margin_profile(r["T_sd"]),
                    J=r["J"], J_terms=np.asarray(r["J_terms"]), status=r["status"],
                    success=r["success"], iters=r["iters"], solve_s=r["solve_s"], fallback=r["fallback"])
    return ctrl


def startup_mpc_controller(mpc, delta_su, k_su: int) -> Callable:
    """Wrap a SurrogateMPC with start-up margins (option O8, lmpc/startup.py): at the steps k < k_su the solve uses the
    upper bounds T_upper - delta_SU_i (the per-solve margin delta_SU_i - delta_i on top of the settled margins of
    mpc.cfg.delta), at k >= k_su the settled bounds T_upper - delta_i (the same solve as mpc_controller).
    Logged: margin (the full margin below T_upper of each solve)."""
    base = mpc.cfg.T_upper - mpc.T_up
    extra = np.asarray(delta_su, dtype=float) - base
    if extra.shape != base.shape or (extra < -1e-12).any():
        raise ValueError("start-up margins must have Nh values, each at least the settled margin")
    extra = np.maximum(extra, 0.0)
    su_log = np.asarray(delta_su, dtype=float).copy()

    def ctrl(k, y_k, rows, p_prev):
        su = k < k_su
        r = mpc.solve(y_k, rows.reshape(-1), p_prev, margin=(extra if su else None))
        return dict(P=float(r["P_plan"][0]), T_pred1=float(r["T_pred"][0]), P_plan=r["P_plan"],
                    T_pred=r["T_pred"], T_pred_raw=r["T_pred_raw"], T_sd=r["T_sd"], bias=r["shift"],
                    margin=su_log.copy() if su else base.copy(), startup=su,
                    J=r["J"], J_terms=np.asarray(r["J_terms"]), status=r["status"],
                    success=r["success"], iters=r["iters"], solve_s=r["solve_s"], fallback=r["fallback"])
    return ctrl


def learned_margin_controller(mpc, lm, coords) -> Callable:
    """Wrap a SurrogateMPC with a learned margin rule (option O4, lmpc/mpc/learned_margin.py).

    At step k the margin m_k = max(floor, max(0, q(x_k) + c)) is computed from the look-ahead rows,
    the trunk input y_k and (variant B) the re-entry distance to the path coords[k-200 .. k-9];
    the solve uses the upper bounds T_upper - delta_i - m_k,i. Logged: margin (the full margin
    below T_upper of this solve), qhat (network mean before the correction), reentry_mm."""
    base = mpc.cfg.T_upper - mpc.T_up

    def ctrl(k, y_k, rows, p_prev):
        m, q, re = lm.step(rows, y_k, coords, k)
        r = mpc.solve(y_k, rows.reshape(-1), p_prev, margin=m)
        return dict(P=float(r["P_plan"][0]), T_pred1=float(r["T_pred"][0]), P_plan=r["P_plan"],
                    T_pred=r["T_pred"], T_pred_raw=r["T_pred_raw"], T_sd=r["T_sd"], bias=r["shift"],
                    margin=base + m, qhat=q, reentry_mm=re,
                    J=r["J"], J_terms=np.asarray(r["J_terms"]), status=r["status"],
                    success=r["success"], iters=r["iters"], solve_s=r["solve_s"], fallback=r["fallback"])
    return ctrl


def exploration_noise(n: int, seed: int, sigma: float = 1.5, p_zero: float = 1 / 3,
                      seg=(5, 20)) -> np.ndarray:
    """Piecewise-constant power offsets (option O3 data): segments of U{seg[0]..seg[1]} steps;
    each segment is 0 with probability p_zero, otherwise N(0, sigma^2) W."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    k = 0
    while k < n:
        L = int(rng.integers(seg[0], seg[1] + 1))
        v = 0.0 if rng.random() < p_zero else float(rng.normal(0.0, sigma))
        out[k:k + L] = v
        k += L
    return out


def explore_controller(base: Callable, noise: np.ndarray, P_max: float = 20.0) -> Callable:
    """Applied power = clip(MPC power + noise_k, 0, P_max) (option O3 data generation).
    The MPC sees the applied power as P_{k-1} at the next step; P_mpc is logged."""
    def ctrl(k, y_k, rows, p_prev):
        dec = dict(base(k, y_k, rows, p_prev))
        dec["P_mpc"] = dec["P"]
        dec["P"] = float(np.clip(dec["P"] + noise[k], 0.0, P_max))
        return dec
    return ctrl
