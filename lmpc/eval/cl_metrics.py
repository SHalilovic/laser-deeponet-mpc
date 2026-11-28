"""Closed-loop metrics (Table 2 and the WP8 list), settled window k >= 10.

truth[k]  T_max of the plant after step k (time t_{k+1}), k = 0..N-1
pred[k]   one-step prediction T_hat_{k+1|k} of the controller's surrogate
powers[k] applied power over [t_k, t_{k+1}]
delta     margin: one number or Nh per-step values (the applied-step coverage uses delta_1)
T_roll, T_pred (optional, (N, Nh)): FDM rollout of each step's plan and the controller's
          predictions along the horizon -> per-step coverage of the margins (horizon_coverage)
"""
from __future__ import annotations

import numpy as np


def closed_loop_metrics(truth, pred, powers, dt=1.25e-4, settle=10, T_lower=760.0, T_upper=800.0,
                        delta=0.0, solve_s=None, iters=None, success=None, fallback=None, coords=None,
                        P_max=20.0, slack_max=500.0, w_P=1.0, w_dP=10.0, w_eps=1e6, p_init=12.0, margin1=None):
    truth, pred, powers = (np.asarray(v, dtype=float) for v in (truth, pred, powers))
    if margin1 is not None:                      # per-step margin of the applied step (v4, normalized margins)
        d1 = np.asarray(margin1, dtype=float)[settle:]
    else:
        d1 = float(np.atleast_1d(np.asarray(delta, dtype=float))[0])
    N = len(truth)
    s = np.arange(settle, N)
    ts, ps = truth[s], powers[s]
    over, under = ts > T_upper, ts < T_lower
    resid = pred - truth                         # + = over-prediction (conservative)
    rs = resid[s]
    underpred = -rs                              # truth - pred
    worst_err_step = int(np.argmax(np.abs(resid)))
    dP = np.diff(powers)
    dP_s = dP[settle:] if len(dP) > settle else dP
    # realized cost of the applied sequence (same weights as the NLP, true temperatures)
    pn = powers / P_max
    prev = np.concatenate([[p_init / P_max], pn[:-1]])
    eps_true = np.maximum(0.0, T_lower - truth) / slack_max
    cost_terms = dict(power=float(w_P * np.sum(pn[s] ** 2)), smooth=float(w_dP * np.sum((pn[s] - prev[s]) ** 2)),
                      slack=float(w_eps * np.sum(eps_true[s])))
    cost_terms["total"] = float(sum(cost_terms.values()))
    out = dict(
        n_steps=N, settle_step=settle, T_lower=T_lower, T_upper=T_upper,
        delta_K=np.asarray(delta, dtype=float).tolist(),
        constraint=dict(
            max_tmax_K=float(ts.max()), min_tmax_K=float(ts.min()),
            overshoot_above_upper_K=float(max(0.0, ts.max() - T_upper)),
            undershoot_below_lower_K=float(max(0.0, T_lower - ts.min())),
            n_steps_over_upper=int(over.sum()), pct_over_upper=float(100 * over.mean()),
            duration_over_ms=float(over.sum() * dt * 1e3),
            n_steps_under_lower=int(under.sum()), pct_under_lower=float(100 * under.mean()),
            duration_under_ms=float(under.sum() * dt * 1e3),
            pct_inside_window=float(100 * np.mean(~over & ~under)),
            worst_overshoot_step=int(s[np.argmax(ts)]) if over.any() else -1),
        residual=dict(
            mae_K=float(np.mean(np.abs(rs))), rmse_K=float(np.sqrt(np.mean(rs ** 2))),
            max_abs_err_K=float(np.max(np.abs(rs))), mean_signed_err_K=float(np.mean(rs)),
            max_underprediction_K=float(np.max(underpred)),
            coverage_violation_frac=float(np.mean(underpred > d1)),
            worst_err_K=float(resid[worst_err_step]), worst_err_step=worst_err_step),
        control_effort=dict(
            mean_power_W=float(ps.mean()), std_power_W=float(ps.std()),
            mean_abs_dP_W=float(np.mean(np.abs(dP_s))), max_abs_dP_W=float(np.max(np.abs(dP_s))),
            total_variation_W=float(np.sum(np.abs(dP)))),
        realized_cost=cost_terms)
    if coords is not None:
        out["residual"]["worst_err_xy_mm"] = [float(coords[worst_err_step + 1, 0] * 1e3),
                                              float(coords[worst_err_step + 1, 1] * 1e3)]
    if solve_s is not None:
        ms = 1e3 * np.asarray(solve_s, dtype=float)
        out["timing"] = dict(mean_solve_ms=float(ms.mean()), median_solve_ms=float(np.median(ms)),
                             p95_solve_ms=float(np.percentile(ms, 95)), max_solve_ms=float(ms.max()))
    if iters is not None:
        it = np.asarray(iters, dtype=float)
        out.setdefault("timing", {}).update(mean_iters=float(it.mean()), max_iters=float(it.max()))
    if success is not None:
        out.setdefault("timing", {}).update(n_not_converged=int(np.sum(~np.asarray(success, bool))))
    if fallback is not None:
        out.setdefault("timing", {}).update(n_fallback=int(np.sum(np.asarray(fallback, bool))))
    return out


def horizon_coverage(T_roll, T_pred, delta, settle=10) -> dict:
    """Per-step under-prediction u_i = T_FDM(k+i | plan_k) - T_hat(k+i | k) along each plan
    and the share of settled steps with u_i > delta_i (i = 1..Nh), and with u_i > delta_i at any i."""
    T_roll, T_pred = np.asarray(T_roll, dtype=float), np.asarray(T_pred, dtype=float)
    Nh = T_roll.shape[1]
    d = np.asarray(delta, dtype=float)
    d = np.full(Nh, float(d)) if d.ndim == 0 else d
    u = (T_roll - T_pred)[settle:]
    if d.ndim == 2:                              # (N, Nh) margins per time step (v4, normalized margins)
        viol = u > d[settle:]
    else:
        viol = u > d[None, :]
    return dict(violation_frac_per_step=viol.mean(0).tolist(), violation_frac_any_step=float(viol.any(1).mean()),
                q95_underprediction_per_step_K=np.quantile(u, 0.95, axis=0).tolist(),
                max_underprediction_per_step_K=u.max(0).tolist(),
                rmse_per_step_K=np.sqrt(np.mean(u ** 2, axis=0)).tolist(),
                mean_signed_resid_per_step_K=(-u).mean(0).tolist(), n=int(len(u)))
