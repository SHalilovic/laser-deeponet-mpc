"""Surrogate-embedded MPC (Sec. 4, Eq. (6)), as in MSDeepONet_MPC_Controller_fast_stats_tightening.py.

Decision variables (normalized): P_bar = P / P_max (Nh), eps_bar = eps / eps_max (Nh), both in [0, 1].
Cost:  w_P sum P_bar^2 + w_dP sum (Delta P_bar)^2 (including P_bar_{k-1}) + w_eps sum eps_bar
Constraints, i = 1..Nh:  T_hat_i <= T_upper - delta_i (hard),  T_hat_i + eps_i >= T_lower (soft).
delta is either one number for all horizon steps or a list of Nh per-step margins
(closed-loop calibration of gate G5, lmpc/mpc/calibrate.py).
Parameters: trunk y_k, path rows [X, Y, Vx, Vy] (Nh x 4), P_bar_{k-1}.
IPOPT with a limited-memory Hessian (default) and at most 500 iterations.
Initial guess as in Revision 0: P_bar = P_bar_{k-1} for all i, eps_bar from the current deficit.
Fallback (configured, not improvised): if IPOPT does not report success, the NLP is solved
once more from the shifted previous plan; the step is counted as a failure if that does not
succeed either, and the returned point is applied (Revision 0 behavior).

v4 extensions (options O1 and O2; with the defaults the NLP is the v3 NLP, test P14):
- output shift d (O1, offset-free MPC): solve(..., shift=d) uses the predictions T_hat_i + d in
  both constraints. d enters only the constraint bounds (T_hat_i <= T_upper - delta_i - d,
  T_hat_i + eps_i >= T_lower - d), so the NLP is built once. The returned T_pred includes d,
  T_pred_raw does not.
- ensemble surrogate (O2): sur with a 'members' list; T_hat_i is the mean of the members.
  With sd_scale = [c_1..c_Nh] (normalized margins) the hard constraint is
  T_hat_i + c_i sqrt(s_i^2 + sd_floor^2) <= T_upper - delta_i, s_i = sample standard deviation
  of the members' predictions of the plan (a function of the decision variables).
- per-solve margin vector (O4, learned margins): solve(..., margin=m) uses the upper bounds
  T_upper - delta_i - m_i for this solve only (m is computed before the solve from quantities that
  do not depend on the plan, lmpc/mpc/learned_margin.py); the NLP is built once.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import casadi as ca
import numpy as np

from .casadi_export import casadi_predictor
from .margins import upper_bounds


@dataclass
class MPCConfig:
    T_lower: float = 760.0
    T_upper: float = 800.0
    delta: Union[float, Sequence[float]] = 0.0
    P_max: float = 20.0
    slack_max: float = 500.0
    w_P: float = 1.0
    w_dP: float = 10.0
    w_eps: float = 1e6
    max_iter: int = 500
    hessian: str = "limited-memory"
    P_init: float = 12.0
    fallback: bool = True
    ipopt_extra: dict = field(default_factory=dict)
    # v4 options (defaults = v3 controller)
    bias_gain: float = 0.0                       # O1: gain of the output-disturbance filter (0 = off)
    sd_scale: Optional[Sequence[float]] = None   # O2b: per-step factors c_i of the ensemble spread
    sd_floor: float = 1.0                        # O2b: floor of the spread in K

    def upper(self, Nh: int) -> np.ndarray:
        """Tightened upper bounds T_upper - delta_i, i = 1..Nh."""
        return upper_bounds(self.T_upper, self.delta, Nh)


def _members(sur):
    return list(getattr(sur, "members", [sur]))


class SurrogateMPC:
    def __init__(self, sur, cfg: Optional[MPCConfig] = None, predictor: Optional[ca.Function] = None):
        self.cfg = cfg or MPCConfig()
        self.sur = sur
        self.Nh = Nh = sur.Nh
        self.trunk_dim = 1 if sur.kind == "ssar" else int(sur.spec["trunk_dim"])
        mem = _members(sur)
        fs = [predictor] if (predictor is not None and len(mem) == 1) else [casadi_predictor(m) for m in mem]
        c = self.cfg
        Pn = ca.MX.sym("P_norm", Nh)
        Sn = ca.MX.sym("slack_norm", Nh)
        y = ca.MX.sym("y", self.trunk_dim)
        pv = ca.MX.sym("path_vel", Nh * 4)
        pp = ca.MX.sym("p_prev_norm", 1)
        P = Pn * c.P_max
        slack = Sn * c.slack_max
        u = []
        for i in range(Nh):
            u += [P[i], pv[4 * i], pv[4 * i + 1], pv[4 * i + 2], pv[4 * i + 3]]
        uu = ca.vertcat(*u)
        outs = [f(uu, y) for f in fs]
        M = len(outs)
        if M == 1:
            T = outs[0]
            var = ca.MX.zeros(Nh, 1)
        else:
            T = sum(outs) / M
            var = sum((o - T) ** 2 for o in outs) / (M - 1)
        sd = ca.sqrt(var)                       # logged only (not differentiated)
        if c.sd_scale is not None:
            if M < 2:
                raise ValueError("sd_scale (normalized margins) needs an ensemble surrogate")
            cs = np.asarray(c.sd_scale, dtype=float)
            if cs.shape != (Nh,):
                raise ValueError(f"sd_scale must have {Nh} values")
            h = T + ca.DM(cs) * ca.sqrt(var + c.sd_floor ** 2)   # smooth also where the members agree
        else:
            h = T
        self.n_members = M
        seq = ca.vertcat(pp, Pn)
        self._terms = ca.Function("terms", [Pn, Sn, pp], [ca.sumsqr(Pn) * c.w_P,
                                                          ca.sumsqr(ca.diff(seq)) * c.w_dP,
                                                          ca.sum1(Sn) * c.w_eps])
        self._pred = ca.Function("pred", [Pn, y, pv], [T, sd, h])
        cost = ca.sumsqr(Pn) * c.w_P + ca.sumsqr(ca.diff(seq)) * c.w_dP + ca.sum1(Sn) * c.w_eps
        g = []
        for i in range(Nh):
            g += [h[i], T[i] + slack[i]]
        nlp = {"x": ca.vertcat(Pn, Sn), "f": cost, "g": ca.vertcat(*g), "p": ca.vertcat(y, pv, pp)}
        opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.hessian_approximation": c.hessian,
                "ipopt.max_iter": c.max_iter}
        opts.update(c.ipopt_extra)
        self.solver = ca.nlpsol("solver", "ipopt", nlp, opts)
        self.lbg = [0.0, c.T_lower] * Nh
        self.T_up = c.upper(Nh)
        self.ubg = [v for i in range(Nh) for v in (float(self.T_up[i]), 2000.0)]
        self.prev_x = None

    def bounds(self, shift: float = 0.0, margin=None):
        """Constraint bounds for an output shift d (the constraints hold for T_hat + d) and an
        optional per-solve margin vector m (upper bounds T_upper - delta_i - m_i)."""
        if shift == 0.0 and margin is None:
            return self.lbg, self.ubg
        d = float(shift)
        lbg = [v - d if j % 2 else v for j, v in enumerate(self.lbg)]
        ubg = [v - d if j % 2 == 0 else v for j, v in enumerate(self.ubg)]
        if margin is not None:
            m = np.asarray(margin, dtype=float)
            if m.shape != (self.Nh,):
                raise ValueError(f"margin must have {self.Nh} values")
            ubg = [v - float(m[j // 2]) if j % 2 == 0 else v for j, v in enumerate(ubg)]
        return lbg, ubg

    def initial_guess(self, tmax_k: float, p_prev: float):
        c = self.cfg
        s0 = min(max(0.0, c.T_lower - tmax_k) / c.slack_max, 1.0)
        return np.append(np.ones(self.Nh) * p_prev / c.P_max, [s0] * self.Nh)

    def solve(self, y_k: np.ndarray, pv: np.ndarray, p_prev: float, x0: Optional[np.ndarray] = None,
              shift: float = 0.0, margin=None) -> dict:
        c = self.cfg
        y_in = np.asarray(y_k, float)[: self.trunk_dim]
        par = ca.vertcat(y_in, np.asarray(pv, float), p_prev / c.P_max)
        lbg, ubg = self.bounds(shift, margin)
        if x0 is None:
            x0 = self.initial_guess(float(y_k[0]), p_prev)
        t0 = time.perf_counter()
        res = self.solver(x0=x0, p=par, lbx=[0.0] * (2 * self.Nh), ubx=[1.0] * (2 * self.Nh),
                          lbg=lbg, ubg=ubg)
        st = self.solver.stats()
        solve_s = time.perf_counter() - t0
        iters, status, success, fallback = st.get("iter_count", -1), st["return_status"], bool(st["success"]), False
        if not success and c.fallback and self.prev_x is not None:
            xs = np.asarray(self.prev_x).ravel()
            Nh = self.Nh
            x1 = np.concatenate([xs[1:Nh], xs[Nh - 1:Nh], xs[Nh + 1:], xs[-1:]])
            t1 = time.perf_counter()
            res2 = self.solver(x0=x1, p=par, lbx=[0.0] * (2 * Nh), ubx=[1.0] * (2 * Nh),
                               lbg=lbg, ubg=ubg)
            st2 = self.solver.stats()
            solve_s += time.perf_counter() - t1
            iters += st2.get("iter_count", 0)
            fallback = True
            if st2["success"]:
                res, status, success = res2, st2["return_status"], True
            else:
                status = f"{status}|{st2['return_status']}"
        x = np.asarray(res["x"]).ravel()
        self.prev_x = x
        Nh = self.Nh
        g = np.asarray(res["g"]).ravel()
        terms = [float(v) for v in self._terms(x[:Nh], x[Nh:], p_prev / c.P_max)]
        if self.n_members == 1 and c.sd_scale is None:
            T_raw, sd = g[0::2], np.zeros(Nh)            # v3 path (identical numbers)
        else:
            Tm, sdm, _ = self._pred(x[:Nh], y_in, np.asarray(pv, float))
            T_raw, sd = np.asarray(Tm).ravel(), np.asarray(sdm).ravel()
        return dict(P_plan=x[:Nh] * c.P_max, slack=x[Nh:] * c.slack_max, T_pred=T_raw + float(shift),
                    T_pred_raw=T_raw, T_sd=sd, shift=float(shift), J=float(res["f"]),
                    J_terms=terms, status=status, success=success, iters=int(iters), solve_s=solve_s,
                    fallback=fallback)

    def margin_profile(self, sd: np.ndarray) -> np.ndarray:
        """Effective per-step margin below T_upper of a solved plan: delta_i (+ c_i sqrt(s_i^2 + floor^2))."""
        c = self.cfg
        m = c.T_upper - self.T_up
        if c.sd_scale is not None:
            m = m + np.asarray(c.sd_scale, float) * np.sqrt(np.asarray(sd, float) ** 2 + c.sd_floor ** 2)
        return m

    def reset(self):
        self.prev_x = None
