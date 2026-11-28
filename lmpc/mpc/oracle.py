"""FDM-in-the-loop MPC (oracle, implementation strategy WP10, R1.5).

The same NLP as SurrogateMPC with T_hat replaced by a rollout of the FDM (production
solver) from a copy of the current plant state; delta = 0, same weights, bounds and
horizon. Derivatives by forward differences: the nominal plan and Nh perturbed plans are
rolled out together in one batch (Nh + 1 runs of Nh steps), so every evaluation returns
the values and the full Jacobian; IPOPT uses a limited-memory Hessian.
The oracle solves the same finite-horizon problem with a perfect model; it is not the
infinite-horizon optimum.
"""
from __future__ import annotations

import time

import casadi as ca
import numpy as np
import torch

from ..solver import FVHeatSolver, make_path
from .controller import MPCConfig


class _Rollout:
    def __init__(self, cfg, path_spec, n_steps_total, Nh, device, h=0.01, compile_rhs=False):
        self.Nh, self.h = Nh, h
        self.solver = FVHeatSolver(cfg, batch=Nh + 1, device=device, compile_rhs=compile_rhs)
        self.solver.set_paths([make_path(path_spec, cfg.dt_control, cfg.sigma)] * (Nh + 1), n_steps_total)
        self.T0, self.n0 = None, 0
        self._x, self._f, self._J = None, None, None
        self.n_rollouts, self.rollout_s = 0, 0.0

    def set_state(self, T, n):
        self.T0, self.n0 = T, n
        self._x = None

    def evaluate(self, P):
        P = np.asarray(P, dtype=float).ravel()
        if self._x is not None and np.array_equal(P, self._x):
            return self._f, self._J
        t0 = time.perf_counter()
        Nh = self.Nh
        Pm = np.tile(P, (Nh + 1, 1))
        Pm[1:] += self.h * np.eye(Nh)
        self.solver.set_state(self.T0.expand((Nh + 1,) + tuple(self.T0.shape[1:])).clone(), self.n0)
        out = np.empty((Nh + 1, Nh))
        for i in range(Nh):
            self.solver.step(Pm[:, i])
            out[:, i] = self.solver.tmax().cpu().numpy()
        f = out[0].copy()
        J = (out[1:] - out[0][None, :]).T / self.h          # J[j, i] = dT_j / dP_i
        self._x, self._f, self._J = P.copy(), f, J
        self.n_rollouts += 1
        self.rollout_s += time.perf_counter() - t0
        return f, J


class _FDMFun(ca.Callback):
    def __init__(self, name, rollout, opts=None):
        ca.Callback.__init__(self)
        self.r = rollout
        self.Nh = rollout.Nh
        self.construct(name, opts or {})

    def get_n_in(self): return 1
    def get_n_out(self): return 1
    def get_sparsity_in(self, i): return ca.Sparsity.dense(self.Nh, 1)
    def get_sparsity_out(self, i): return ca.Sparsity.dense(self.Nh, 1)

    def eval(self, arg):
        f, _ = self.r.evaluate(np.array(arg[0]).ravel())
        return [ca.DM(f)]

    def has_jacobian(self): return True

    def get_jacobian(self, name, inames, onames, opts):
        self._jac = _FDMJac(name, self.r, opts)
        return self._jac


class _FDMJac(ca.Callback):
    def __init__(self, name, rollout, opts=None):
        ca.Callback.__init__(self)
        self.r = rollout
        self.Nh = rollout.Nh
        self.construct(name, opts or {})

    def get_n_in(self): return 2
    def get_n_out(self): return 1

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self.Nh, 1)

    def get_sparsity_out(self, i): return ca.Sparsity.dense(self.Nh, self.Nh)

    def eval(self, arg):
        _, J = self.r.evaluate(np.array(arg[0]).ravel())
        return [ca.DM(J)]


class OracleMPC:
    def __init__(self, solver_cfg, path_spec, n_sim, Nh=5, device="cuda", cfg=None, h=0.01, compile_rhs=False):
        self.cfg = cfg or MPCConfig(delta=0.0)
        c, self.Nh = self.cfg, Nh
        self.roll = _Rollout(solver_cfg, path_spec, n_sim + Nh + 1, Nh, device, h=h, compile_rhs=compile_rhs)
        self.fun = _FDMFun("fdm_rollout", self.roll)
        Pn = ca.MX.sym("P_norm", Nh)
        Sn = ca.MX.sym("slack_norm", Nh)
        pp = ca.MX.sym("p_prev_norm", 1)
        T = self.fun(Pn * c.P_max)
        slack = Sn * c.slack_max
        seq = ca.vertcat(pp, Pn)
        cost = ca.sumsqr(Pn) * c.w_P + ca.sumsqr(ca.diff(seq)) * c.w_dP + ca.sum1(Sn) * c.w_eps
        g = []
        for i in range(Nh):
            g += [T[i], T[i] + slack[i]]
        self._terms = ca.Function("terms", [Pn, Sn, pp], [ca.sumsqr(Pn) * c.w_P, ca.sumsqr(ca.diff(seq)) * c.w_dP,
                                                          ca.sum1(Sn) * c.w_eps])
        nlp = {"x": ca.vertcat(Pn, Sn), "f": cost, "g": ca.vertcat(*g), "p": pp}
        self.solver = ca.nlpsol("oracle", "ipopt", nlp, {"ipopt.print_level": 0, "print_time": 0,
                                                         "ipopt.hessian_approximation": "limited-memory",
                                                         "ipopt.max_iter": c.max_iter})
        self.lbg = [0.0, c.T_lower] * Nh
        self.ubg = [v for u in c.upper(Nh) for v in (float(u), 2000.0)]

    def controller(self, plant):
        c, Nh = self.cfg, self.Nh

        def ctrl(k, y_k, rows, p_prev):
            T, n = plant.state()
            self.roll.set_state(T, n)
            s0 = min(max(0.0, c.T_lower - float(y_k[0])) / c.slack_max, 1.0)
            x0 = np.append(np.ones(Nh) * p_prev / c.P_max, [s0] * Nh)
            n_roll0, t_roll0 = self.roll.n_rollouts, self.roll.rollout_s
            t0 = time.perf_counter()
            res = self.solver(x0=x0, p=p_prev / c.P_max, lbx=[0.0] * (2 * Nh), ubx=[1.0] * (2 * Nh),
                              lbg=self.lbg, ubg=self.ubg)
            st = self.solver.stats()
            x = np.asarray(res["x"]).ravel()
            g = np.asarray(res["g"]).ravel()
            terms = [float(v) for v in self._terms(x[:Nh], x[Nh:], p_prev / c.P_max)]
            return dict(P=float(x[0] * c.P_max), T_pred1=float(g[0]), P_plan=x[:Nh] * c.P_max, T_pred=g[0::2],
                        J=float(res["f"]), J_terms=np.asarray(terms), status=st["return_status"],
                        success=bool(st["success"]), iters=int(st.get("iter_count", -1)),
                        solve_s=time.perf_counter() - t0, n_rollouts=self.roll.n_rollouts - n_roll0,
                        rollout_s=self.roll.rollout_s - t_roll0, fallback=False)
        return ctrl
