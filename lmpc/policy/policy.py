"""Learned control policy (implementation strategy WP11).

pi(z) -> power plan P_{k..k+Nh-1} = P_max * sigmoid(MLP(z)), so 0 <= P <= P_max by construction.
z = [standardized trunk y_k (as the surrogate), standardized path rows [X, Y, Vx, Vy] (Nh x 4,
     with the surrogate's branch statistics), P_{k-1} / P_max].

Training by horizon-level differentiable predictive control (DPC): minimize over states z
the MPC cost (6a) of the plan, evaluated through the frozen surrogate, with the soft lower
bound as in the NLP (w_eps * eps_bar, eps_bar = relu(T_lower - T_hat) / eps_max) and the hard
upper bound as a quadratic penalty w_h * relu(T_hat - (T_upper - delta_i))^2. No MPC labels.
The tightened bound T_upper - delta_i is one number or one value per horizon step.

Safety filter: evaluate the surrogate on the plan; if a step i exceeds T_upper - delta_i, scale the
plan by lambda in [0, 1] found by bisection with 4 surrogate evaluations (lambda = largest
feasible value tried, 0 if none), and apply the first power. Branch-free, so it can be traced.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


class PolicyNet(nn.Module):
    def __init__(self, in_dim: int, Nh: int, width: int = 128, depth: int = 3, P_max: float = 20.0,
                 P_init: float = 12.0):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        last = nn.Linear(d, Nh)
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, math.log(P_init / (P_max - P_init)))   # start at P_init
        layers.append(last)
        self.net = nn.Sequential(*layers)
        self.P_max = P_max

    def forward(self, z):
        return self.P_max * torch.sigmoid(self.net(z))


class Features(nn.Module):
    """Standardization of (y, rows, p_prev) with the surrogate's statistics."""

    def __init__(self, sur, P_max: float = 20.0):
        super().__init__()
        Nh = sur.Nh
        um = np.asarray(sur.norm["u_mean"], float).reshape(Nh, 5)[:, 1:]
        us = np.asarray(sur.norm["u_std"], float).reshape(Nh, 5)[:, 1:]
        self.register_buffer("y_mean", torch.as_tensor(sur.norm["y_mean"], dtype=torch.float64))
        self.register_buffer("y_std", torch.as_tensor(sur.norm["y_std"], dtype=torch.float64))
        self.register_buffer("r_mean", torch.as_tensor(um, dtype=torch.float64))
        self.register_buffer("r_std", torch.as_tensor(us, dtype=torch.float64))
        self.P_max = P_max
        self.Nh = Nh
        self.dim = len(sur.norm["y_mean"]) + 4 * Nh + 1

    def forward(self, y, rows, p_prev):
        yz = (y - self.y_mean) / self.y_std
        rz = ((rows - self.r_mean) / self.r_std).reshape(rows.shape[0], -1)
        return torch.cat([yz, rz, (p_prev / self.P_max).reshape(-1, 1)], dim=1)


def bound(T_upper_mpc, like: torch.Tensor) -> torch.Tensor:
    """Tightened bound(s) as a tensor that broadcasts against (B, Nh): a number or Nh values."""
    if isinstance(T_upper_mpc, torch.Tensor):
        return T_upper_mpc.to(dtype=like.dtype, device=like.device)
    return torch.as_tensor(T_upper_mpc, dtype=like.dtype, device=like.device)


def mpc_cost(P, T_hat, p_prev, T_lower=760.0, T_upper_mpc=787.0, P_max=20.0, slack_max=500.0,
             w_P=1.0, w_dP=10.0, w_eps=1e6, w_h=0.0):
    """Per-state cost of a plan (B, Nh): the NLP objective with eps at its optimal value
    relu(T_lower - T_hat), plus the optional hard-bound penalty."""
    pn = P / P_max
    seq = torch.cat([(p_prev / P_max).reshape(-1, 1), pn], dim=1)
    J = w_P * (pn ** 2).sum(1) + w_dP * (seq.diff(dim=1) ** 2).sum(1) \
        + w_eps * (torch.relu(T_lower - T_hat) / slack_max).sum(1)
    if w_h:
        J = J + w_h * (torch.relu(T_hat - bound(T_upper_mpc, T_hat)) ** 2).sum(1)
    return J


def surrogate_plan(sur, P, y, rows):
    U = torch.cat([P.unsqueeze(-1), rows], dim=-1)
    Yin = y[:, :1] if sur.kind == "ssar" else y
    return sur.forward_t(U, Yin)


def safety_filter(sur, P, y, rows, T_upper_mpc, n_bisect: int = 4):
    """Returns (filtered plan, lambda, T_hat of the filtered plan); all batched, branch-free.
    T_upper_mpc: one bound or Nh per-step bounds."""
    T1 = surrogate_plan(sur, P, y, rows)
    ub = bound(T_upper_mpc, T1)
    ok1 = (T1 <= ub).all(dim=1)
    lo = torch.zeros(P.shape[0], dtype=P.dtype, device=P.device)
    hi = torch.ones_like(lo)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        Tm = surrogate_plan(sur, P * mid[:, None], y, rows)
        okm = (Tm <= ub).all(dim=1)
        lo = torch.where(okm, mid, lo)
        hi = torch.where(okm, hi, mid)
    lam = torch.where(ok1, torch.ones_like(lo), lo)
    Pf = P * lam[:, None]
    return Pf, lam, surrogate_plan(sur, Pf, y, rows)


class FilteredPolicy(nn.Module):
    """Features -> policy -> safety filter -> first power (for latency and deployment)."""

    def __init__(self, feats, net, sur, T_upper_mpc, use_filter=True):
        super().__init__()
        self.feats, self.net, self.sur, self.use_filter = feats, net, sur, use_filter
        self.register_buffer("T_upper_mpc", torch.as_tensor(T_upper_mpc, dtype=feats.y_mean.dtype))

    def forward(self, y, rows, p_prev):
        P = self.net(self.feats(y, rows, p_prev))
        if not self.use_filter:
            return P[:, 0], P
        Pf, lam, _ = safety_filter(self.sur, P, y, rows, self.T_upper_mpc)
        return Pf[:, 0], Pf
