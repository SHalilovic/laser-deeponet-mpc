"""DPC training of the policy, batched closed-loop rollouts for state aggregation,
and the diagnostics of WP11 (monotonicity, optimality gap)."""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch

from ..common import set_seed
from ..mpc.margins import upper_bounds
from ..mpc.plant import path_coords, path_rows, trunk_temps
from .policy import Features, PolicyNet, bound, mpc_cost, safety_filter, surrogate_plan

DPC_DEFAULTS = dict(lr=1e-3, batch=4096, epochs=300, width=128, depth=3, weight_decay=0.0,
                    loss="log1p", lr_decay_at=(0.6, 0.85))
# loss "log1p": mean over states of log(1 + J). The transform is monotone per state, so the
# minimizer of every state's cost is unchanged; it only keeps heat-up states (where the soft
# lower bound costs up to ~1e6) from dominating the gradient. loss "mean": mean of J.


def states_from_windows(W: dict, runs=None) -> Dict[str, np.ndarray]:
    """Policy states (y, rows, p_prev) from a windows file (S1_Nh5_temps)."""
    idx = np.arange(len(W["S"])) if runs is None else np.where(np.isin(W["run"], np.asarray(runs)))[0]
    return dict(y=W["Y"][idx].astype(float), rows=W["U"][idx][:, :, 1:].astype(float),
                p_prev=W["p_prev"][idx].astype(float))


def cat_states(*S):
    return {k: np.concatenate([s[k] for s in S]) for k in ("y", "rows", "p_prev")}


def _t(a, device):
    return torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)


def evaluate_states(sur, feats, net, S, T_upper_mpc, cost_kw, device, with_filter=True, chunk=16384,
                    filter_fn=safety_filter):
    """Mean cost and the predicted hard-bound violation share (any horizon step) of the plan,
    without and with the filter. 'feasible' = states where the zero plan satisfies the bound
    (T_hat is increasing in power, checked by monotonicity()); violations elsewhere cannot be
    avoided by any plan and are reported separately. filter_fn: the safety filter (default: the v3
    bisection; option O5 passes the grid filter of lmpc/policy/ensemble_policy.py)."""
    out = dict(J=[], viol=[], viol_f=[], lam=[], feas=[])
    with torch.no_grad():
        for i in range(0, len(S["y"]), chunk):
            y, r, pp = (_t(S[k][i:i + chunk], device) for k in ("y", "rows", "p_prev"))
            P = net(feats(y, r, pp))
            T = surrogate_plan(sur, P, y, r)
            ub = bound(T_upper_mpc, T)
            out["J"].append(mpc_cost(P, T, pp, T_upper_mpc=T_upper_mpc, **cost_kw).cpu().numpy())
            out["viol"].append((T > ub + 1e-9).any(1).cpu().numpy())
            T0 = surrogate_plan(sur, torch.zeros_like(P), y, r)
            out["feas"].append((T0 <= ub).all(1).cpu().numpy())
            if with_filter:
                Pf, lam, Tf = filter_fn(sur, P, y, r, T_upper_mpc)
                out["viol_f"].append((Tf > ub + 1e-9).any(1).cpu().numpy())
                out["lam"].append(lam.cpu().numpy())
    feas = np.concatenate(out["feas"])
    viol = np.concatenate(out["viol"])
    res = dict(mean_cost=float(np.mean(np.concatenate(out["J"]))), viol_share_all=float(np.mean(viol)),
               viol_share=float(np.mean(viol[feas])) if feas.any() else float("nan"),
               share_infeasible_states=float(np.mean(~feas)))
    if with_filter:
        lam = np.concatenate(out["lam"])
        vf = np.concatenate(out["viol_f"])
        res.update(viol_share_filtered=float(np.mean(vf[feas])) if feas.any() else float("nan"),
                   filter_active_share=float(np.mean(lam < 1.0)))
    return res


def train_dpc(sur, S_train, S_val, delta, w_h: float, seed: int, device="cuda", cfg=None,
              net: Optional[PolicyNet] = None, log_every=50, T_lower=760.0, T_upper=800.0):
    c = dict(DPC_DEFAULTS, **(cfg or {}))
    set_seed(seed)
    feats = Features(sur).to(device)
    if net is None:
        net = PolicyNet(feats.dim, sur.Nh, c["width"], c["depth"]).double().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    T_up = upper_bounds(T_upper, delta, sur.Nh)
    cost_kw = dict(T_lower=T_lower, w_h=w_h)
    Y, R, PP = (_t(S_train[k], device) for k in ("y", "rows", "p_prev"))
    n = len(Y)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hist = []
    t0 = time.time()
    milestones = [int(f * c["epochs"]) for f in c["lr_decay_at"]]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1)
    for ep in range(c["epochs"]):
        perm = torch.randperm(n, generator=gen).to(device)
        tot = 0.0
        for b0 in range(0, n, c["batch"]):
            ii = perm[b0:b0 + c["batch"]]
            P = net(feats(Y[ii], R[ii], PP[ii]))
            T = surrogate_plan(sur, P, Y[ii], R[ii])
            J = mpc_cost(P, T, PP[ii], T_upper_mpc=T_up, **cost_kw)
            loss = torch.log1p(J).mean() if c["loss"] == "log1p" else J.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += J.sum().item()
        sched.step()
        if log_every and ((ep + 1) % log_every == 0 or ep + 1 == c["epochs"]):
            ev = evaluate_states(sur, feats, net, S_val, T_up, cost_kw, device, with_filter=False)
            hist.append(dict(epoch=ep + 1, train_cost=tot / n, **ev))
            print(f"    epoch {ep + 1:4d} train cost {tot / n:.4f} | val cost {ev['mean_cost']:.4f}, predicted "
                  f"violations {100 * ev['viol_share']:.3f} % (feasible states)", flush=True)
    return feats, net, dict(history=hist, wall_s=time.time() - t0, cfg=c, w_h=w_h, delta=delta, seed=seed)


def rollout_batch(sur, feats, net, plant, path_specs, n_sim, delta, device, T_upper=800.0, p_init=12.0,
                  use_filter=True, filter_fn=safety_filter):
    """Closed loop of the (filtered) policy on a batch of paths with one batched plant.
    Returns the visited states and per-run trajectories."""
    B, Nh, dt = len(path_specs), sur.Nh, plant.cfg.dt_control
    plant.reset(list(path_specs), n_sim)
    coords = [path_coords(p, n_sim, Nh, dt) for p in path_specs]
    T_up = upper_bounds(T_upper, delta, Nh)
    p_prev = np.full(B, p_init)
    st = dict(y=[], rows=[], p_prev=[])
    truth, powers, pred = [], [], []
    from ..models.history import HistoryBuffer, needs_history
    hist = HistoryBuffer(B, T0=plant.cfg.T0) if needs_history(sur) else None     # option O7: extended trunk
    for k in range(n_sim):
        F = plant.fields()
        tm = F.reshape(B, -1).max(1) if k > 0 else np.full(B, plant.cfg.T0)
        ys = np.stack([trunk_temps(F[b], tm[b], coords[b], k, Nh, plant.x_pix, plant.y_pix) for b in range(B)])
        rs = np.stack([path_rows(coords[b], k, Nh, dt) for b in range(B)])
        if hist is not None:
            ys = hist.update(k, ys, rs, p_prev)
        st["y"].append(ys); st["rows"].append(rs); st["p_prev"].append(p_prev.copy())
        with torch.no_grad():
            y_t, r_t, pp_t = _t(ys, device), _t(rs, device), _t(p_prev, device)
            P = net(feats(y_t, r_t, pp_t))
            if use_filter:
                P, lam, T = filter_fn(sur, P, y_t, r_t, T_up)
            else:
                T = surrogate_plan(sur, P, y_t, r_t)
        Pa = P[:, 0].cpu().numpy()
        truth.append(plant.step(Pa))
        powers.append(Pa)
        pred.append(T[:, 0].cpu().numpy())
        p_prev = Pa
    states = {k: np.concatenate(v) for k, v in st.items()}
    return states, dict(truth=np.array(truth).T, powers=np.array(powers).T, pred=np.array(pred).T)


def monotonicity(sur, S, n=2000, seed=0, device="cpu"):
    """Share of nonnegative dT_hat_j / dP_i (i <= j) at random plans U(0, 20) on given states."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(S["y"]), size=min(n, len(S["y"])), replace=False)
    y, r = _t(S["y"][idx], device), _t(S["rows"][idx], device)
    P = _t(rng.uniform(0, 20, size=(len(idx), sur.Nh)), device).requires_grad_(True)
    T = surrogate_plan(sur, P, y, r)
    Nh = sur.Nh
    J = torch.zeros(len(idx), Nh, Nh, dtype=torch.float64)
    for j in range(Nh):
        g, = torch.autograd.grad(T[:, j].sum(), P, retain_graph=True)
        J[:, j, :] = g.cpu()
    low = torch.tril(torch.ones(Nh, Nh, dtype=torch.bool))
    vals = J[:, low]
    return dict(share_nonnegative=float((vals >= 0).double().mean()),
                share_nonnegative_diag=float((torch.diagonal(J, dim1=1, dim2=2) >= 0).double().mean()),
                min_value=float(vals.min()), n_states=int(len(idx)))
