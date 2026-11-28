"""Option O5: the learned policy of gate G9 on the O2 ensemble, with a real-time safety filter.

BatchedEnsemble
    The M MS-DeepONet members (main_corner_s0..s4) with their weights stacked, so one batched
    matrix product evaluates all members. Each member keeps its own standardization; the
    prediction is the plain mean of the members' predictions in K, as EnsembleSurrogate (O2).
    forward_t(U, Y) (training, autograd) is the members' forward pass written with stacked
    weights. prepare() and eval_scaled() (filter, inference only) use two exact rearrangements:
      - the first branch layer is affine in the inputs, so for a plan scaled by lambda its
        pre-activation is c + lambda * (A P), with c from the path rows and A = W0[:, P] / sigma_P;
      - the trunk output does not depend on the plan, so the last branch layer and the trunk
        product fold into an effective (Nh x width) layer per state:
        s_h = sum_j a2_j Weff[h, j] + beff_h,  Weff[h, j] = sum_q W2[h p + q, j] T_q,
        beff_h = sum_q b2[h p + q] T_q + bias_h.
    Both are equalities of real arithmetic; in floating point they differ by rounding only (tests).

grid_filter (deployed)
    The v3 safety filter scales the plan by lambda found by bisection with 4 steps (lambda in
    {0, 1/16, ..., 15/16}, or 1 if the plan satisfies the bound). The grid filter evaluates the
    17 scalings lambda = j/16, j = 0..16, in one batched call and takes lambda = 1 if the plan
    satisfies the bound, otherwise the largest j/16 (j >= 1) that does, otherwise 0. If the
    predicted temperatures increase with lambda (checked: share of nonnegative dT/dP), this is
    the bisection result; otherwise the grid value is still a checked feasible scaling and is
    >= the bisection value. Mismatches with the bisection are counted on all logged states.

bisect_filter
    The v3 bisection on the batched ensemble (6 sequential evaluations); used for the
    equivalence count and as a second latency variant.

DeployedController
    features -> policy network -> filter -> first power, batch 1, fixed shapes, exportable to
    TorchScript and ONNX; used for the latency benchmark (float32, one CPU thread) and, in
    float64, for the closed-loop runs.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_GRID = 16                      # 1/16 resolution = 4 bisection steps of the v3 filter
FILTER_CHUNK = 2048              # states per filter call (bounds memory; results do not depend on it)
ACT = {"silu": F.silu, "tanh": torch.tanh, "gelu": F.gelu, "relu": F.relu}


def _lin(layer: nn.Linear):
    return layer.weight.detach().double().T.contiguous(), layer.bias.detach().double()


class BatchedEnsemble(nn.Module):
    kind = "msdeeponet"

    def __init__(self, members: Sequence, name: str = "ensemble"):
        super().__init__()
        if len(members) < 2:
            raise ValueError("an ensemble needs at least two members")
        s0 = members[0].spec
        keys = ("kind", "branch_dim", "trunk_dim", "p", "horizon", "width", "activation", "trunk")
        for m in members:
            if any(m.spec.get(k) != s0.get(k) for k in keys) or m.kind != "msdeeponet":
                raise ValueError("members must be MS-DeepONets with the same specification")
            if len(m.model.branch_net) != 5 or len(m.model.trunk_net) != 5:
                raise ValueError("members must have two hidden layers in branch and trunk")
        self.name = name
        self.M = len(members)
        self.Nh = int(members[0].Nh)
        self.H = int(s0["horizon"])
        if self.H != self.Nh:
            raise ValueError("deploy horizon must equal the trained horizon")
        self.p = int(s0["p"])
        self.width = int(s0["width"])
        self.act_name = s0["activation"]
        self.spec = dict(s0)
        self.norm = {k: np.asarray(v) for k, v in members[0].norm.items()}   # policy feature scaling only
        self.meta = dict(ensemble=[str(m.folder) for m in members])
        self.member_names = [m.folder.name for m in members]

        def stack(fn):
            return torch.stack([fn(m) for m in members])

        for net, tag in (("branch_net", "b"), ("trunk_net", "t")):
            for i, li in enumerate((0, 2, 4)):
                W = stack(lambda m: _lin(getattr(m.model, net)[li])[0])
                b = stack(lambda m: _lin(getattr(m.model, net)[li])[1])
                self.register_buffer(f"{tag}W{i}", W)                  # (M, d_in, d_out)
                self.register_buffer(f"{tag}b{i}", b[:, None, :])     # (M, 1, d_out)
        self.register_buffer("bias", stack(lambda m: m.model.bias.detach().double())[:, None, :])   # (M, 1, H)
        for k in ("u_mean", "u_std", "y_mean", "y_std", "s_mean", "s_std"):
            v = stack(lambda m: torch.as_tensor(np.asarray(m.norm[k], float).reshape(-1)))
            self.register_buffer(k, v[:, None, :])                     # (M, 1, d)
        D = int(s0["branch_dim"]) // self.H                            # 5 = [P, X, Y, Vx, Vy]
        if D != 5:
            raise ValueError("branch rows must be [P, X, Y, Vx, Vy]")
        pidx = torch.arange(self.H) * D
        A = self.bW0[:, pidx, :] / self.u_std[:, 0, pidx][:, :, None]  # (M, Nh, width): dpre1 / dP
        self.register_buffer("A", A)
        mask = torch.ones(self.H * D, dtype=torch.bool)
        mask[pidx] = False
        self.register_buffer("rest_idx", torch.nonzero(mask).reshape(-1))
        self.register_buffer("p_idx", pidx)
        # buffers of the folded evaluation (prepare), arranged for plain batched matrix products
        ri = self.rest_idx
        self.register_buffer("um_rest", self.u_mean[:, :, ri].clone())
        self.register_buffer("us_rest", self.u_std[:, :, ri].clone())
        self.register_buffer("W0_rest", self.bW0[:, ri, :].clone())
        self.register_buffer("c0", self.bb0 - torch.matmul(self.u_mean[:, :, pidx] / self.u_std[:, :, pidx],
                                                           self.bW0[:, pidx, :]))
        W2 = self.bW2.reshape(self.M, self.width, self.H, self.p)       # [j, h, q] = W2[j, h p + q]
        self.register_buffer("W2_fold", W2.reshape(self.M, self.width * self.H, self.p).contiguous())
        self.register_buffer("b2_fold", self.bb2.reshape(self.M, self.H, self.p).contiguous())

    @classmethod
    def from_names(cls, names, device="cpu"):
        from ..models.registry import model_dir
        from ..models.store import Surrogate
        return cls([Surrogate(model_dir(n), device="cpu") for n in names], name="+".join(names)).to(device)

    @property
    def trunk(self) -> str:
        return self.spec.get("trunk", "temps")

    def act(self, x):
        return ACT[self.act_name](x)

    # ------------------------------------------------------------ plain batched forward (training)
    def members_t(self, U: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """(M, n, Nh) member predictions in K; U (n, Nh, 5), Y (n, trunk_dim)."""
        n = U.shape[0]
        u = (U.reshape(1, n, -1) - self.u_mean) / self.u_std
        y = (Y.reshape(1, n, -1) - self.y_mean) / self.y_std
        h = self.act(torch.matmul(u, self.bW0) + self.bb0)
        h = self.act(torch.matmul(h, self.bW1) + self.bb1)
        B = (torch.matmul(h, self.bW2) + self.bb2).reshape(self.M, n, self.H, self.p)
        t = self.act(torch.matmul(y, self.tW0) + self.tb0)
        t = self.act(torch.matmul(t, self.tW1) + self.tb1)
        T = torch.matmul(t, self.tW2) + self.tb2                       # (M, n, p)
        s = torch.einsum("mnhp,mnp->mnh", B, T) + self.bias
        return s * self.s_std + self.s_mean

    def forward_t(self, U: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        return self.members_t(U, Y).mean(0)

    def predict(self, U, Y) -> np.ndarray:
        dt = self.bW0.dtype
        with torch.no_grad():
            return self.forward_t(torch.as_tensor(np.asarray(U), dtype=dt),
                                  torch.as_tensor(np.asarray(Y), dtype=dt)).cpu().numpy()

    # ------------------------------------------------------------ folded evaluation (filter)
    def prepare(self, y: torch.Tensor, rows: torch.Tensor):
        """Plan-independent parts for states (y (n, d), rows (n, Nh, 4)):
        c (M, n, w) first-layer pre-activation at P = 0, Weff (M, n, w, Nh), beff (M, n, 1, Nh).
        Written with batched matrix products only (fast export to ONNX)."""
        n = y.shape[0]
        r = rows.reshape(1, n, -1)                                     # [X, Y, Vx, Vy] per step
        c = torch.matmul((r - self.um_rest) / self.us_rest, self.W0_rest) + self.c0
        yz = (y.reshape(1, n, -1) - self.y_mean) / self.y_std
        t = self.act(torch.matmul(yz, self.tW0) + self.tb0)
        t = self.act(torch.matmul(t, self.tW1) + self.tb1)
        T = torch.matmul(t, self.tW2) + self.tb2                       # (M, n, p)
        Tt = T.transpose(1, 2)                                         # (M, p, n)
        Weff = torch.matmul(self.W2_fold, Tt).reshape(self.M, self.width, self.H, n).permute(0, 3, 1, 2)
        beff = (torch.matmul(self.b2_fold, Tt).permute(0, 2, 1) + self.bias)[:, :, None, :]   # (M, n, 1, Nh)
        return c, Weff, beff

    def eval_scaled(self, prep, AP: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Ensemble mean (n, K, Nh) of the plans lam_k * P; AP = A P (M, n, w); lam (K,) or (n, K)."""
        c, Weff, beff = prep
        lam = lam.reshape(1, 1, -1, 1) if lam.dim() == 1 else lam[None, :, :, None]
        pre = c[:, :, None, :] + lam * AP[:, :, None, :]               # (M, n, K, w)
        M, n, K, w = pre.shape
        h = self.act(pre).reshape(M, n * K, w)                         # (M, n K, w) x (M, w, w): no broadcast copy
        h = self.act(torch.matmul(h, self.bW1) + self.bb1).reshape(M, n, K, w)   # of the weights per state (fix 19 Nov)
        s = torch.matmul(h, Weff) + beff                               # (M, n, K, Nh)
        return (s * self.s_std[:, None] + self.s_mean[:, None]).mean(0)

    def plan_AP(self, P: torch.Tensor) -> torch.Tensor:
        return torch.matmul(P[None], self.A)                           # (M, n, w)


def _ub(T_upper_mpc, like):
    return torch.as_tensor(T_upper_mpc, dtype=like.dtype, device=like.device)


def grid_filter(ens: BatchedEnsemble, P, y, rows, T_upper_mpc, n_grid: int = N_GRID, need_T: bool = True):
    """(filtered plan, lambda, T_hat of the filtered plan); one batched evaluation of 17 scalings."""
    prep = ens.prepare(y, rows)
    lam = torch.arange(n_grid + 1, dtype=P.dtype, device=P.device) / n_grid
    T = ens.eval_scaled(prep, ens.plan_AP(P), lam)                     # (n, K, Nh)
    ok = (T <= _ub(T_upper_mpc, T)).all(-1)                            # (n, K)
    j = torch.arange(n_grid + 1, device=P.device)
    score = torch.where(ok & (j >= 1), j, torch.zeros_like(j))
    idx = score.argmax(-1)                                             # largest feasible j, else 0
    lam_sel = idx.to(P.dtype) / n_grid
    Tf = torch.gather(T, 1, idx.reshape(-1, 1, 1).expand(-1, 1, T.shape[-1]))[:, 0] if need_T else None
    return P * lam_sel[:, None], lam_sel, Tf


def bisect_filter(ens: BatchedEnsemble, P, y, rows, T_upper_mpc, n_bisect: int = 4, need_T: bool = True):
    """The v3 safety filter (lmpc/policy/policy.py) on the batched ensemble: 6 sequential evaluations."""
    prep = ens.prepare(y, rows)
    AP = ens.plan_AP(P)
    n = P.shape[0]
    one = torch.ones(n, 1, dtype=P.dtype, device=P.device)
    T1 = ens.eval_scaled(prep, AP, one)[:, 0]
    ub = _ub(T_upper_mpc, T1)
    ok1 = (T1 <= ub).all(dim=1)
    lo = torch.zeros(n, dtype=P.dtype, device=P.device)
    hi = torch.ones_like(lo)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        Tm = ens.eval_scaled(prep, AP, mid[:, None])[:, 0]
        okm = (Tm <= ub).all(dim=1)
        lo = torch.where(okm, mid, lo)
        hi = torch.where(okm, hi, mid)
    lam = torch.where(ok1, torch.ones_like(lo), lo)
    Tf = ens.eval_scaled(prep, AP, lam[:, None])[:, 0] if need_T else None
    return P * lam[:, None], lam, Tf


def two_stage_filter(ens: BatchedEnsemble, P, y, rows, T_upper_mpc, n_grid: int = N_GRID, need_T: bool = True):
    """Same result as grid_filter when the predicted temperatures increase with lambda, with 7
    instead of 17 scalings in two sequential batched calls: stage 1 tests lambda in {4, 8, 12, 16}/16;
    stage 2 tests the 3 interior grid points of the bracket below the smallest infeasible stage-1 value
    (or of [12, 16)/16 if 4/16 .. 12/16 are all feasible). lambda = 1 if the plan is feasible, otherwise
    the largest feasible tested grid point, otherwise 0. With need_T the filtered plan's prediction is
    evaluated once more for the logs (not needed to decide the power)."""
    q = n_grid // 4
    prep = ens.prepare(y, rows)
    AP = ens.plan_AP(P)
    n = P.shape[0]
    j1 = torch.arange(1, 5, device=P.device) * q                       # 4, 8, 12, 16
    T1 = ens.eval_scaled(prep, AP, j1.to(P.dtype) / n_grid)            # (n, 4, Nh)
    ub = _ub(T_upper_mpc, T1)
    ok1 = (T1 <= ub).all(-1)                                           # (n, 4)
    o = ok1.to(torch.int64)
    nfeas = o[:, 0] + o[:, 0] * o[:, 1] + o[:, 0] * o[:, 1] * o[:, 2]   # leading feasible count among 4, 8, 12
    base = nfeas * q                                                   # bracket [base, base + q)
    j2 = base[:, None] + torch.arange(1, q, device=P.device)[None]     # (n, 3)
    T2 = ens.eval_scaled(prep, AP, j2.to(P.dtype) / n_grid)
    ok2 = (T2 <= ub).all(-1)
    s1 = torch.where(ok1[:, :3], j1[None, :3].expand(n, 3), torch.zeros_like(j2))
    s2 = torch.where(ok2, j2, torch.zeros_like(j2))
    best = torch.maximum(s1.max(1).values, s2.max(1).values)
    best = torch.where(ok1[:, 3], torch.full_like(best, n_grid), best)
    lam = best.to(P.dtype) / n_grid
    Tf = ens.eval_scaled(prep, AP, lam[:, None])[:, 0] if need_T else None
    return P * lam[:, None], lam, Tf


def _chunked(fn):
    """Apply a filter to at most FILTER_CHUNK states at a time (states are independent)."""
    def wrap(ens, P, y, rows, T_upper_mpc, *args, **kw):
        n = P.shape[0]
        ch = int(getattr(ens, "filter_chunk", FILTER_CHUNK))          # O7: smaller chunks for the TiDE ensemble
        if n <= ch:
            return fn(ens, P, y, rows, T_upper_mpc, *args, **kw)
        outs = [fn(ens, P[i:i + ch], y[i:i + ch], rows[i:i + ch], T_upper_mpc, *args, **kw)
                for i in range(0, n, ch)]
        Tf = torch.cat([o[2] for o in outs]) if outs[0][2] is not None else None
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs]), Tf
    wrap.__name__, wrap.__doc__, wrap.unchunked = fn.__name__, fn.__doc__, fn
    return wrap


grid_filter = _chunked(grid_filter)
two_stage_filter = _chunked(two_stage_filter)
bisect_filter = _chunked(bisect_filter)
FILTERS = {"grid": grid_filter, "two_stage": two_stage_filter, "bisect": bisect_filter}


class DeployedController(nn.Module):
    """features -> policy -> filter -> (applied power P_0, filtered plan, lambda); batch 1 at run time.
    filt: 'grid' | 'two_stage' | 'bisect' | 'none'. The prediction of the applied plan is not part of
    the decision and is computed outside (closed-loop logs), so the timing covers the decision only."""

    def __init__(self, feats, net, ens: BatchedEnsemble, T_upper_mpc, filt: str = "grid"):
        super().__init__()
        if filt not in ("grid", "two_stage", "bisect", "none"):
            raise ValueError(filt)
        self.feats, self.net, self.ens, self.filt = feats, net, ens, filt
        self.register_buffer("T_upper_mpc", torch.as_tensor(np.asarray(T_upper_mpc, float), dtype=feats.y_mean.dtype))

    def forward(self, y, rows, p_prev):
        P = self.net(self.feats(y, rows, p_prev))
        if self.filt == "none":
            return P[:, 0], P, torch.ones_like(P[:, 0])
        Pf, lam, _ = FILTERS[self.filt](self.ens, P, y, rows, self.T_upper_mpc, need_T=False)
        return Pf[:, 0], Pf, lam
