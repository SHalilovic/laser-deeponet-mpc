"""Option O7: the TiDE ensemble (tide_L10_s0..s4) with stacked weights for the policy, its filter and the
deployed controller; the counterpart of BatchedEnsemble (lmpc/policy/ensemble_policy.py) for TiDE members.

members_t(U, yh) is the members' forward pass (lmpc/models/tide.py TiDE, inputs rebuilt by
lmpc/models/history.py tide_from_trunk) written with stacked weights; the prediction is the plain mean of
the members in K (as EnsembleSurrogate). The filter interface (prepare, plan_AP, eval_scaled) evaluates
the scaled plans lambda_k * P directly (no folding: TiDE is not affine in the plan after its first layer);
the look-back part of the feature projection, which does not depend on the plan, is computed once per
state in prepare(). filter_chunk bounds the memory of one filter call (results do not depend on it).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from ..models.history import TRUNK, split_trunk


class BatchedTiDE(nn.Module):
    kind = "tide"
    filter_chunk = 256

    def __init__(self, members: Sequence, name: str = "tide ensemble"):
        super().__init__()
        if len(members) < 2:
            raise ValueError("an ensemble needs at least two members")
        m0 = members[0]
        for m in members:
            if m.kind != "tide" or m.L != m0.L or m.Nh != m0.Nh or m.spec != m0.spec:
                raise ValueError("members must be TiDEs with the same specification")
        self.name, self.M, self.L, self.Nh = name, len(members), int(m0.L), int(m0.Nh)
        self.spec = dict(m0.spec)
        self.norm = {k: np.asarray(v) for k, v in m0.norm.items()}          # policy feature scaling only
        self.meta = dict(ensemble=[str(m.folder) for m in members])
        self.member_names = [m.folder.name for m in members]
        sds = [{k: v.detach().double() for k, v in m.model.state_dict().items()} for m in members]
        self.layers = sorted({k.rsplit(".", 1)[0] for k in sds[0] if k.endswith(".weight")})
        for lay in self.layers:
            key = lay.replace(".", "_")
            self.register_buffer(f"W_{key}", torch.stack([sd[f"{lay}.weight"].T.contiguous() for sd in sds]))   # (M, in, out)
            self.register_buffer(f"b_{key}", torch.stack([sd[f"{lay}.bias"] for sd in sds])[:, None, :])         # (M, 1, out)
        st = lambda k: torch.stack([torch.as_tensor(np.asarray(m.tnorm[k], float).reshape(-1)) for m in members])
        self.register_buffer("t_mean", st("t_mean")[:, :, None])           # (M, 1, 1)
        self.register_buffer("t_std", st("t_std")[:, :, None])
        self.register_buffer("c_mean", st("c_mean")[:, None, None, :])     # (M, 1, 1, 6)
        self.register_buffer("c_std", st("c_std")[:, None, None, :])
        self.n_enc = len({k.split(".")[1] for k in sds[0] if k.startswith("encoders.")})
        self.n_dec = len({k.split(".")[1] for k in sds[0] if k.startswith("decoders.")})

    @classmethod
    def from_names(cls, names, device="cpu"):
        from ..models.loader import load_surrogate
        return cls([load_surrogate(n) for n in names], name="+".join(names)).to(device)

    @property
    def trunk(self) -> str:
        return TRUNK

    # ------------------------------------------------------------ stacked layers
    def lin(self, x, lay):
        """x (M, ..., in) -> (M, ..., out) with the members' weights (no broadcast copy of the weights)."""
        key = lay.replace(".", "_")
        sh = x.shape
        y = torch.matmul(x.reshape(self.M, -1, sh[-1]), getattr(self, f"W_{key}")) + getattr(self, f"b_{key}")
        return y.reshape(*sh[:-1], y.shape[-1])

    def rb(self, x, pre):
        return self.lin(torch.relu(self.lin(x, f"{pre}.dense.0")), f"{pre}.dense.2") + self.lin(x, f"{pre}.skip")

    def _std_inputs(self, y, XLB, cov_lb):
        """Standardized look-back target (M, n, L), look-back covariates (M, n, L, 6), horizon preheat values."""
        x = (XLB[None] - self.t_mean) / self.t_std
        cl = (cov_lb[None] - self.c_mean) / self.c_std
        return x, cl

    def _head(self, x, fc_lb, fc_h):
        """x (M, n, L), fc_lb (M, n, L, tw), fc_h (M, n, Nh, tw) -> member predictions (M, n, Nh) in K."""
        M, n = x.shape[0], x.shape[1]
        e = torch.cat([x, fc_lb.reshape(M, n, -1), fc_h.reshape(M, n, -1)], dim=2)
        for i in range(self.n_enc):
            e = self.rb(e, f"encoders.{i}")
        for i in range(self.n_dec):
            e = self.rb(e, f"decoders.{i}")
        d = e.reshape(M, n, self.Nh, -1)
        td = self.rb(torch.cat([d, fc_h], dim=3), "temporal_decoder")[..., 0]
        skip = self.lin(x, "lookback_skip")
        return (td + skip) * self.t_std + self.t_mean

    def members_t(self, U: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """(M, n, Nh) member predictions in K; U (n, Nh, 5), Y = yh (n, 6 + (L-1) + 6 L)."""
        y, XLB, cov_lb = split_trunk(Y, self.L)
        x, cl = self._std_inputs(y, XLB, cov_lb)
        fut = torch.cat([U, y[:, 1:, None]], dim=2)                        # (n, Nh, 6)
        fh = (fut[None] - self.c_mean) / self.c_std
        return self._head(x, self.rb(cl, "future_cov_projection"), self.rb(fh, "future_cov_projection"))

    def forward_t(self, U, Y):
        return self.members_t(U, Y).mean(0)

    def predict(self, U, Y) -> np.ndarray:
        dt = self.t_mean.dtype
        with torch.no_grad():
            return self.forward_t(torch.as_tensor(np.asarray(U), dtype=dt), torch.as_tensor(np.asarray(Y), dtype=dt)).cpu().numpy()

    # ------------------------------------------------------------ filter interface (lmpc/policy/ensemble_policy.py)
    def prepare(self, y: torch.Tensor, rows: torch.Tensor):
        """Plan-independent parts for states (yh (n, d), rows (n, Nh, 4))."""
        yy, XLB, cov_lb = split_trunk(y, self.L)
        x, cl = self._std_inputs(yy, XLB, cov_lb)
        return dict(x=x, fc_lb=self.rb(cl, "future_cov_projection"), rows=rows, pre=yy[:, 1:])

    def plan_AP(self, P: torch.Tensor) -> torch.Tensor:
        return P

    def eval_scaled(self, prep, P: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Ensemble mean (n, K, Nh) of the plans lam_k * P; lam (K,) or (n, K)."""
        n = P.shape[0]
        lam = lam.reshape(1, -1).expand(n, -1) if lam.dim() == 1 else lam
        K = lam.shape[1]
        Ps = lam[:, :, None] * P[:, None, :]                               # (n, K, Nh)
        rows = prep["rows"][:, None].expand(n, K, self.Nh, 4)
        pre = prep["pre"][:, None, :, None].expand(n, K, self.Nh, 1)
        fut = torch.cat([Ps[..., None], rows, pre], dim=3).reshape(n * K, self.Nh, 6)
        fh = self.rb((fut[None] - self.c_mean) / self.c_std, "future_cov_projection")
        M = self.M
        x = prep["x"][:, :, None].expand(M, n, K, self.L).reshape(M, n * K, self.L)
        fl = prep["fc_lb"][:, :, None].expand(M, n, K, *prep["fc_lb"].shape[2:]).reshape(M, n * K, *prep["fc_lb"].shape[2:])
        return self._head(x, fl, fh).mean(0).reshape(n, K, self.Nh)
