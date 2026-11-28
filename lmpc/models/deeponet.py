"""Surrogate models: MS-DeepONet (Revision 0 architecture, selectable activation) and
the LSTM baseline. Layer names and order equal the Revision 0 code, so Revision 0
state dicts load unchanged (branch_net.{0,2,4}, trunk_net.{0,2,4}, bias)."""
from __future__ import annotations

import torch
import torch.nn as nn

ACTIVATIONS = {"silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh, "relu": nn.ReLU}


def mlp(d_in: int, width: int, d_out: int, act: str, depth: int = 2) -> nn.Sequential:
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), ACTIVATIONS[act]()]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class MSDeepONet(nn.Module):
    """One-shot multi-step DeepONet: s_hat = sum_p B(u)[h, p] T(y)[p] + b[h]."""

    def __init__(self, branch_dim: int, trunk_dim: int, p: int = 100, horizon: int = 5,
                 width: int = 128, activation: str = "silu", depth: int = 2):
        super().__init__()
        self.p, self.horizon, self.activation = p, horizon, activation
        self.branch_net = mlp(branch_dim, width, p * horizon, activation, depth)
        self.trunk_net = mlp(trunk_dim, width, p, activation, depth)
        self.bias = nn.Parameter(torch.zeros(horizon))

    def forward(self, u, y):
        B = self.branch_net(u).view(-1, self.horizon, self.p)
        T = self.trunk_net(y)
        return torch.einsum("bhp,bp->bh", B, T) + self.bias


class LSTMBaseline(nn.Module):
    """Trunk -> (h0, c0); LSTM over the branch rows; per-step head (Revision 0 baseline)."""

    def __init__(self, branch_feat: int = 5, trunk_dim: int = 6, hidden: int = 128,
                 layers: int = 2, horizon: int = 5):
        super().__init__()
        self.hidden, self.layers, self.horizon = hidden, layers, horizon
        self.enc_h = nn.Linear(trunk_dim, hidden * layers)
        self.enc_c = nn.Linear(trunk_dim, hidden * layers)
        self.lstm = nn.LSTM(branch_feat, hidden, layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, u, y):
        B = u.shape[0]
        u = u.view(B, self.horizon, -1)
        h0 = self.enc_h(y).view(B, self.layers, self.hidden).transpose(0, 1).contiguous()
        c0 = self.enc_c(y).view(B, self.layers, self.hidden).transpose(0, 1).contiguous()
        out, _ = self.lstm(u, (h0, c0))
        return self.head(out).squeeze(-1)


def build_model(spec: dict) -> nn.Module:
    kind = spec.get("kind", "msdeeponet")
    if kind in ("msdeeponet", "ssar"):
        return MSDeepONet(spec["branch_dim"], spec["trunk_dim"], spec.get("p", 100), spec["horizon"],
                          spec.get("width", 128), spec.get("activation", "silu"))
    if kind == "lstm":
        return LSTMBaseline(5, spec["trunk_dim"], spec.get("hidden", 128), spec.get("layers", 2),
                            spec["horizon"])
    raise ValueError(f"unknown model kind {kind!r}")
