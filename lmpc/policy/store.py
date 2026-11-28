"""Policy folders (policy.pth, meta.json) and the closed-loop controller of a policy."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ..common import ROOT, write_json
from ..mpc.margins import upper_bounds
from ..models.registry import model_dir
from ..models.store import Surrogate
from .policy import Features, PolicyNet, safety_filter, surrogate_plan


def policy_dir(name: str) -> Path:
    return ROOT / "policies" / name


def save_policy(name, net, meta):
    d = policy_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), d / "policy.pth")
    write_json(d / "meta.json", meta)


def load_policy(name, device="cpu", dtype=torch.float64):
    d = policy_dir(name)
    meta = json.loads((d / "meta.json").read_text())
    sur = Surrogate(model_dir(meta["surrogate"]), device=device, dtype=dtype)
    feats = Features(sur).to(device, dtype)
    net = PolicyNet(feats.dim, sur.Nh, meta["width"], meta["depth"]).to(device, dtype)
    net.load_state_dict(torch.load(d / "policy.pth", map_location=device))
    net.eval()
    return dict(sur=sur, feats=feats, net=net, meta=meta)


def policy_controller(pol, delta, use_filter=True, device="cpu", T_upper=800.0):
    sur, feats, net = pol["sur"], pol["feats"], pol["net"]
    T_up = upper_bounds(T_upper, delta, sur.Nh)
    dt = torch.float64

    def ctrl(k, y_k, rows, p_prev):
        t0 = time.perf_counter()
        with torch.no_grad():
            y = torch.as_tensor(y_k[None], dtype=dt, device=device)
            r = torch.as_tensor(rows[None], dtype=dt, device=device)
            pp = torch.as_tensor([p_prev], dtype=dt, device=device)
            P = net(feats(y, r, pp))
            lam = torch.ones(1, dtype=dt)
            if use_filter:
                P, lam, T = safety_filter(sur, P, y, r, T_up)
            else:
                T = surrogate_plan(sur, P, y, r)
        el = time.perf_counter() - t0
        P = P[0].cpu().numpy()
        return dict(P=float(P[0]), T_pred1=float(T[0, 0]), P_plan=P, T_pred=T[0].cpu().numpy(),
                    lam=float(lam[0]), solve_s=el, iters=0, success=True, fallback=False)
    return ctrl
