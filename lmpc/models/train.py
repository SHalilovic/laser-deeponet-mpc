"""Training of the surrogates (implementation strategy WP5).

Protocol (same for every model; Revision 0 settings, fixed for Revision 1):
  Adam, learning rate 1e-3, weight decay 1e-5, batch 1024, MSE on standardized targets,
  ReduceLROnPlateau(factor 0.5, patience 100) on the validation loss,
  early stopping after `patience` epochs without improvement (default 300, as in the
  Revision 0 ablation and baseline trainers), at most `max_epochs` (default 5000),
  best-validation checkpoint.
Splits are at the trajectory level (lmpc.data.windows.stratified_run_split); the
standardization statistics come from the training runs only. The split seed is also
the initialization seed. The whole data set stays on the device (no DataLoader); the
shuffling is the same as DataLoader(shuffle=True) with a seeded generator.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..common import provenance, set_seed
from .deeponet import build_model
from .store import save_model

TRAIN_DEFAULTS = dict(lr=1e-3, weight_decay=1e-5, batch=1024, plateau_factor=0.5, plateau_patience=100,
                      max_epochs=5000, patience=300, min_delta=1e-7)


def arrays_for(kind: str, W: dict, idx: np.ndarray):
    """Model inputs for window indices idx: (u, y, s) as numpy arrays (unnormalized)."""
    U, Y, S = W["U"][idx], W["Y"][idx], W["S"][idx]
    if kind == "msdeeponet":
        return U.reshape(len(idx), -1), Y, S
    if kind == "ssar":
        return U[:, 0, :], Y[:, :1], S[:, :1]
    if kind == "lstm":
        return U, Y, S
    raise ValueError(kind)


def norm_from(kind: str, u, y, s) -> Dict[str, np.ndarray]:
    if kind == "lstm":
        uf = u.reshape(-1, u.shape[-1])
        um, us = uf.mean(0), uf.std(0) + 1e-6
    else:
        um, us = u.mean(0), u.std(0) + 1e-6
    return dict(u_mean=um, u_std=us, y_mean=y.mean(0), y_std=y.std(0) + 1e-6,
                s_mean=s.mean(0), s_std=s.std(0) + 1e-6)


def _apply(norm, u, y, s):
    return ((u - norm["u_mean"]) / norm["u_std"], (y - norm["y_mean"]) / norm["y_std"],
            (s - norm["s_mean"]) / norm["s_std"])


def train_model(W: dict, train_runs: Sequence[int], val_runs: Sequence[int], spec: dict,
                out_dir, seed: int, device: str = "cuda", train_cfg: Optional[dict] = None,
                extra_meta: Optional[dict] = None, log_every: int = 50) -> dict:
    """Train one model on windows W (dict with U, Y, S, run) and save it to out_dir."""
    tc = dict(TRAIN_DEFAULTS, **(train_cfg or {}))
    set_seed(seed)
    kind = spec.get("kind", "msdeeponet")
    run = W["run"]
    tr_idx = np.where(np.isin(run, np.asarray(train_runs)))[0]
    va_idx = np.where(np.isin(run, np.asarray(val_runs)))[0]
    u_tr, y_tr, s_tr = arrays_for(kind, W, tr_idx)
    u_va, y_va, s_va = arrays_for(kind, W, va_idx)
    norm = norm_from(kind, u_tr, y_tr, s_tr)
    dev = torch.device(device)
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    Utr, Ytr, Str = map(f32, _apply(norm, u_tr, y_tr, s_tr))
    Uva, Yva, Sva = map(f32, _apply(norm, u_va, y_va, s_va))

    spec = dict(spec)
    spec.setdefault("branch_dim", int(np.prod(u_tr.shape[1:])) if kind != "lstm" else 5)
    spec.setdefault("trunk_dim", int(y_tr.shape[1]))
    spec.setdefault("horizon", int(s_tr.shape[1]))
    model = build_model(spec).to(dev, torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=tc["plateau_factor"],
                                                       patience=tc["plateau_patience"])
    crit = nn.MSELoss()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tr, bs = len(Str), tc["batch"]
    best, best_state, best_epoch, since = math.inf, None, -1, 0
    curve = []
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    t_best = t0
    for ep in range(tc["max_epochs"]):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).to(dev)
        tl = 0.0
        for b0 in range(0, n_tr, bs):
            ii = perm[b0:b0 + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Utr[ii], Ytr[ii]), Str[ii])
            loss.backward()
            opt.step()
            tl += loss.item() * len(ii)
        model.eval()
        with torch.no_grad():
            vl = sum(((model(Uva[i:i + 8192], Yva[i:i + 8192]) - Sva[i:i + 8192]) ** 2).sum().item()
                     for i in range(0, len(Sva), 8192)) / Sva.numel()
        sched.step(vl)
        curve.append((ep + 1, tl / n_tr, vl, opt.param_groups[0]["lr"]))
        if vl < best - tc["min_delta"]:
            best, best_epoch, since = vl, ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            t_best = time.time()
        else:
            since += 1
        if log_every and (ep + 1) % log_every == 0:
            print(f"    epoch {ep + 1:5d} train {tl / n_tr:.6f} val {vl:.6f} best {best:.6f} "
                  f"(epoch {best_epoch}) lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        if tc["patience"] and since >= tc["patience"]:
            break
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    metrics = {}
    with torch.no_grad():
        for name, (U_, Y_, S_) in (("train", (Utr, Ytr, Str)), ("val", (Uva, Yva, Sva))):
            pred = torch.cat([model(U_[i:i + 8192], Y_[i:i + 8192]) for i in range(0, len(S_), 8192)])
            err = ((pred - S_) * torch.as_tensor(norm["s_std"], dtype=torch.float32, device=dev)).cpu().numpy()
            metrics[name] = dict(rmse_horizon_K=float(np.sqrt(np.mean(err ** 2))),
                                 rmse_per_step_K=np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
                                 n_windows=int(len(err)))
    meta = dict(status="done", seed=seed, train=tc, train_runs=list(map(int, train_runs)),
                val_runs=list(map(int, val_runs)), best_epoch=best_epoch, epochs_run=len(curve),
                best_val_mse_std=best, metrics=metrics, wall_s=wall, time_to_best_s=t_best - t0,
                n_parameters=int(sum(p.numel() for p in model.parameters())), device=str(dev),
                provenance=provenance(), **(extra_meta or {}))
    save_model(out_dir, model.cpu(), spec, norm, meta)
    np.savetxt(f"{out_dir}/curve.csv", np.array(curve), delimiter=",",
               header="epoch,train_mse,val_mse,lr", comments="")
    return meta
