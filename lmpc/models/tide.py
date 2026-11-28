"""TiDE baseline, information-matched (v4 option O6, reviewer point R2.1; fixed 20 Nov 2026).

Architecture: TiDE (Das et al. 2023) exactly as darts' _TideModule (darts 0.41.0,
darts/models/forecasting/tide_model.py), with one target, no past covariates, no static
covariates, future covariates with feature projection, no reversible instance norm. Layer names
and the forward pass are those of darts, so a darts module with copied weights gives the same
output (verification/V6_O6_cpu_2026-11-20/check_tide_vs_darts.py). Hyperparameters: those of the
Revision 0 sweep (Train_TiDE_sweep.py): 2 encoder and 2 decoder layers, decoder_output_dim 16,
hidden_size 128, temporal_width_future 4, temporal_decoder_hidden 64, dropout 0.1, look-back L in
{10, 15, 20}; except use_layer_norm = False (the darts default). With use_layer_norm = True and one
target, the temporal decoder ends with LayerNorm over a single feature, whose output is its bias for
every input: the forecast is then a constant plus the linear look-back skip and ignores all covariates
and the encoder (shown in tests/test_o6.py P30). The Revision 0 TiDE ran in that configuration.

Inputs of the window anchored at frame j (time t_k, k = j + 1; lmpc/data/windows.py convention):
  look-back target   tmax[j-L+1 .. j]                                     (past measurements)
  covariates, L + Nh rows for the target indices n = j-L+1 .. j+Nh:
      [power[n], xi_start[n] (x, y), (positions[n] - xi_start[n]) / dt, preheat[n]]
      xi_start[n] = positions[n-1] (the MS-DeepONet branch row of target n)
      preheat[n] = frames[n-1] at positions[n] for the look-back rows (n <= j, past frames),
                   frames[j] at positions[n] for the horizon rows (n > j) = the MS-DeepONet trunk
  For the horizon rows this is exactly the MS-DeepONet input (branch rows U and look-ahead trunk
  Y[1:]); TiDE additionally sees the past measurements, which the MS-DeepONet does not use.
  No frame after j enters (the Revision 0 TiDE used frames[n-1] also for n > j + 1, i.e. future
  plant states: that leak is removed here; tests check that changing frames after j changes nothing).
  Before the start (n < 0): target T0, power 0, laser at rest at the start point, preheat T0
  (the plate at the initial temperature, laser off). n = 0 uses xi_start[0] = xi(0), extrapolated
  linearly from positions[0], positions[1], and preheat T0 (the initial field).
Training: the protocol of every surrogate (lmpc/models/train.py TRAIN_DEFAULTS: Adam 1e-3, weight
decay 1e-5, batch 1024, ReduceLROnPlateau 0.5 / 100, early stopping 300, at most 5000 epochs,
best-validation checkpoint), MSE on standardized targets (one mean/std for the target series,
per-column mean/std for the covariates, training windows only), split seed = seed, as lstm_s*.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..common import provenance, set_seed
from ..data.windows import DT, nearest_index
from .train import TRAIN_DEFAULTS

FUT_COLS = ("power", "x", "y", "vx", "vy", "preheat")
TIDE_SPEC = dict(num_encoder_layers=2, num_decoder_layers=2, decoder_output_dim=16, hidden_size=128,
                 temporal_width_future=4, temporal_decoder_hidden=64, use_layer_norm=False, dropout=0.1)
L_GRID = (10, 15, 20)
L_MAX = max(L_GRID)
SEEDS = (0, 1, 2)


# ------------------------------------------------------------------------------------ architecture
class ResidualBlock(nn.Module):
    """darts _ResidualBlock: dense (Linear-ReLU-Linear-Dropout) + linear skip, optional LayerNorm."""

    def __init__(self, input_dim, output_dim, hidden_size, dropout, use_layer_norm):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(input_dim, hidden_size), nn.ReLU(), nn.Linear(hidden_size, output_dim),
                                   nn.Dropout(dropout))
        self.skip = nn.Linear(input_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim) if use_layer_norm else None

    def forward(self, x):
        x = self.dense(x) + self.skip(x)
        return self.layer_norm(x) if self.layer_norm is not None else x


class TiDE(nn.Module):
    """darts _TideModule for output_dim = 1, nr_params = 1, past_cov_dim = 0, static_cov_dim = 0.
    forward(x_lookback (n, L), cov (n, L + Nh, fut_dim)) -> (n, Nh), all standardized."""

    def __init__(self, L: int, Nh: int, fut_dim: int = len(FUT_COLS), num_encoder_layers=2, num_decoder_layers=2,
                 decoder_output_dim=16, hidden_size=128, temporal_width_future=4, temporal_decoder_hidden=64,
                 use_layer_norm=True, dropout=0.1):
        super().__init__()
        self.L, self.Nh, self.fut_dim = L, Nh, fut_dim
        tw = temporal_width_future
        rb = lambda i, o, h: ResidualBlock(i, o, h, dropout, use_layer_norm)
        self.future_cov_projection = rb(fut_dim, tw, hidden_size)          # temporal_hidden_size_future = hidden
        self.encoders = nn.Sequential(rb(L + (L + Nh) * tw, hidden_size, hidden_size),
                                      *[rb(hidden_size, hidden_size, hidden_size) for _ in range(num_encoder_layers - 1)])
        self.decoders = nn.Sequential(*[rb(hidden_size, hidden_size, hidden_size) for _ in range(num_decoder_layers - 1)],
                                      rb(hidden_size, decoder_output_dim * Nh, hidden_size))
        self.temporal_decoder = rb(decoder_output_dim + tw, 1, temporal_decoder_hidden)
        self.lookback_skip = nn.Linear(L, Nh)

    def forward(self, x_lb: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        n = x_lb.shape[0]
        fc = self.future_cov_projection(cov)                                # (n, L + Nh, tw)
        enc = torch.cat([x_lb, fc.flatten(start_dim=1)], dim=1)             # darts order: lookback, (past), future
        dec = self.decoders(self.encoders(enc)).view(n, self.Nh, -1)
        td = self.temporal_decoder(torch.cat([dec, fc[:, -self.Nh:, :]], dim=2))   # (n, Nh, 1)
        skip = self.lookback_skip(x_lb[:, None, :]).transpose(1, 2)        # (n, Nh, 1)
        return (td + skip.reshape_as(td))[..., 0]


# ------------------------------------------------------------------------------------ inputs
def run_series(run: dict, T0: float, dt: float = DT) -> Dict[str, np.ndarray]:
    """Per-step series of one run (index n = target frame): power, xi_start (x, y), velocity,
    past-frame preheat frames[n-1](positions[n]) (n = 0: T0), tmax; and the pixel indices."""
    pos = np.asarray(run["positions"], float)
    xi0 = pos[0] - (pos[1] - pos[0])                                        # xi(0), linear extrapolation
    start = np.vstack([xi0, pos[:-1]])
    ix = nearest_index(np.asarray(run["x_pix"]), pos[:, 0])
    iy = nearest_index(np.asarray(run["y_pix"]), pos[:, 1])
    fr = run["frames"]
    N = len(pos)
    pre = np.empty(N)
    pre[0] = T0
    pre[1:] = fr[np.arange(N - 1), ix[1:], iy[1:]]
    return dict(power=np.asarray(run["power"], float), start=start, vel=(pos - start) / dt, preheat=pre,
                tmax=np.asarray(run["tmax"], float), ix=ix, iy=iy)


def tide_inputs(run: dict, anchors: Sequence[int], L: int, Nh: int, T0: float, dt: float = DT):
    """(XLB (n, L), COV (n, L + Nh, 6), S (n, Nh)) for the given anchors (see the module doc)."""
    s = run_series(run, T0, dt)
    a = np.asarray(anchors, int)
    N = len(s["tmax"])
    if len(a) and a.max() + Nh > N - 1:
        raise ValueError("window exceeds the trajectory")
    lb = a[:, None] + np.arange(-L + 1, 1)[None, :]                        # (n, L) look-back indices
    fut = a[:, None] + np.arange(1, Nh + 1)[None, :]                       # (n, Nh) horizon indices
    pad = lb < 0
    lbc = np.clip(lb, 0, None)
    XLB = np.where(pad, T0, s["tmax"][lbc])
    hist = np.stack([np.where(pad, 0.0, s["power"][lbc]),
                     np.where(pad, s["start"][0, 0], s["start"][lbc, 0]),
                     np.where(pad, s["start"][0, 1], s["start"][lbc, 1]),
                     np.where(pad, 0.0, s["vel"][lbc, 0]),
                     np.where(pad, 0.0, s["vel"][lbc, 1]),
                     np.where(pad, T0, s["preheat"][lbc])], axis=-1)        # (n, L, 6)
    look = run["frames"][a[:, None], s["ix"][fut], s["iy"][fut]].astype(float)   # frames[j] at positions[j+i]
    futc = np.stack([s["power"][fut], s["start"][fut, 0], s["start"][fut, 1], s["vel"][fut, 0], s["vel"][fut, 1],
                     look], axis=-1)                                        # (n, Nh, 6)
    return XLB, np.concatenate([hist, futc], axis=1), s["tmax"][fut]


# ------------------------------------------------------------------------------------ training
def tide_norm(XLB, COV, S) -> Dict[str, np.ndarray]:
    m = float(S.mean()); sd = float(S.std()) + 1e-6
    C = COV.reshape(-1, COV.shape[-1])
    return dict(t_mean=np.array(m), t_std=np.array(sd), c_mean=C.mean(0), c_std=C.std(0) + 1e-6)


def _std(norm, XLB, COV, S=None):
    out = [(XLB - norm["t_mean"]) / norm["t_std"], (COV - norm["c_mean"]) / norm["c_std"]]
    if S is not None:
        out.append((S - norm["t_mean"]) / norm["t_std"])
    return out


class TiDESurrogate:
    """Trained TiDE (folder with model.pth, norm.npz, meta.json); predict(XLB, COV) in K."""

    def __init__(self, folder, device="cpu", dtype=torch.float64):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        sp = self.meta["spec"]
        self.L, self.Nh = int(sp["L"]), int(sp["Nh"])
        self.model = TiDE(self.L, self.Nh, **{k: sp[k] for k in TIDE_SPEC}).to(device, dtype)
        self.model.load_state_dict(torch.load(self.folder / "model.pth", map_location=device))
        self.model.eval()
        with np.load(self.folder / "norm.npz") as z:
            self.norm = {k: z[k] for k in z.files}
        self.device, self.dtype = device, dtype

    def predict(self, XLB, COV) -> np.ndarray:
        x, c = _std(self.norm, np.asarray(XLB, float), np.asarray(COV, float))
        t = lambda a: torch.as_tensor(a, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            out = torch.cat([self.model(t(x[i:i + 8192]), t(c[i:i + 8192])) for i in range(0, len(x), 8192)])
        return out.cpu().numpy() * float(self.norm["t_std"]) + float(self.norm["t_mean"])


def train_tide(data: dict, train_runs, val_runs, L: int, out_dir, seed: int, device="cuda",
               train_cfg: Optional[dict] = None, log_every: int = 50) -> dict:
    """data: arrays of tide_inputs for all S1 windows with L_MAX look-back (XLB, COV, S, run);
    the last L look-back steps (and covariate rows) are used."""
    tc = dict(TRAIN_DEFAULTS, **(train_cfg or {}))
    set_seed(seed)
    Lm = data["XLB"].shape[1]
    XLB, COV, S, run = data["XLB"][:, Lm - L:], data["COV"][:, Lm - L:], data["S"], data["run"]
    tr = np.where(np.isin(run, np.asarray(train_runs)))[0]
    va = np.where(np.isin(run, np.asarray(val_runs)))[0]
    norm = tide_norm(XLB[tr], COV[tr], S[tr])
    dev = torch.device(device)
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    Xtr, Ctr, Str = map(f32, _std(norm, XLB[tr], COV[tr], S[tr]))
    Xva, Cva, Sva = map(f32, _std(norm, XLB[va], COV[va], S[va]))
    Nh = S.shape[1]
    model = TiDE(L, Nh, **TIDE_SPEC).to(dev, torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=tc["plateau_factor"],
                                                       patience=tc["plateau_patience"])
    crit = nn.MSELoss()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tr, bs = len(Str), tc["batch"]
    best, best_state, best_epoch, since, curve = math.inf, None, -1, 0, []
    t0 = time.time()
    t_best = t0
    for ep in range(tc["max_epochs"]):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).to(dev)
        tl = 0.0
        for b0 in range(0, n_tr, bs):
            ii = perm[b0:b0 + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr[ii], Ctr[ii]), Str[ii])
            loss.backward()
            opt.step()
            tl += loss.item() * len(ii)
        model.eval()
        with torch.no_grad():
            vl = sum(((model(Xva[i:i + 8192], Cva[i:i + 8192]) - Sva[i:i + 8192]) ** 2).sum().item()
                     for i in range(0, len(Sva), 8192)) / Sva.numel()
        sched.step(vl)
        curve.append((ep + 1, tl / n_tr, vl, opt.param_groups[0]["lr"]))
        if vl < best - tc["min_delta"]:
            best, best_epoch, since, t_best = vl, ep + 1, 0, time.time()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if log_every and (ep + 1) % log_every == 0:
            print(f"    L={L} s{seed} epoch {ep + 1:5d} train {tl / n_tr:.6f} val {vl:.6f} best {best:.6f} "
                  f"(epoch {best_epoch}) lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        if tc["patience"] and since >= tc["patience"]:
            break
    wall = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    metrics = {}
    with torch.no_grad():
        for name, (X_, C_, S_) in (("train", (Xtr, Ctr, Str)), ("val", (Xva, Cva, Sva))):
            pred = torch.cat([model(X_[i:i + 8192], C_[i:i + 8192]) for i in range(0, len(S_), 8192)])
            err = ((pred - S_) * float(norm["t_std"])).cpu().numpy()
            metrics[name] = dict(rmse_horizon_K=float(np.sqrt(np.mean(err ** 2))),
                                 rmse_per_step_K=np.sqrt(np.mean(err ** 2, axis=0)).tolist(), n_windows=int(len(err)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / "model.pth")
    np.savez(out_dir / "norm.npz", **norm)
    np.savetxt(out_dir / "curve.csv", np.array(curve), delimiter=",", header="epoch,train_mse,val_mse,lr", comments="")
    meta = dict(status="done", kind="tide", spec=dict(L=L, Nh=Nh, fut_cols=list(FUT_COLS), **TIDE_SPEC), seed=seed,
                train=tc, train_runs=list(map(int, train_runs)), val_runs=list(map(int, val_runs)),
                best_epoch=best_epoch, epochs_run=len(curve), best_val_mse_std=best, metrics=metrics, wall_s=wall,
                time_to_best_s=t_best - t0, n_parameters=int(sum(p.numel() for p in model.parameters())),
                device=str(dev), provenance=provenance())
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ------------------------------------------------------------------------------------ O7: TiDE as f(U, yh)
HIST_NORM = "hist_norm.npz"      # policy-feature statistics of (U, yh) on the model's training windows (option O7)


class TiDEHist:
    """A trained TiDE as a surrogate of the MS-DeepONet interface (option O7, lmpc/models/history.py):
    forward_t(U (n, Nh, 5), yh (n, 6 + (L-1) + 6 L)) -> (n, Nh) in K, with the TiDE inputs rebuilt from
    (U, yh) (tide_from_trunk). The predictions equal TiDESurrogate.predict(XLB, COV) (test P35).
    norm (u_*, y_*, s_*) = statistics of the model's training windows in the MS-DeepONet layout, used only
    by the policy features (lmpc/policy/policy.py Features); written by scripts/o7_models.py."""
    kind = "tide"

    def __init__(self, folder, device="cpu", dtype=torch.float64):
        from .history import TRUNK, hist_dim
        base = TiDESurrogate(folder, device=device, dtype=dtype)
        self.folder, self.meta, self.L, self.Nh = base.folder, base.meta, base.L, base.Nh
        self.model = base.model
        self.model.requires_grad_(False)
        self.tnorm = base.norm
        self.spec = dict(kind="tide", trunk=TRUNK, trunk_dim=hist_dim(self.L), branch_dim=5 * self.Nh, horizon=self.Nh,
                         L=self.L, **{k: self.meta["spec"][k] for k in TIDE_SPEC})
        f = self.folder / HIST_NORM
        if f.exists():
            with np.load(f) as z:
                self.norm = {k: z[k] for k in z.files}
        else:
            self.norm = None
        self.device, self.dtype = torch.device(device), dtype
        self.t = {k: torch.as_tensor(np.asarray(v, float), device=self.device, dtype=dtype) for k, v in self.tnorm.items()}

    @property
    def trunk(self) -> str:
        return self.spec["trunk"]

    def forward_t(self, U: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        from .history import tide_from_trunk
        XLB, COV = tide_from_trunk(U, Y, self.L)
        t = self.t
        out = self.model((XLB - t["t_mean"]) / t["t_std"], (COV - t["c_mean"]) / t["c_std"])
        return out * t["t_std"] + t["t_mean"]

    def predict(self, U, Y) -> np.ndarray:
        U = torch.as_tensor(np.asarray(U, float), device=self.device, dtype=self.dtype)
        Y = torch.as_tensor(np.asarray(Y, float), device=self.device, dtype=self.dtype)
        with torch.no_grad():
            return torch.cat([self.forward_t(U[i:i + 8192], Y[i:i + 8192]) for i in range(0, len(U), 8192)]).cpu().numpy()
