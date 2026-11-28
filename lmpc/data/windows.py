"""Windows (branch, trunk, target) from simulated trajectories, and run-level splits.

One function builds every window used anywhere in the pipeline (training, offline
evaluation, margin calibration, policy states), so the index convention exists once.

Run arrays (as written by scripts/run_simulations.py):
    power[n]      power applied over control interval n, i.e. [n dt, (n+1) dt]
    positions[n]  laser position at the end of interval n, xi((n+1) dt)
    frames[n]     surface temperatures on the camera pixels at (n+1) dt
    tmax[n]       maximum of frames[n]
Window anchored at frame j (time t_k with k = j + 1), horizon Nh:
    trunk   y = [tmax[j], T_j(xi_{j+1}), ..., T_j(xi_{j+Nh})]          (look-ahead temperatures)
    branch  row i = 1..Nh: [power[j+i], positions[j+i-1], (positions[j+i] - positions[j+i-1]) / dt]
    target  s = tmax[j+1 .. j+Nh]
This is the convention of Prepare_MSDeepONet_Dataset_LookAhead_Trunk_CornerRich.py
(Revision 0, "+1 causal power shift") and of the MPC controller, where at step k the
plant state is at t_k and row i uses the power applied over [t_{k+i-1}, t_{k+i}] and the
position xi(t_{k+i-1}) at the start of that interval.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

DT = 1.25e-4
TRUNK_TYPES = ("temps", "loc", "both", "tmax")


def nearest_index(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index of the nearest grid point (np.argmin, first index on ties, as Revision 0)."""
    values = np.asarray(values, dtype=float)
    return np.abs(grid[None, :] - values.reshape(-1, 1)).argmin(axis=1).reshape(values.shape)


def _wrap_to_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def build_windows(power, positions, frames, tmax, x_pix, y_pix, Nh: int = 5,
                  trunk: str = "temps", stride: int = 1, anchors: Optional[Sequence[int]] = None,
                  dt: float = DT) -> Dict[str, np.ndarray]:
    """All windows of one trajectory. Returns U (n, Nh, 5), Y (n, trunk_dim), S (n, Nh),
    anchor (n,), turn_max_deg (n,), preheat_max (n,), and p_prev (n,) = power[j], the power
    applied over the interval that ends at the window start (the MPC's P_{k-1})."""
    power = np.asarray(power, dtype=float)
    positions = np.asarray(positions, dtype=float)
    tmax = np.asarray(tmax, dtype=float)
    N = len(tmax)
    if anchors is None:
        anchors = np.arange(0, N - Nh, stride)
    anchors = np.asarray(anchors, dtype=int)
    if len(anchors) and anchors.max() + Nh > N - 1:
        raise ValueError("window exceeds the trajectory")
    ix = nearest_index(np.asarray(x_pix), positions[:, 0])
    iy = nearest_index(np.asarray(y_pix), positions[:, 1])
    m = np.arange(1, Nh + 1)
    J = anchors[:, None] + m[None, :]                      # (n, Nh) future frame indices
    look = frames[anchors[:, None], ix[J], iy[J]].astype(float)     # (n, Nh)
    head = tmax[anchors][:, None]
    if trunk in ("loc", "both"):
        f = frames[anchors].reshape(len(anchors), -1)
        a = f.argmax(axis=1)
        jx, jy = np.unravel_index(a, frames.shape[1:])
        head = np.column_stack([tmax[anchors], np.asarray(x_pix)[jx], np.asarray(y_pix)[jy]])
    if trunk == "temps":
        Y = np.column_stack([head, look])
    elif trunk == "loc":
        Y = head
    elif trunk == "both":
        Y = np.column_stack([head, look])
    elif trunk == "tmax":
        Y = head
    else:
        raise ValueError(f"trunk must be one of {TRUNK_TYPES}")
    P = power[J]                                           # (n, Nh)
    cs = positions[J - 1]                                  # (n, Nh, 2)
    ce = positions[J]
    vel = (ce - cs) / dt
    U = np.concatenate([P[..., None], cs, vel], axis=-1)   # (n, Nh, 5)
    S = tmax[J]
    heading = np.arctan2(vel[..., 1], vel[..., 0])
    turn = (np.degrees(np.max(np.abs(_wrap_to_pi(np.diff(heading, axis=1))), axis=1))
            if Nh > 1 else np.zeros(len(anchors)))
    return dict(U=U, Y=Y, S=S, anchor=anchors, turn_max_deg=turn,
                preheat_max=look.max(axis=1) - tmax[anchors], p_prev=power[anchors])


def blind_anchors(N: int, Nh: int, n_pred: Optional[int] = None) -> np.ndarray:
    """Non-overlapping anchors 0, Nh, 2 Nh, ... (offline protocol of Sec. 3.4). With
    n_pred, only anchors whose windows end at or before frame n_pred."""
    last = (N - 1 - Nh) if n_pred is None else (min(n_pred, N - 1) - Nh)
    return np.arange(0, last + 1, Nh)


def load_run(path) -> dict:
    """Run file of scripts/run_simulations.py -> plain arrays + job metadata."""
    import json
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files if k != "meta"}
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    out["meta"] = meta
    return out


def legacy_run_arrays(npz_path) -> dict:
    """Revision 0 raw file (Generate_DeepONet_Data*.py) in the Revision 1 run convention."""
    d = np.load(npz_path, allow_pickle=True)
    surf = d["surface_temps"]
    Nt = surf.shape[0]
    return dict(power=np.asarray(d["power_series"], float)[-Nt:],
                positions=np.asarray(d["path_series"], float)[-Nt:],
                frames=surf, tmax=surf.reshape(Nt, -1).max(1), x_pix=d["x"], y_pix=d["y"])


# ------------------------------------------------------------------ splits
def stratified_run_split(labels: Sequence[tuple], seed: int, val_frac: float = 0.2):
    """Trajectory-level split, stratified by label (e.g. (path_type, profile)).
    Returns (train_idx, val_idx) as sorted lists of run indices."""
    groups = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[tuple(lab)].append(i)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for key in sorted(groups):
        idx = np.array(groups[key])
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        val += idx[:n_val].tolist()
        train += idx[n_val:].tolist()
    return sorted(train), sorted(val)


def normalization(U: np.ndarray, Y: np.ndarray, S: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-feature standardization (Revision 0: std + 1e-6), from training windows only."""
    Uf = U.reshape(len(U), -1)
    return dict(u_mean=Uf.mean(0), u_std=Uf.std(0) + 1e-6, y_mean=Y.mean(0), y_std=Y.std(0) + 1e-6,
                s_mean=S.mean(0), s_std=S.std(0) + 1e-6)


def concat_windows(run_windows: Iterable[dict], run_ids: Iterable[int]) -> dict:
    """Stack per-run window dicts and add the run index of every window."""
    out = defaultdict(list)
    for rid, w in zip(run_ids, run_windows):
        for k, v in w.items():
            out[k].append(v)
        out["run"].append(np.full(len(w["S"]), rid, dtype=int))
    return {k: np.concatenate(v) for k, v in out.items()}
