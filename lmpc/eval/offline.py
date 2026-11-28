"""Offline (open-loop) evaluation under the blind non-overlapping protocol (Sec. 3.4):
the trajectory is cut into consecutive windows of Nh steps; each window starts from the
true state (FDM field at its first frame) and predicts the next Nh frames' T_max.
Errors are pooled over all predicted steps ("horizon RMSE")."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..data.windows import blind_anchors, build_windows


def trunk_kind(sur) -> str:
    """Window trunk type needed by a surrogate (SS-AR and LSTM use the 'temps' windows)."""
    return sur.trunk if sur.trunk in ("temps", "loc", "both") else "temps"


def temperature_mask(trunk: str, Nh: int) -> np.ndarray:
    """Trunk entries that come from the temperature field (noise study)."""
    if trunk == "temps":
        return np.ones(1 + Nh, bool)
    if trunk == "loc":
        return np.array([True, False, False])
    if trunk == "both":
        return np.array([True, False, False] + [True] * Nh)
    raise ValueError(trunk)


def blind_errors(sur, run: dict, n_pred: int = 320, noise_sigma: float = 0.0,
                 rng: Optional[np.random.Generator] = None):
    """Errors (pred - truth) of shape (n_windows, Nh) on one run, and the windows."""
    Nh = sur.Nh
    tk = trunk_kind(sur)
    N = len(run["tmax"])
    W = build_windows(run["power"], run["positions"], run["frames"], run["tmax"], run["x_pix"],
                      run["y_pix"], Nh=Nh, trunk=tk, anchors=blind_anchors(N, Nh, n_pred))
    Y = W["Y"].copy()
    if noise_sigma > 0:
        rng = rng or np.random.default_rng(0)
        m = temperature_mask(tk, Nh)
        Y[:, m] += rng.normal(0.0, noise_sigma, size=(len(Y), int(m.sum())))
    pred = sur.predict(W["U"], Y)
    return pred - W["S"], W


def metrics(err: np.ndarray) -> dict:
    return dict(rmse_horizon_K=float(np.sqrt(np.mean(err ** 2))),
                rmse_per_step_K=np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
                rmse_1step_K=float(np.sqrt(np.mean(err[:, 0] ** 2))),
                max_abs_K=float(np.max(np.abs(err))), mean_signed_K=float(np.mean(err)),
                n_windows=int(err.shape[0]))
