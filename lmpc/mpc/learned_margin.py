"""Learned, path-dependent safety margins (option O4), shared by training and the controller.

Margin of the hard constraint at step k, horizon steps i = 1..Nh:

    m_i(x_k) = max( floor_i , max(0, q_i(x_k) + c_i) )

  floor_i  the constant per-step margins of the O2 ensemble MPC (deployed O2 'ens' calibration),
           so the controller is never less conservative than O2 ens
  q_i(x)   mean of NET_COUNT small networks trained with the pinball loss (tau = 0.95) to predict the
           95 % quantile of the ensemble's under-prediction u_i = T_FDM(k+i | plan_k) - T_hat(k+i | k)
  c_i      split-conformal correction (CQR, Romano et al. 2019): conformal 95 % quantile of
           u_i - q_i(x) on calibration scans the networks never saw; calibrated in closed loop
           (lmpc/mpc/calib_opt.py, mode 'learned')

The networks see only quantities known before the solve, never the power plan, so the margin is a
fixed vector per solve and the NLP keeps its form (bounds T_upper - m_i):
  variant A  the path inputs of the DeepONet: rows [X, Y, Vx, Vy] of the Nh look-ahead steps (20)
             and the trunk input y_k = [T_max(t_k), T(t_k) at the Nh look-ahead positions] (6)
  variant B  A plus the re-entry distance: the smallest distance (mm, clipped at 2 mm) from the
             look-ahead positions xi(t_k) .. xi(t_{k+Nh-1}) to the path positions xi(t_j),
             j = k - REENTRY_FAR .. k - REENTRY_NEAR - 1 (1.1-25 ms before t_k), i.e. how close the
             laser comes back to freshly scanned track
Network: 2 hidden layers of 64 SiLU units, inputs standardized with the training mean/SD,
float64 weights; the forward pass here is plain numpy (identical to the torch training model).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

TAU = 0.95
NET_COUNT = 5
REENTRY_NEAR = 8            # past positions j <= k - 9 (at least 9 steps = 1.1 ms before t_k)
REENTRY_FAR = 200           # and j >= k - 200 (at most 25 ms before t_k)
REENTRY_CAP_MM = 2.0
VARIANTS = {"A": "rows + look-ahead temperatures (DeepONet path inputs)",
            "B": "rows + look-ahead temperatures + re-entry distance"}
TRAIN_SCANS = ("H6x3N2", "H4x2N2", "V5x3N2", "V6x2N4", "S6N3")     # networks are trained on these
CONF_SCANS = ("H5x3N3", "V4x3N2", "S6N4")                          # conformal correction on these only


def reentry_mm(rows: np.ndarray, coords: np.ndarray, k: int) -> float:
    """Smallest distance (mm, <= REENTRY_CAP_MM) from the look-ahead positions rows[:, :2]
    (= coords[k .. k+Nh-1]) to coords[k - REENTRY_FAR .. k - REENTRY_NEAR - 1]."""
    lo, hi = max(0, k - REENTRY_FAR), max(0, k - REENTRY_NEAR)
    if hi <= lo:
        return REENTRY_CAP_MM
    past = np.asarray(coords, float)[lo:hi]
    pos = np.asarray(rows, float)[:, :2]
    d = np.sqrt(((pos[:, None, :] - past[None, :, :]) ** 2).sum(-1)).min()
    return float(min(d * 1e3, REENTRY_CAP_MM))


def features(rows: np.ndarray, y: np.ndarray, variant: str, reentry: Optional[float] = None) -> np.ndarray:
    """Input vector of the margin networks for one step."""
    x = np.concatenate([np.asarray(rows, float).reshape(-1), np.asarray(y, float).reshape(-1)])
    if variant == "B":
        if reentry is None:
            raise ValueError("variant B needs the re-entry distance")
        x = np.append(x, float(reentry))
    elif variant != "A":
        raise ValueError(variant)
    return x


def features_batch(rows: np.ndarray, y: np.ndarray, variant: str, reentry: Optional[np.ndarray] = None) -> np.ndarray:
    X = np.concatenate([np.asarray(rows, float).reshape(len(rows), -1), np.asarray(y, float)], axis=1)
    if variant == "B":
        X = np.concatenate([X, np.asarray(reentry, float)[:, None]], axis=1)
    return X


def silu(z):
    return z / (1.0 + np.exp(-z))


class MarginNet:
    """One network: x -> 5 quantiles (K). Weights from net_s<seed>.npz (keys W0 b0 W1 b1 W2 b2)."""

    def __init__(self, f: Path, x_mean: np.ndarray, x_std: np.ndarray):
        w = np.load(f)
        self.W = [w[f"W{i}"] for i in range(3)]
        self.b = [w[f"b{i}"] for i in range(3)]
        self.x_mean, self.x_std = x_mean, x_std

    def __call__(self, X: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(X) - self.x_mean) / self.x_std
        for i in range(2):
            z = silu(z @ self.W[i] + self.b[i])
        return z @ self.W[2] + self.b[2]


class LearnedMargin:
    """The margin rule of a trained variant (folder models/margin_<variant>)."""

    def __init__(self, folder: Path, c: Sequence[float], floor: Optional[Sequence[float]] = None):
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text())
        self.variant = self.meta["variant"]
        self.x_mean = np.asarray(self.meta["x_mean"], float)
        self.x_std = np.asarray(self.meta["x_std"], float)
        self.nets = [MarginNet(folder / f"net_s{s}.npz", self.x_mean, self.x_std) for s in self.meta["seeds"]]
        self.floor = np.asarray(self.meta["floor_K"] if floor is None else floor, float)
        self.c = np.asarray(c, float)
        self.Nh = len(self.floor)
        if self.c.shape != (self.Nh,):
            raise ValueError(f"c must have {self.Nh} values")

    def qhat(self, X: np.ndarray) -> np.ndarray:
        return np.mean([n(X) for n in self.nets], axis=0)

    def margin_from_q(self, q: np.ndarray, c: Optional[np.ndarray] = None) -> np.ndarray:
        c = self.c if c is None else np.asarray(c, float)
        return np.maximum(self.floor, np.maximum(0.0, q + c))

    def step(self, rows: np.ndarray, y: np.ndarray, coords: np.ndarray, k: int):
        """(margin (Nh,), qhat (Nh,), re-entry distance in mm) at step k."""
        re = reentry_mm(rows, coords, k)
        x = features(rows, y, self.variant, re if self.variant == "B" else None)
        q = self.qhat(x)[0]
        return self.margin_from_q(q), q, re


def margin_folder(root: Path, variant: str) -> Path:
    return Path(root) / "models" / f"margin_{variant}"
