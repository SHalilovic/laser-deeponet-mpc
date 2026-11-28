"""Past measurements as surrogate input (v4 option O7, 21 Nov 2026, before any O7 run).

Option O6 found that the information-matched TiDE, the only model that sees the past, has about
half the offline error of the MS-DeepONet. O7 puts both history-aware models through the whole
pipeline of the main approach (single-model MPC, ensemble MPC, learned policy with filter):
  TiDE      the O6 TiDE with the selected look-back L = 10 (lmpc/models/tide.py)
  MSD-H     the MS-DeepONet of the paper with the same past inputs appended to its trunk input
Both see exactly the same information: the MS-DeepONet inputs (branch rows U, trunk
y = [T_max(t_k), look-ahead temperatures]) plus the past of the last L steps.

Extended trunk ("temps_hist", HIST_DIM = 6 + (L - 1) + 6 L = 75 for L = 10), window anchored at frame j:
  yh = [ y (6),                                   the MS-DeepONet trunk, y[0] = tmax[j]
         tmax[j-L+1 .. j-1] (L - 1),              past measured peaks (tmax[j] is y[0])
         rows n = j-L+1 .. j, 6 values each:      the TiDE look-back covariates of lmpc/models/tide.py
             [power[n], xi_start[n] (x, y), velocity[n] (x, y), preheat[n]] ]
with the padding of tide_inputs before the start. The TiDE input (XLB, COV) is a rearrangement of
(U, yh): XLB = [yh past peaks, y[0]], COV = [look-back rows; U rows with y[1:] as preheat]
(split_trunk), so both models are surrogates f(U, yh) and enter the MPC, the ensemble, the policy
and the filter unchanged (the trunk is a parameter of the NLP; only the plan depends on the
decision variables).

Closed loop (HistoryBuffer): at step k (anchor j = k - 1) the controller has, from its own past calls,
  y_n (trunk at step n), rows_n (path rows at step n), p_prev_n (power applied over [t_{n-1}, t_n]).
In the run convention of lmpc/data/windows.py (frames[n] at (n+1) dt, positions[n] = xi((n+1) dt),
power[n] over [n dt, (n+1) dt]) the look-back row n = j-L+1 .. j is
  tmax[n]     = y_{n+1}[0]
  power[n]    = p_prev_{n+1}
  xi_start[n] = rows_n[0][:2] (= xi(t_n)) for n >= 1; xi_start[0] = 2 xi(t_1) - xi(t_2) = 2 rows_0[1][:2] - rows_0[2][:2]
  velocity[n] = rows_n[0][2:] for n >= 1; velocity[0] = rows_0[1][2:]
  preheat[n]  = y_n[1] (field at t_n at xi(t_{n+1})) for n >= 1; preheat[0] = T0
which is what tide_inputs builds from the logged run (test P34 compares both on a closed loop).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..data.windows import DT, build_windows
from .tide import tide_inputs

HIST_L = 10                     # look-back of the selected O6 TiDE (results/O6A/tide_selection.json)
TRUNK = "temps_hist"
NCOV = 6


def hist_dim(L: int = HIST_L) -> int:
    return 6 + (L - 1) + NCOV * L


def make_trunk(Y: np.ndarray, XLB: np.ndarray, COV_lb: np.ndarray) -> np.ndarray:
    """yh (n, hist_dim) from the MS-DeepONet trunk Y (n, 6), look-back peaks XLB (n, L) and look-back
    covariate rows COV_lb (n, L, 6); XLB[:, -1] must equal Y[:, 0]."""
    if np.max(np.abs(XLB[:, -1] - Y[:, 0])) > 1e-9:
        raise ValueError("last look-back peak differs from the trunk temperature y[0]")
    n = len(Y)
    return np.concatenate([Y, XLB[:, :-1], COV_lb.reshape(n, -1)], axis=1)


def split_trunk(yh, L: int = HIST_L):
    """(y (n, 6), XLB (n, L), COV_lb (n, L, 6)) from yh; numpy arrays or torch tensors."""
    n = yh.shape[0]
    y = yh[:, :6]
    past = yh[:, 6:6 + L - 1]
    cov = yh[:, 6 + L - 1:6 + L - 1 + NCOV * L].reshape(n, L, NCOV)
    try:
        import torch
        if isinstance(yh, torch.Tensor):
            return y, torch.cat([past, y[:, :1]], dim=1), cov
    except ImportError:
        pass
    return y, np.concatenate([past, y[:, :1]], axis=1), cov


def tide_from_trunk(U, yh, L: int = HIST_L):
    """TiDE inputs (XLB (n, L), COV (n, L + Nh, 6)) from branch rows U (n, Nh, 5) and yh."""
    y, XLB, cov = split_trunk(yh, L)
    try:
        import torch
        if isinstance(yh, torch.Tensor):
            fut = torch.cat([U, y[:, 1:, None]], dim=2)
            return XLB, torch.cat([cov, fut], dim=1)
    except ImportError:
        pass
    fut = np.concatenate([U, np.asarray(y)[:, 1:, None]], axis=2)
    return XLB, np.concatenate([cov, fut], axis=1)


def hist_windows(run: dict, T0: float, L: int = HIST_L, Nh: int = 5, anchors=None, dt: float = DT) -> dict:
    """The S1-style windows of one run with the extended trunk: U, Y (= yh), S, anchor, p_prev, turn_max_deg."""
    W = build_windows(run["power"], run["positions"], run["frames"], run["tmax"], run["x_pix"], run["y_pix"],
                      Nh=Nh, trunk="temps", anchors=anchors, dt=dt)
    XLB, COV, S = tide_inputs(run, W["anchor"], L, Nh, T0, dt)
    if np.max(np.abs(COV[:, L:, :5] - W["U"])) > 0 or np.max(np.abs(COV[:, L:, 5] - W["Y"][:, 1:])) > 0 \
            or np.max(np.abs(S - W["S"])) > 0:
        raise ValueError("TiDE horizon rows differ from the MS-DeepONet windows")
    out = dict(W)
    out["Y"] = make_trunk(W["Y"], XLB, COV[:, :L])
    return out


class HistoryBuffer:
    """Extended trunk yh_k for B closed loops that advance together (B = 1: one run).

    update(k, y (B, 6), rows (B, Nh, 4), p_prev (B,)) must be called at every step k = 0, 1, 2, ...
    and returns yh (B, hist_dim) (module doc)."""

    def __init__(self, B: int = 1, L: int = HIST_L, T0: float = 293.15):
        self.B, self.L, self.T0 = int(B), int(L), float(T0)
        self.k = 0
        self.y0, self.y1, self.pp, self.st, self.ve = [], [], [], [], []
        self.st0 = self.ve0 = None

    def update(self, k: int, y, rows, p_prev) -> np.ndarray:
        if k != self.k:
            raise RuntimeError(f"HistoryBuffer: step {k} after step {self.k - 1}")
        y = np.asarray(y, float).reshape(self.B, -1)
        rows = np.asarray(rows, float).reshape(self.B, -1, 4)
        pp = np.asarray(p_prev, float).reshape(self.B)
        if k == 0:
            self.st0 = 2.0 * rows[:, 1, :2] - rows[:, 2, :2]
            self.ve0 = rows[:, 1, 2:].copy()
        self.y0.append(y[:, 0].copy()); self.y1.append(y[:, 1].copy()); self.pp.append(pp.copy())
        self.st.append(rows[:, 0, :2].copy()); self.ve.append(rows[:, 0, 2:].copy())
        self.k += 1
        L, B, T0 = self.L, self.B, self.T0
        j = k - 1
        tm = np.empty((B, L)); cov = np.empty((B, L, NCOV))
        for i, n in enumerate(range(j - L + 1, j + 1)):
            if n < 0:
                tm[:, i] = T0
                cov[:, i, 0] = 0.0; cov[:, i, 1:3] = self.st0; cov[:, i, 3:5] = 0.0; cov[:, i, 5] = T0
                continue
            tm[:, i] = self.y0[n + 1]
            cov[:, i, 0] = self.pp[n + 1]
            cov[:, i, 1:3] = self.st0 if n == 0 else self.st[n]
            cov[:, i, 3:5] = self.ve0 if n == 0 else self.ve[n]
            cov[:, i, 5] = T0 if n == 0 else self.y1[n]
        if k > 0 and np.max(np.abs(tm[:, -1] - y[:, 0])) > 0:
            raise RuntimeError("HistoryBuffer: last look-back peak differs from y[0]")
        if k == 0:
            tm[:, -1] = y[:, 0]                       # n = -1: T0 = y_0[0] (initial field)
        return np.concatenate([y, tm[:, :-1], cov.reshape(B, -1)], axis=1)


def history_wrap(ctrl, L: int = HIST_L, T0: float = 293.15):
    """Closed-loop controller with the extended trunk: ctrl(k, yh, rows, p_prev) receives yh instead of y;
    yh is logged as 'yh'."""
    buf = HistoryBuffer(1, L, T0)

    def wrapped(k, y_k, rows, p_prev):
        yh = buf.update(k, np.asarray(y_k)[None], np.asarray(rows)[None], [p_prev])[0]
        dec = dict(ctrl(k, yh, rows, p_prev))
        dec["yh"] = yh
        return dec
    return wrapped


def needs_history(sur) -> bool:
    return getattr(sur, "trunk", "temps") == TRUNK


def batch_trunks(bufs: Sequence[HistoryBuffer], k, Y, R, PP):
    """yh of every buffer in a list (one per run of a lock-step batch)."""
    return np.stack([b.update(k, Y[i:i + 1], R[i:i + 1], PP[i:i + 1])[0] for i, b in enumerate(bufs)])
