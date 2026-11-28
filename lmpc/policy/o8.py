"""Option O8 (v4): the O7 learned controllers with start-up margins in the safety filter (lmpc/startup.py).

The policies of O7 (policies/<prefix>_s0..s2, trained through the ensemble with the settled O7 margins) are used
unchanged. The grid filter checks the ensemble forecast of the scaled plan against 800 K - delta_SU_i at the steps
k < K_SU and against 800 K - delta_i at k >= K_SU. Without start-up margins (round 0 of the start-up calibration) the
controller is the O7 controller (lmpc/policy/o7.py policy_controller), bitwise.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..mpc.margins import upper_bounds
from . import o7 as O7


def load_policy(name: str, variant: str, settled, device="cpu") -> dict:
    """O7 policy of this folder (policies/<name>, copied from the O7 folder); its training margins must be the settled
    O7 margins of the variant."""
    pol = O7.load_policy(name, device=device)
    meta = pol["meta"]
    if meta["variant"] != variant:
        raise ValueError(f"{name} is a {meta['variant']} policy, not {variant}")
    if [float(v) for v in meta["delta_K"]] != [float(v) for v in settled]:
        raise ValueError(f"{name} was trained with other margins than the deployed O7 margins of {variant}")
    return pol


def startup_policy_controller(pol: dict, delta, delta_su=None, k_su: int = 10, use_filter=True, filt: str = O7.FILTER,
                              device="cpu", T_upper=800.0, T0=293.15):
    """Closed-loop controller (float64) on the extended trunk: policy -> grid filter -> first power, with the start-up
    bounds at k < k_su. Logged as the O5/O7 controller (P_plan filtered, P_raw, lam, T_pred, decide_s, yh) plus margin
    (Nh) and startup (bool)."""
    from ..models.history import history_wrap
    from .ensemble_policy import FILTERS
    if delta_su is None:
        return O7.policy_controller(pol, delta, use_filter=use_filter, filt=filt, device=device, T_upper=T_upper, T0=T0)
    ens, feats, net = pol["sur"], pol["feats"], pol["net"]
    dt = torch.float64
    up = upper_bounds(T_upper, delta, ens.Nh)
    up_su = upper_bounds(T_upper, delta_su, ens.Nh)
    if (up_su > up + 1e-12).any():
        raise ValueError("a start-up margin is smaller than the settled margin")
    T_up = torch.as_tensor(up, dtype=dt, device=device)
    T_up_su = torch.as_tensor(up_su, dtype=dt, device=device)
    m_set, m_su = (T_upper - up), np.asarray(delta_su, dtype=float).copy()

    def ctrl(k, y_k, rows, p_prev):
        su = k < k_su
        t0 = time.perf_counter()
        with torch.no_grad():
            y = torch.as_tensor(np.asarray(y_k)[None], dtype=dt, device=device)
            r = torch.as_tensor(np.asarray(rows)[None], dtype=dt, device=device)
            pp = torch.as_tensor([p_prev], dtype=dt, device=device)
            P = net(feats(y, r, pp))
            if use_filter:
                Pf, lam, _ = FILTERS[filt](ens, P, y, r, T_up_su if su else T_up, need_T=False)
            else:
                Pf, lam = P, torch.ones(1, dtype=dt, device=device)
            decide = time.perf_counter() - t0
            T = ens.forward_t(torch.cat([Pf.unsqueeze(-1), r], dim=-1), y)       # logs only
        el = time.perf_counter() - t0
        Pn = Pf[0].cpu().numpy()
        return dict(P=float(Pn[0]), T_pred1=float(T[0, 0]), P_plan=Pn, P_raw=P[0].cpu().numpy(),
                    T_pred=T[0].cpu().numpy(), lam=float(lam[0]), decide_s=decide, solve_s=el, iters=0,
                    success=True, fallback=False, margin=(m_su if su else m_set).copy(), startup=su)
    return history_wrap(ctrl, T0=T0)
