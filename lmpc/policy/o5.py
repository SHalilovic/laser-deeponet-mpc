"""Option O5 (v4): the learned policy of gate G9 on the O2 ensemble, with a real-time safety filter.

Fixed before any O5 run (18 Nov 2026). Everything is the v3 G9 protocol (scripts/g9_policy.py,
lmpc/policy/dpc.py) except three items:
  1. surrogate: the O2 ensemble (mean of main_corner_s0..s4) instead of main_corner_s0, in the DPC
     loss, the state-aggregation rollouts, the filter and the diagnostics (BatchedEnsemble, exact);
  2. margins: the deployed per-step margins of the O2 'ens' MPC (data_o5/O2C_delta.json = the O2
     calibration file) instead of the v3 margins of main_corner_s0;
  3. filter: the one-call grid filter (lmpc/policy/ensemble_policy.py), equal to the v3 bisection
     whenever the predicted temperatures increase with the scaling; mismatches are counted.
Unchanged: policy network (3 x 128 SiLU, sigmoid output), DPC cost and log1p loss, optimizer and
schedule, w_h rule (smallest of 1e3, 1e4, 1e5 with predicted violations < 0.1 % on the validation
states, else the largest), seeds 0-2, 3 aggregation rounds of 96 new S1-generator paths (75 %
corner-rich, 25 % horizontal; seeds 50000 + 1000 seed + round), 300 + 150 epochs, the closed-loop
evaluation (Table 2 paths with and without filter, 23 family paths with filter, 320 steps), metrics.

Real time (pre-registered): the control interval is 125 us. The decision (features, policy,
filter, applied power) counts as real-time on a configuration if its p99 latency over 5000 calls
at batch 1 in float32 is below 125 us. Configurations: CPU with 1 thread (the v3 convention) and
4 threads, in PyTorch, TorchScript and ONNX Runtime, and the GPU with a CUDA graph. The filter
variants grid, two_stage and bisect compute the same decision when the predictions increase with
the scaling; the decisions of each timed variant are compared with the evaluated closed loop
(float64, grid) on all logged closed-loop states (scripts/o5_policy.py check-cl).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..common import ROOT, read_json
from ..data.family import family_paths
from ..experiments import EVAL_PATHS, N_SIM
from ..mpc.margins import upper_bounds

MEMBERS = [f"main_corner_s{s}" for s in range(5)]
SEEDS = (0, 1, 2)
W_H_CANDIDATES = [1e3, 1e4, 1e5]
VIOL_TARGET = 1e-3
S5_SEED = 50000
S5_RATIOS = {"CornerRichPath": 0.75, "HorizontalScanPath": 0.25}
TRAIN = dict(rounds=3, paths=96, batch=16, n_sim=320, epochs0=300, epochs_round=150)
FILTER = "grid"
LATENCY_BUDGET_US = 125.0
GATE_P, GATE_E, GATE_S = "O5P", "O5E", "O5S"          # policy training / closed-loop evaluation / summary
MARGIN_FILE = ROOT / "data_o5" / "O2C_delta.json"


def o2_margins() -> list:
    """Deployed per-step margins of the O2 'ens' MPC (K)."""
    d = read_json(MARGIN_FILE)
    if d.get("option") != "O2" or not d.get("converged"):
        raise ValueError(f"{MARGIN_FILE} is not a converged O2 calibration")
    return [float(v) for v in d["models"]["ens"]["delta_K"]]


def policy_name(seed: int) -> str:
    return f"epol_s{seed}"


def policy_dir(name: str):
    return ROOT / "policies" / name


def load_ens_policy(name: str, device="cpu", dtype=torch.float64) -> dict:
    from .ensemble_policy import BatchedEnsemble
    from .policy import Features, PolicyNet
    d = policy_dir(name)
    meta = read_json(d / "meta.json")
    ens = BatchedEnsemble.from_names(meta["members"]).to(device, dtype)
    feats = Features(ens).to(device, dtype)
    net = PolicyNet(feats.dim, ens.Nh, meta["width"], meta["depth"]).to(device, dtype)
    net.load_state_dict(torch.load(d / "policy.pth", map_location=device))
    net.eval()
    return dict(sur=ens, feats=feats, net=net, meta=meta)


def ens_policy_controller(pol: dict, delta, use_filter=True, filt: str = FILTER, device="cpu", T_upper=800.0):
    """Closed-loop controller (float64): policy -> filter -> first power. Logged: P_plan (filtered),
    P_raw (policy plan), lam, T_pred (ensemble prediction of the applied plan), decide_s (decision only)."""
    from .ensemble_policy import FILTERS
    ens, feats, net = pol["sur"], pol["feats"], pol["net"]
    T_up = torch.as_tensor(upper_bounds(T_upper, delta, ens.Nh), dtype=torch.float64, device=device)
    dt = torch.float64

    def ctrl(k, y_k, rows, p_prev):
        t0 = time.perf_counter()
        with torch.no_grad():
            y = torch.as_tensor(np.asarray(y_k)[None], dtype=dt, device=device)
            r = torch.as_tensor(np.asarray(rows)[None], dtype=dt, device=device)
            pp = torch.as_tensor([p_prev], dtype=dt, device=device)
            P = net(feats(y, r, pp))
            if use_filter:
                Pf, lam, _ = FILTERS[filt](ens, P, y, r, T_up, need_T=False)
            else:
                Pf, lam = P, torch.ones(1, dtype=dt, device=device)
            decide = time.perf_counter() - t0
            T = ens.forward_t(torch.cat([Pf.unsqueeze(-1), r], dim=-1), y)       # logs only
        el = time.perf_counter() - t0
        Pn = Pf[0].cpu().numpy()
        return dict(P=float(Pn[0]), T_pred1=float(T[0, 0]), P_plan=Pn, P_raw=P[0].cpu().numpy(),
                    T_pred=T[0].cpu().numpy(), lam=float(lam[0]), decide_s=decide, solve_s=el, iters=0,
                    success=True, fallback=False)
    return ctrl


def eval_jobs(policy_names, with_family=True):
    """The v3 G9 evaluation list (lmpc/experiments.py g9_eval_jobs) with kind 'ens_policy'."""
    jobs = []
    for pol in policy_names:
        for p in EVAL_PATHS:
            for filt in (True, False):
                tag = "filter" if filt else "nofilter"
                jobs.append(dict(id=f"PO__{pol}__{tag}__{p}", kind="ens_policy", policy=pol, filter=filt,
                                 path=EVAL_PATHS[p], path_name=p, n_sim=N_SIM, delta="o2ens", block="policy"))
        if with_family:
            for g in family_paths():
                jobs.append(dict(id=f"PF__{pol}__filter__{g['name']}", kind="ens_policy", policy=pol, filter=True,
                                 path=g["path"], path_name=g["name"], n_sim=g["n_sim"], delta="o2ens",
                                 block="policy_family", family=g["family"], param=g["param"],
                                 corner_steps=g["corner_steps"]))
    return jobs


def all_eval_jobs():
    return eval_jobs([policy_name(s) for s in SEEDS])
