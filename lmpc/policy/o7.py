"""Option O7 (v4): the learned policy of the main approach (O5) on the history-aware ensembles.

Fixed before any O7 run (21 Nov 2026). Everything is the O5 protocol (lmpc/policy/o5.py: network, DPC cost and
loss, w_h rule, seeds 0-2, 3 aggregation rounds of 96 new S1-generator paths, epochs, grid filter, closed-loop
evaluation list, metrics, real-time rule) with three changes, one per item that O5 changed against v3:
  1. surrogate: the TiDE ensemble tide_L10_s0..s4 (variant 'tide', BatchedTiDE) or the MSD-H ensemble
     msdh_s0..s4 (variant 'msdh', BatchedEnsemble), in the loss, the rollouts, the filter and the diagnostics;
  2. margins: the deployed per-step margins of the variant's ensemble MPC (results/O7AC or O7BC delta.json,
     controller tide_ens or msdh_ens), calibrated by the v3 rule in this folder;
  3. inputs: the policy features are those of the surrogate, i.e. the extended trunk with the past of
     L = 10 steps (lmpc/models/history.py), so policy and filter see the same information as the ensemble.
The decision latency is timed for the decision from the extended trunk (the ring buffer of the past values is
bookkeeping of a few array copies and is not timed, as the measurement itself).
Memory setting: the aggregation rollouts run on batched plants of `--rollout-batch` paths (O5: 16; the O7 lanes use
the lock-step batch size, default 6, so that all lanes fit on one GPU). The paths are independent and the visited
states are stored path by path (path_major), so the training data and the trained policy do not depend on it.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..common import ROOT, read_json
from ..data.family import family_paths
from ..experiments import EVAL_PATHS, N_SIM
from ..mpc.margins import upper_bounds
from ..options import MSDH, TIDE, delta_file
from . import o5 as O5

SEEDS, W_H_CANDIDATES, VIOL_TARGET = O5.SEEDS, O5.W_H_CANDIDATES, O5.VIOL_TARGET
S5_SEED, S5_RATIOS, TRAIN, FILTER, LATENCY_BUDGET_US = O5.S5_SEED, O5.S5_RATIOS, O5.TRAIN, O5.FILTER, O5.LATENCY_BUDGET_US
VARIANTS = {
    "tide": dict(members=TIDE, option="O7A", ens_ctrl="tide_ens", prefix="tpol", gate_p="O7AP", gate_e="O7AE",
                 title="TiDE ensemble (tide_L10_s0..s4)"),
    "msdh": dict(members=MSDH, option="O7B", ens_ctrl="msdh_ens", prefix="hpol", gate_p="O7BP", gate_e="O7BE",
                 title="MSD-H ensemble (msdh_s0..s4)"),
}
GATE_S = "O7S"


def ensemble(variant: str, device="cpu"):
    names = VARIANTS[variant]["members"]
    if variant == "tide":
        from .tide_ensemble import BatchedTiDE
        return BatchedTiDE.from_names(names, device=device)
    from .ensemble_policy import BatchedEnsemble
    return BatchedEnsemble.from_names(names, device=device)


def margins(variant: str) -> list:
    """Deployed per-step margins of the variant's ensemble MPC (K)."""
    v = VARIANTS[variant]
    f = delta_file(v["option"])
    d = read_json(f)
    if d.get("option") != v["option"]:
        raise ValueError(f"{f} is not the calibration of {v['option']}")
    return [float(x) for x in d["models"][v["ens_ctrl"]]["delta_K"]]


def policy_name(variant: str, seed: int) -> str:
    return f"{VARIANTS[variant]['prefix']}_s{seed}"


def variant_of(name: str) -> str:
    return next(k for k, v in VARIANTS.items() if name.startswith(v["prefix"] + "_"))


def policy_dir(name: str):
    return ROOT / "policies" / name


def load_policy(name: str, device="cpu", dtype=torch.float64) -> dict:
    from .policy import Features, PolicyNet
    meta = read_json(policy_dir(name) / "meta.json")
    ens = ensemble(meta["variant"]).to(device, dtype)
    feats = Features(ens).to(device, dtype)
    net = PolicyNet(feats.dim, ens.Nh, meta["width"], meta["depth"]).to(device, dtype)
    net.load_state_dict(torch.load(policy_dir(name) / "policy.pth", map_location=device))
    net.eval()
    return dict(sur=ens, feats=feats, net=net, meta=meta)


def policy_controller(pol: dict, delta, use_filter=True, filt: str = FILTER, device="cpu", T_upper=800.0, T0=293.15):
    """O5 closed-loop controller (float64) on the extended trunk (history_wrap): logged P_plan, P_raw, lam,
    T_pred, decide_s, yh."""
    from ..models.history import history_wrap
    return history_wrap(O5.ens_policy_controller(pol, delta, use_filter=use_filter, filt=filt, device=device,
                                                 T_upper=T_upper), T0=T0)


def path_major(st: dict, n_sim: int, B: int) -> dict:
    """States of rollout_batch (step-major over the B paths of a batch) reordered path by path."""
    return {k: v.reshape(n_sim, B, *v.shape[1:]).swapaxes(0, 1).reshape(n_sim * B, *v.shape[1:]) for k, v in st.items()}


def eval_jobs(variant: str, with_family=True):
    """The O5 / v3 G9 evaluation list with kind 'o7_policy'."""
    jobs = []
    for s in SEEDS:
        pol = policy_name(variant, s)
        for p in EVAL_PATHS:
            for filt in (True, False):
                tag = "filter" if filt else "nofilter"
                jobs.append(dict(id=f"PO__{pol}__{tag}__{p}", kind="o7_policy", policy=pol, variant=variant, filter=filt,
                                 path=EVAL_PATHS[p], path_name=p, n_sim=N_SIM, delta="o7ens", block="policy"))
        if with_family:
            for g in family_paths():
                jobs.append(dict(id=f"PF__{pol}__filter__{g['name']}", kind="o7_policy", policy=pol, variant=variant,
                                 filter=True, path=g["path"], path_name=g["name"], n_sim=g["n_sim"], delta="o7ens",
                                 block="policy_family", family=g["family"], param=g["param"], corner_steps=g["corner_steps"]))
    return jobs
