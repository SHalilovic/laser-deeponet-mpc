#!/usr/bin/env python3
"""Training of the O4 margin networks (rules fixed before any O4 run; lmpc/mpc/learned_margin.py).

    python scripts/o4_train_margin.py --data data_o4/margin_data.npz --floor-file <O2 results/O2C/delta.json>

For each variant (A, B) and seed s = 0..4:
  training steps   all steps of the scans TRAIN_SCANS (H6x3N2, H4x2N2, V5x3N2, V6x2N4, S6N3)
  epochs           chosen by leave-one-scan-out over the 5 training scans (seed 0, at most MAX_EPOCHS):
                   for each training scan, a network trained on the other 4 is scored on it after every
                   epoch; E* = the epoch count with the lowest mean held-out-scan pinball loss. This
                   measures the loss on a geometry the network did not see (the purpose of the margin)
                   and never uses the conformal scans or any evaluation path.
  conformal scans  CONF_SCANS (H5x3N3, V4x3N2, S6N4): never used for training or for choosing E*
  network          inputs standardized with the mean/SD of the training steps; 2 x 64 SiLU; 5 outputs
  loss             pinball loss at tau = 0.95 on u_i, mean over the 5 steps
  optimizer        Adam, lr 1e-3, weight decay 1e-4, batch 512, E* epochs, float64, torch seed s
Round-0 correction c0_i = conformal 95 % quantile of u_i - q_i(x) on the conformal scans of the data
(existing closed-loop logs); the closed-loop calibration then recomputes c on new O4 runs.
Floor = the deployed O2 'ens' margins (models.ens.delta_K of the given O2 delta.json).
Writes models/margin_<v>/net_s<s>.npz and meta.json.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, write_json                                     # noqa: E402
from lmpc.mpc import learned_margin as LM                                          # noqa: E402

MAX_EPOCHS, BATCH, LR, WD, WIDTH = 40, 512, 1e-3, 1e-4, 64
SEEDS = list(range(LM.NET_COUNT))


def conformal(x, q=0.95):
    x = np.sort(x); n = len(x); return float(x[min(math.ceil((n + 1) * q), n) - 1])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data_o4" / "margin_data.npz"))
    ap.add_argument("--floor-file", required=True)
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    d = dict(np.load(a.data))
    floor = [float(v) for v in json.loads(Path(a.floor_file).read_text())["models"]["ens"]["delta_K"]]
    u = d["u"]
    tr = np.isin(d["scan"], LM.TRAIN_SCANS)
    cf = np.isin(d["scan"], LM.CONF_SCANS)

    def pin(p, t):
        e = t - p
        return torch.mean(torch.maximum(LM.TAU * e, (LM.TAU - 1) * e))

    def train(Z, Ut, idx, seed, epochs, score_idx=None):
        torch.manual_seed(seed)
        g = np.random.default_rng(seed)
        net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], WIDTH), torch.nn.SiLU(), torch.nn.Linear(WIDTH, WIDTH),
                                  torch.nn.SiLU(), torch.nn.Linear(WIDTH, Ut.shape[1])).double()
        opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
        curve = []
        for ep in range(epochs):
            perm = g.permutation(idx)
            for b in range(0, len(perm), BATCH):
                j = perm[b:b + BATCH]
                opt.zero_grad()
                loss = pin(net(Z[j]), Ut[j])
                loss.backward()
                opt.step()
            if score_idx is not None:
                with torch.no_grad():
                    curve.append(pin(net(Z[score_idx]), Ut[score_idx]).item())
        return net, curve

    for v in a.variants.split(","):
        X = LM.features_batch(d["rows"], d["y"], v, d["reentry"])
        Ut = torch.tensor(u, dtype=torch.float64)
        # epoch count: leave one training scan out (standardization from the 4 remaining scans)
        curves = {}
        for hold in LM.TRAIN_SCANS:
            fit = tr & (d["scan"] != hold)
            mu_f, sd_f = X[fit].mean(0), X[fit].std(0) + 1e-12
            Zf = torch.tensor((X - mu_f) / sd_f, dtype=torch.float64)
            _, curves[hold] = train(Zf, Ut, np.where(fit)[0], 0, a.max_epochs, np.where(tr & (d["scan"] == hold))[0])
        mean_curve = np.mean([curves[h] for h in LM.TRAIN_SCANS], axis=0)
        E = int(np.argmin(mean_curve)) + 1
        print(f"variant {v}: leave-one-scan-out loss per epoch {np.round(mean_curve, 3).tolist()} -> E* = {E}", flush=True)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Z = torch.tensor((X - mu) / sd, dtype=torch.float64)
        out = LM.margin_folder(ROOT, v)
        out.mkdir(parents=True, exist_ok=True)
        info = []
        for s in SEEDS:
            net, _ = train(Z, Ut, np.where(tr)[0], s, E)
            lin = [m for m in net if isinstance(m, torch.nn.Linear)]
            np.savez(out / f"net_s{s}.npz", **{f"W{i}": l.weight.detach().numpy().T.copy() for i, l in enumerate(lin)},
                     **{f"b{i}": l.bias.detach().numpy().copy() for i, l in enumerate(lin)})
            with torch.no_grad():
                info.append(dict(seed=s, train_pinball=pin(net(Z[tr]), Ut[tr]).item()))
            print(f"variant {v} seed {s}: {E} epochs, training pinball {info[-1]['train_pinball']:.4f}", flush=True)
        meta = dict(variant=v, features=LM.VARIANTS[v], input_dim=int(X.shape[1]), x_mean=mu.tolist(), x_std=sd.tolist(),
                    seeds=SEEDS, tau=LM.TAU, width=WIDTH, epochs=E, max_epochs=a.max_epochs, batch=BATCH, lr=LR, weight_decay=WD,
                    epoch_choice=dict(rule="leave one training scan out, seed 0", mean_curve=mean_curve.tolist(),
                                      per_scan={h: curves[h] for h in LM.TRAIN_SCANS}),
                    floor_K=floor, c0=[0.0] * u.shape[1], nets=info,
                    n_train=int(tr.sum()), n_conformal=int(cf.sum()),
                    train_scans=list(LM.TRAIN_SCANS), conformal_scans=list(LM.CONF_SCANS),
                    data=dict(file=str(Path(a.data).name), sha256=sha(a.data)),
                    floor_file=dict(file=str(a.floor_file), sha256=sha(a.floor_file)),
                    reentry=dict(near_steps=LM.REENTRY_NEAR, far_steps=LM.REENTRY_FAR, cap_mm=LM.REENTRY_CAP_MM),
                    provenance=provenance())
        write_json(out / "meta.json", meta)
        lm = LM.LearnedMargin(out, c=np.zeros(u.shape[1]))
        q = lm.qhat(X)
        c0 = [conformal(u[cf, i] - q[cf, i]) for i in range(u.shape[1])]
        meta["c0"] = c0
        m = lm.margin_from_q(q, c0)
        meta["conformal_scan_check"] = dict(
            violation_per_step=(u[cf] > m[cf]).mean(0).tolist(), violation_any_step=float((u[cf] > m[cf]).any(1).mean()),
            mean_margin_K=m[cf].mean(0).tolist(), frac_learned_above_floor=(np.maximum(0, q[cf] + c0) > lm.floor).mean(0).tolist())
        write_json(out / "meta.json", meta)
        print(f"variant {v}: c0 = {np.round(c0, 2).tolist()} K; conformal scans: violation per step "
              f"{np.round(meta['conformal_scan_check']['violation_per_step'], 3).tolist()}, mean margin "
              f"{np.round(meta['conformal_scan_check']['mean_margin_K'], 1).tolist()} K", flush=True)


if __name__ == "__main__":
    main()
