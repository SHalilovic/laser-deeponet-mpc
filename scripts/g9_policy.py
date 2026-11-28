#!/usr/bin/env python3
"""Gate G9: learned control policy (implementation strategy WP11).

    python scripts/g9_policy.py train [--device cuda] [--seeds 0 1 2] [--rounds 3] [--paths 96] [--compile]
    python scripts/g9_policy.py diagnose
    python scripts/run_closed_loop.py --gate G9 ...           # closed-loop evaluation
    python scripts/summarize_closed_loop.py --gate G9

train:
  states  = windows of the S1 training runs (split seed 0), validation = S1 validation runs
  w_h     = smallest of (1e3, 1e4, 1e5) whose predicted hard-bound violations on the validation
            states (unfiltered plan) stay below 0.1 % (seed 0, initial states), then fixed
  rounds  = state aggregation: the filtered policy runs in closed loop on the FDM plant on new
            paths (S1 generator, new seeds, corner-rich and horizontal paths only: never the
            evaluation paths or the geometry family); visited states are added, then retraining
  surrogate main_corner_s0 (deployed), delta = its calibrated per-step margins (gate G5)
diagnose: monotonicity of T_hat in power, optimality gap J(pi)/J* on 1,000 validation states
  (J* from IPOPT, the same NLP), latency of the policy and policy + filter (CPU, batch 1)
  in PyTorch, TorchScript and ONNX Runtime.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json                 # noqa: E402
from lmpc.data.generators import corner_rich_runs                          # noqa: E402
from lmpc.models.registry import model_dir                                 # noqa: E402
from lmpc.models.store import Surrogate                                    # noqa: E402
from lmpc.mpc.margins import fmt, resolve_delta, upper_bounds              # noqa: E402
from lmpc.policy.dpc import (cat_states, evaluate_states, monotonicity, rollout_batch,  # noqa: E402
                             states_from_windows, train_dpc)
from lmpc.policy.policy import bound, mpc_cost, safety_filter, surrogate_plan  # noqa: E402
from lmpc.policy.store import load_policy, policy_dir, save_policy         # noqa: E402

SURROGATE = "main_corner_s0"
W_H_CANDIDATES = [1e3, 1e4, 1e5]
VIOL_TARGET = 1e-3
S5_SEED = 50000
S5_RATIOS = {"CornerRichPath": 0.75, "HorizontalScanPath": 0.25}


def load_states():
    with np.load(ROOT / "data" / "windows" / "S1_Nh5_temps.npz") as w:
        W = {k: w[k] for k in ("U", "Y", "S", "run", "p_prev")}
    sp = read_json(ROOT / "data" / "splits_G3.json")["splits"]["0"]
    return states_from_windows(W, sp["train"]), states_from_windows(W, sp["val"])


def cmd_train(a):
    from lmpc.mpc.plant import Plant
    from lmpc.solver import SolverConfig
    dev = a.device
    sur = Surrogate(model_dir(SURROGATE), device=dev)
    delta = resolve_delta("cal", SURROGATE)
    T_up = upper_bounds(800.0, delta, sur.Nh)
    S_tr, S_va = load_states()
    print(f"states: {len(S_tr['y'])} train, {len(S_va['y'])} validation; delta = {fmt(delta)}", flush=True)
    sel_file = ROOT / "results" / "G9" / "w_h_selection.json"
    if sel_file.exists():
        w_h = read_json(sel_file)["selected"]
    else:
        res = {}
        for wh in W_H_CANDIDATES:
            print(f"w_h = {wh:g}", flush=True)
            feats, net, info = train_dpc(sur, S_tr, S_va, delta, wh, seed=0, device=dev,
                                         cfg=dict(epochs=a.epochs0))
            ev = evaluate_states(sur, feats, net, S_va, T_up, dict(T_lower=760.0, w_h=wh), dev)
            res[str(wh)] = ev
        ok = [wh for wh in W_H_CANDIDATES if res[str(wh)]["viol_share"] < VIOL_TARGET]
        w_h = ok[0] if ok else W_H_CANDIDATES[-1]
        write_json(sel_file, dict(rule=f"smallest w_h with predicted violations < {VIOL_TARGET:.1%} "
                                       "(validation states, unfiltered plan)", results=res, selected=w_h,
                                  provenance=provenance()))
    print(f"w_h = {w_h:g}", flush=True)
    cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
    names = []
    for seed in a.seeds:
        name = f"pol_s{seed}"
        names.append(name)
        if (policy_dir(name) / "meta.json").exists():
            print(f"{name}: done, skipped")
            continue
        feats, net, info = train_dpc(sur, S_tr, S_va, delta, w_h, seed=seed, device=dev, cfg=dict(epochs=a.epochs0))
        rounds = [dict(round=0, n_states=len(S_tr["y"]), val=evaluate_states(sur, feats, net, S_va, T_up,
                                                                            dict(T_lower=760.0, w_h=w_h), dev))]
        S_all = S_tr
        plant = None
        for r in range(1, a.rounds + 1):
            runs = corner_rich_runs(a.paths, S5_SEED + 1000 * seed + r, path_ratios=S5_RATIOS)
            specs = [x["path"] for x in runs]
            new, stats = [], dict(n_over=0, n_steps=0, max_T=0.0, under=0)
            t0 = time.time()
            for b0 in range(0, len(specs), a.batch):
                chunk = specs[b0:b0 + a.batch]
                if plant is None or plant.solver.B != len(chunk):
                    plant = Plant(cfg, chunk, a.n_sim, device=dev, compile_rhs=a.compile)
                st, tr = rollout_batch(sur, feats, net, plant, chunk, a.n_sim, delta, dev)
                new.append(st)
                T = tr["truth"][:, 10:]
                stats["n_over"] += int((T > 800).sum()); stats["n_steps"] += int(T.size)
                stats["under"] += int((T < 760).sum()); stats["max_T"] = max(stats["max_T"], float(T.max()))
            S_all = cat_states(S_all, *new)
            feats, net, info = train_dpc(sur, S_all, S_va, delta, w_h, seed=seed + 100 * r, device=dev,
                                         cfg=dict(epochs=a.epochs_round), net=net)
            ev = evaluate_states(sur, feats, net, S_va, T_up, dict(T_lower=760.0, w_h=w_h), dev)
            rounds.append(dict(round=r, n_paths=len(specs), n_states=len(S_all["y"]), rollout_s=time.time() - t0,
                               rollout_share_over_800=stats["n_over"] / max(1, stats["n_steps"]),
                               rollout_share_under_760=stats["under"] / max(1, stats["n_steps"]),
                               rollout_max_T=stats["max_T"], val=ev))
            print(f"{name} round {r}: {len(S_all['y'])} states, rollouts >800 K "
                  f"{100 * rounds[-1]['rollout_share_over_800']:.3f} %, max T {stats['max_T']:.1f} K", flush=True)
        save_policy(name, net.cpu(), dict(surrogate=SURROGATE, delta_K=delta, w_h=w_h, width=info["cfg"]["width"],
                                          depth=info["cfg"]["depth"], seed=seed, rounds=rounds, dpc=info["cfg"],
                                          s5=dict(seed=S5_SEED, ratios=S5_RATIOS, paths_per_round=a.paths),
                                          provenance=provenance(device=dev)))
        net.to(dev)
    write_json(ROOT / "results" / "G9" / "policies.json", dict(policies=names, surrogate=SURROGATE))


def cmd_diagnose(a):
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    names = read_json(ROOT / "results" / "G9" / "policies.json")["policies"]
    sur = Surrogate(model_dir(SURROGATE), device="cpu")
    delta = resolve_delta("cal", SURROGATE)
    T_up = upper_bounds(800.0, delta, sur.Nh)
    _, S_va = load_states()
    out = dict(monotonicity=monotonicity(sur, S_va), policies={})
    rng = np.random.default_rng(0)
    idx = rng.choice(len(S_va["y"]), size=min(1000, len(S_va["y"])), replace=False)
    mpc = SurrogateMPC(sur, MPCConfig(delta=delta))
    Jstar, feas = [], []
    for i in idx:
        r = mpc.solve(S_va["y"][i], S_va["rows"][i].reshape(-1), float(S_va["p_prev"][i]))
        Jstar.append(r["J"]); feas.append(r["success"])
    Jstar = np.array(Jstar)
    y, rw, pp = (torch.as_tensor(S_va[k][idx], dtype=torch.float64) for k in ("y", "rows", "p_prev"))
    for name in names:
        pol = load_policy(name)
        with torch.no_grad():
            P = pol["net"](pol["feats"](y, rw, pp))
            T = surrogate_plan(sur, P, y, rw)
            J = mpc_cost(P, T, pp, T_upper_mpc=T_up).numpy()
            Pf, lam, Tf = safety_filter(sur, P, y, rw, T_up)
            Jf = mpc_cost(Pf, Tf, pp, T_upper_mpc=T_up).numpy()
            feas0 = (surrogate_plan(sur, P * 0, y, rw) <= bound(T_up, T)).all(1).numpy()
        viol = (T > bound(T_up, T) + 1e-9).any(1).numpy()[feas0]
        ok = np.asarray(feas) & (Jstar > 0)
        ratio, ratio_f = J[ok] / Jstar[ok], Jf[ok] / Jstar[ok]
        q = lambda v: dict(median=float(np.median(v)), mean=float(np.mean(v)), p90=float(np.percentile(v, 90)))
        out["policies"][name] = dict(gap_unfiltered=q(ratio), gap_filtered=q(ratio_f),
                                     share_plan_violating=float(viol.mean()),
                                     share_states_infeasible_at_zero_power=float(np.mean(~feas0)),
                                     filter_active_share=float((lam < 1).double().mean()),
                                     n_states=int(ok.sum()), latency=latency(pol, T_up))
        print(f"{name}: J/J* median {np.median(ratio):.3f} (filtered {np.median(ratio_f):.3f}), "
              f"plans violating {100 * viol.mean():.2f} %, latency {out['policies'][name]['latency']}", flush=True)
    out.update(n_ipopt_not_converged=int(np.sum(~np.asarray(feas))), provenance=provenance())
    write_json(ROOT / "results" / "G9" / "policy_diagnostics.json", out)


def latency(pol, T_up, n=2000):
    from lmpc.policy.policy import FilteredPolicy
    torch.set_num_threads(1)
    sur32 = Surrogate(model_dir(SURROGATE), device="cpu", dtype=torch.float32)
    feats = pol["feats"].float()
    net = pol["net"].float()
    y = torch.zeros(1, feats.dim - 4 * sur32.Nh - 1) + feats.y_mean.float()
    r = feats.r_mean.float()[None]
    pp = torch.tensor([12.0])
    res = {}
    for tag, use_f in (("policy", False), ("policy_filter", True)):
        mod = FilteredPolicy(feats, net, sur32, T_up, use_filter=use_f).eval()
        variants = {"pytorch": mod}
        try:
            variants["torchscript"] = torch.jit.trace(mod, (y, r, pp), check_trace=False)
        except Exception as exc:
            res[f"{tag}_torchscript_error"] = repr(exc)
        for vname, m in variants.items():
            with torch.no_grad():
                for _ in range(100):
                    m(y, r, pp)
                ts = []
                for _ in range(n):
                    t0 = time.perf_counter(); m(y, r, pp); ts.append(time.perf_counter() - t0)
            res[f"{tag}_{vname}_us"] = dict(median=1e6 * float(np.median(ts)), p95=1e6 * float(np.percentile(ts, 95)))
        try:
            import onnxruntime as ort
            f = ROOT / "results" / "G9" / f"{tag}.onnx"
            torch.onnx.export(mod, (y, r, pp), f, input_names=["y", "rows", "p_prev"], dynamo=False)
            so = ort.SessionOptions(); so.intra_op_num_threads = 1
            s = ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])
            feed = {"y": y.numpy(), "rows": r.numpy(), "p_prev": pp.numpy()}
            for _ in range(100):
                s.run(None, feed)
            ts = []
            for _ in range(n):
                t0 = time.perf_counter(); s.run(None, feed); ts.append(time.perf_counter() - t0)
            res[f"{tag}_onnxruntime_us"] = dict(median=1e6 * float(np.median(ts)), p95=1e6 * float(np.percentile(ts, 95)))
        except Exception as exc:
            res[f"{tag}_onnxruntime_error"] = repr(exc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "diagnose"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--paths", type=int, default=96)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-sim", type=int, default=320)
    ap.add_argument("--epochs0", type=int, default=300)
    ap.add_argument("--epochs-round", type=int, default=150)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    {"train": cmd_train, "diagnose": cmd_diagnose}[a.cmd](a)


if __name__ == "__main__":
    main()
