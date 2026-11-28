#!/usr/bin/env python3
"""Option O7: the O5 learned policy on a history-aware ensemble (protocol in lmpc/policy/o7.py).

    python scripts/o7_policy.py wh --variant v --index i     # v = tide | msdh; w_h candidate i (0..2), seed 0
    python scripts/o7_policy.py select --variant v           # w_h rule -> results/O7AP|O7BP/w_h_selection.json
    python scripts/o7_policy.py train --variant v --seed s   # one policy with state aggregation (parallel)
    python scripts/o7_policy.py policies --variant v
    python scripts/o7_policy.py diagnose --variant v         # monotonicity, J/J* vs the ensemble MPC, filter checks
    python scripts/o7_policy.py latency --variant v          # decision latency (CPU 1 / 4 threads, CUDA graph)
    python scripts/o7_policy.py check-cl --variant v         # timed variants vs the evaluated closed loop
    python scripts/o7_policy.py eval --variant v [--shard i --nshards n] [--batch B]   # closed-loop evaluation

Options --device, --compile and the smoke overrides --epochs0, --epochs-round, --paths, --n-sim,
--n-states, --n-calls (smoke tests only; the defaults are the protocol values).
"""
import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import environment, provenance, read_json, write_json          # noqa: E402
from lmpc.mpc.margins import fmt, upper_bounds                                # noqa: E402
from lmpc.policy import o7 as C                                               # noqa: E402
from lmpc.policy.dpc import (cat_states, evaluate_states, monotonicity,        # noqa: E402
                             rollout_batch, states_from_windows, train_dpc)
from lmpc.policy.ensemble_policy import FILTERS, DeployedController, grid_filter   # noqa: E402
from lmpc.policy.policy import bound, mpc_cost, safety_filter, surrogate_plan   # noqa: E402

VAR = "tide"                      # set by main() from --variant
OUT = None


def V():
    return C.VARIANTS[VAR]


def load_states():
    """Policy states (yh, rows, p_prev) of the S1 windows with the extended trunk (data_o7), split seed 0."""
    with np.load(ROOT / "data_o7" / "windows" / "S1_Nh5_hist10.npz") as w:
        W = {k: (w[k].astype(np.float64) if w[k].dtype == np.float32 else w[k]) for k in ("U", "Y", "S", "run", "p_prev")}
    sp = read_json(ROOT / "data" / "splits_G3.json")["splits"]["0"]
    return states_from_windows(W, sp["train"]), states_from_windows(W, sp["val"])


def ensemble(device):
    return C.ensemble(VAR, device=device)


def epochs(a):
    return a.epochs0 or C.TRAIN["epochs0"], a.epochs_round or C.TRAIN["epochs_round"]


# ------------------------------------------------------------------------------------------ training
def cmd_wh(a):
    wh = C.W_H_CANDIDATES[a.index]
    f = OUT / "wh" / f"w_h_{a.index}.json"
    if f.exists():
        print(f"w_h = {wh:g}: done, skipped")
        return
    dev = a.device
    sur = ensemble(dev)
    delta = C.margins(VAR)
    T_up = upper_bounds(800.0, delta, sur.Nh)
    S_tr, S_va = load_states()
    print(f"{VAR}: states {len(S_tr['y'])} train, {len(S_va['y'])} validation; delta ({V()['ens_ctrl']}) = {fmt(delta)}; w_h = {wh:g}",
          flush=True)
    feats, net, info = train_dpc(sur, S_tr, S_va, delta, wh, seed=0, device=dev, cfg=dict(epochs=epochs(a)[0]))
    ev = evaluate_states(sur, feats, net, S_va, T_up, dict(T_lower=760.0, w_h=wh), dev, filter_fn=grid_filter)
    write_json(f, dict(w_h=wh, index=a.index, val=ev, wall_s=info["wall_s"], provenance=provenance(device=dev)))
    print(f"w_h = {wh:g}: predicted violations {100 * ev['viol_share']:.3f} % (feasible validation states)")


def cmd_select(a):
    res = {}
    for i, wh in enumerate(C.W_H_CANDIDATES):
        res[str(wh)] = read_json(OUT / "wh" / f"w_h_{i}.json")["val"]
    ok = [wh for wh in C.W_H_CANDIDATES if res[str(wh)]["viol_share"] < C.VIOL_TARGET]
    w_h = ok[0] if ok else C.W_H_CANDIDATES[-1]
    write_json(OUT / "w_h_selection.json",
               dict(rule=f"smallest w_h with predicted violations < {C.VIOL_TARGET:.1%} (validation states, unfiltered "
                         "plan), else the largest (v3 rule)", results=res, selected=w_h, met_by_any=bool(ok),
                    provenance=provenance()))
    print(f"w_h = {w_h:g} ({'rule met' if ok else 'no candidate met the rule: largest value'})")


def cmd_train(a):
    from lmpc.data.generators import corner_rich_runs
    from lmpc.mpc.plant import Plant
    from lmpc.solver import SolverConfig
    seed = a.seed
    name = C.policy_name(VAR, seed)
    if (C.policy_dir(name) / "meta.json").exists():
        print(f"{name}: done, skipped")
        return
    dev = a.device
    sur = ensemble(dev)
    delta = C.margins(VAR)
    T_up = upper_bounds(800.0, delta, sur.Nh)
    w_h = float(read_json(OUT / "w_h_selection.json")["selected"])
    S_tr, S_va = load_states()
    e0, er = epochs(a)
    paths, n_sim = a.paths or C.TRAIN["paths"], a.n_sim or C.TRAIN["n_sim"]
    batch = a.rollout_batch or C.TRAIN["batch"]          # paths per batched plant: grouping only (paths are independent)
    print(f"{name}: states {len(S_tr['y'])} train, {len(S_va['y'])} validation; delta = {fmt(delta)}; w_h = {w_h:g}",
          flush=True)
    cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
    cost_kw = dict(T_lower=760.0, w_h=w_h)
    t_all = time.time()
    feats, net, info = train_dpc(sur, S_tr, S_va, delta, w_h, seed=seed, device=dev, cfg=dict(epochs=e0))
    rounds = [dict(round=0, n_states=len(S_tr["y"]), train_s=info["wall_s"],
                   val=evaluate_states(sur, feats, net, S_va, T_up, cost_kw, dev, filter_fn=grid_filter))]
    S_all, plant = S_tr, None
    for r in range(1, C.TRAIN["rounds"] + 1):
        runs = corner_rich_runs(paths, C.S5_SEED + 1000 * seed + r, path_ratios=C.S5_RATIOS)
        specs = [x["path"] for x in runs]
        new, stats = [], dict(n_over=0, n_steps=0, max_T=0.0, under=0)
        t0 = time.time()
        for b0 in range(0, len(specs), batch):
            chunk = specs[b0:b0 + batch]
            if plant is None or plant.solver.B != len(chunk):
                plant = Plant(cfg, chunk, n_sim, device=dev, compile_rhs=a.compile)
            st, tr = rollout_batch(sur, feats, net, plant, chunk, n_sim, delta, dev, filter_fn=grid_filter)
            new.append(C.path_major(st, n_sim, len(chunk)))  # path by path: independent of the rollout grouping
            T = tr["truth"][:, 10:]
            stats["n_over"] += int((T > 800).sum()); stats["n_steps"] += int(T.size)
            stats["under"] += int((T < 760).sum()); stats["max_T"] = max(stats["max_T"], float(T.max()))
        roll_s = time.time() - t0
        S_all = cat_states(S_all, *new)
        feats, net, info = train_dpc(sur, S_all, S_va, delta, w_h, seed=seed + 100 * r, device=dev,
                                     cfg=dict(epochs=er), net=net)
        ev = evaluate_states(sur, feats, net, S_va, T_up, cost_kw, dev, filter_fn=grid_filter)
        rounds.append(dict(round=r, n_paths=len(specs), n_states=len(S_all["y"]), rollout_s=roll_s, train_s=info["wall_s"],
                           rollout_share_over_800=stats["n_over"] / max(1, stats["n_steps"]),
                           rollout_share_under_760=stats["under"] / max(1, stats["n_steps"]),
                           rollout_max_T=stats["max_T"], val=ev))
        print(f"{name} round {r}: {len(S_all['y'])} states, rollouts >800 K {100 * rounds[-1]['rollout_share_over_800']:.3f} %, "
              f"max T {stats['max_T']:.1f} K ({roll_s / 60:.1f} min rollouts, {info['wall_s'] / 60:.1f} min training)",
              flush=True)
    d = C.policy_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), d / "policy.pth")
    write_json(d / "meta.json", dict(members=V()["members"], variant=VAR, surrogate=V()["title"] + " (mean of members)",
                                     delta_K=delta, delta_source=f"results/{V()['option']}C/delta.json ({V()['ens_ctrl']} deployed)",
                                     w_h=w_h, filter=C.FILTER,
                                     width=info["cfg"]["width"], depth=info["cfg"]["depth"], seed=seed, rounds=rounds,
                                     dpc=info["cfg"], s5=dict(seed=C.S5_SEED, ratios=C.S5_RATIOS, paths_per_round=paths,
                                                              n_sim=n_sim, batch=batch),
                                     wall_s=time.time() - t_all, provenance=provenance(device=dev)))
    print(f"{name}: saved ({(time.time() - t_all) / 60:.1f} min)")


def cmd_policies(a):
    names = [C.policy_name(VAR, s) for s in C.SEEDS]
    miss = [n for n in names if not (C.policy_dir(n) / "meta.json").exists()]
    if miss:
        raise SystemExit(f"missing policies: {miss}")
    write_json(OUT / "policies.json", dict(policies=names, members=V()["members"], variant=VAR, filter=C.FILTER))
    print("policies:", names)


# ------------------------------------------------------------------------------------------ diagnostics
def cmd_diagnose(a):
    from lmpc.models.ensemble import EnsembleSurrogate
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    names = read_json(OUT / "policies.json")["policies"]
    sur = ensemble("cpu")
    delta = C.margins(VAR)
    T_up = upper_bounds(800.0, delta, sur.Nh)
    _, S_va = load_states()
    out = dict(monotonicity=monotonicity(sur, S_va), policies={}, delta_K=delta)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(S_va["y"]), size=min(a.n_states or 1000, len(S_va["y"])), replace=False)
    mpc = SurrogateMPC(EnsembleSurrogate.from_names(V()["members"]), MPCConfig(delta=delta))   # the ensemble MPC
    Jstar, feas, t0 = [], [], time.time()
    for i in idx:
        r = mpc.solve(S_va["y"][i], S_va["rows"][i].reshape(-1), float(S_va["p_prev"][i]))
        Jstar.append(r["J"]); feas.append(r["success"])
    print(f"J* of {len(idx)} states ({V()['ens_ctrl']} MPC, IPOPT) in {time.time() - t0:.0f} s", flush=True)
    Jstar = np.array(Jstar)
    t = lambda k, ii=None: torch.as_tensor(S_va[k] if ii is None else S_va[k][ii], dtype=torch.float64)
    for name in names:
        pol = C.load_policy(name)
        with torch.no_grad():
            y, rw, pp = t("y", idx), t("rows", idx), t("p_prev", idx)
            P = pol["net"](pol["feats"](y, rw, pp))
            T = surrogate_plan(sur, P, y, rw)
            J = mpc_cost(P, T, pp, T_upper_mpc=T_up).numpy()
            Pf, lam, Tf = grid_filter(sur, P, y, rw, T_up)
            Jf = mpc_cost(Pf, Tf, pp, T_upper_mpc=T_up).numpy()
            feas0 = (surrogate_plan(sur, P * 0, y, rw) <= bound(T_up, T)).all(1).numpy()
            eq = filter_equivalence(pol, sur, S_va, T_up)
        viol = (T > bound(T_up, T) + 1e-9).any(1).numpy()[feas0]
        ok = np.asarray(feas) & (Jstar > 0)
        ratio, ratio_f = J[ok] / Jstar[ok], Jf[ok] / Jstar[ok]
        q = lambda v: dict(median=float(np.median(v)), mean=float(np.mean(v)), p90=float(np.percentile(v, 90)))
        out["policies"][name] = dict(gap_unfiltered=q(ratio), gap_filtered=q(ratio_f),
                                     share_plan_violating=float(viol.mean()),
                                     share_states_infeasible_at_zero_power=float(np.mean(~feas0)),
                                     filter_active_share=float((lam < 1).double().mean()), n_states=int(ok.sum()),
                                     filter_equivalence_validation_states=eq,
                                     training=read_json(C.policy_dir(name) / "meta.json")["rounds"])
        print(f"{name}: J/J* median {np.median(ratio):.3f} (filtered {np.median(ratio_f):.3f}), plans violating "
              f"{100 * viol.mean():.2f} %, filter active {100 * float((lam < 1).double().mean()):.1f} %; "
              f"filter equivalence {eq}", flush=True)
    out.update(n_ipopt_not_converged=int(np.sum(~np.asarray(feas))), provenance=provenance())
    write_json(OUT / "policy_diagnostics.json", out)


def filter_equivalence(pol, sur, S, T_up, chunk=4096):
    """lambda of grid vs two_stage vs bisect vs the v3 filter code (plain forward), all validation
    states, float64; and float32 grid vs float64 grid."""
    cnt = dict(n=0, grid_vs_bisect=0, grid_vs_two_stage=0, bisect_vs_v3_code=0, grid_f32_vs_f64=0,
               grid_ge_bisect=0, max_abs_dP0_f32_W=0.0)
    s32 = C.ensemble(VAR).float()
    f32, n32 = copy.deepcopy(pol["feats"]).float(), copy.deepcopy(pol["net"]).float()     # copies: .float() is in place
    T32 = torch.as_tensor(np.asarray(T_up), dtype=torch.float32)
    for i in range(0, len(S["y"]), chunk):
        y, r, pp = (torch.as_tensor(S[k][i:i + chunk], dtype=torch.float64) for k in ("y", "rows", "p_prev"))
        P = pol["net"](pol["feats"](y, r, pp))
        _, lg, _ = grid_filter(sur, P, y, r, T_up)
        _, l2, _ = FILTERS["two_stage"](sur, P, y, r, T_up)
        _, lb, _ = FILTERS["bisect"](sur, P, y, r, T_up)
        _, lv, _ = safety_filter(sur, P, y, r, T_up)
        P32 = n32(f32(y.float(), r.float(), pp.float()))
        Pg32, lg32, _ = grid_filter(s32, P32, y.float(), r.float(), T32)
        cnt["n"] += len(y)
        cnt["grid_vs_bisect"] += int((lg != lb).sum()); cnt["grid_vs_two_stage"] += int((lg != l2).sum())
        cnt["bisect_vs_v3_code"] += int((lb != lv).sum()); cnt["grid_ge_bisect"] += int((lg >= lb).sum())
        cnt["grid_f32_vs_f64"] += int((lg32.double() != lg).sum())
        cnt["max_abs_dP0_f32_W"] = max(cnt["max_abs_dP0_f32_W"], float(((P * lg[:, None])[:, 0] - Pg32[:, 0].double()).abs().max()))
    return cnt


# ------------------------------------------------------------------------------------------ latency
VARIANTS = ("none", "grid", "two_stage", "bisect")


def deployed(pol, filt, dtype=torch.float32, device="cpu"):
    ens = C.ensemble(pol["meta"]["variant"]).to(device, dtype)
    from lmpc.policy.policy import Features, PolicyNet
    feats = Features(ens).to(device, dtype)
    net = PolicyNet(feats.dim, ens.Nh, pol["meta"]["width"], pol["meta"]["depth"]).to(device, dtype)
    net.load_state_dict({k: v.to(device, dtype) for k, v in pol["net"].state_dict().items()})
    T_up = upper_bounds(800.0, pol["meta"]["delta_K"], ens.Nh)
    return DeployedController(feats, net, ens, T_up, filt).to(device).eval()


def onnx_session(pol, name, filt, threads, example):
    import onnxruntime as ort
    d = OUT / "onnx"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}_{filt}.onnx"
    if not f.exists():
        torch.onnx.export(deployed(pol, filt), example, f, input_names=["y", "rows", "p_prev"],
                          output_names=["P0", "plan", "lam"], dynamo=False, opset_version=17)
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"]), f


def stats_us(ts):
    v = 1e6 * np.asarray(ts)
    return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), p99=float(np.percentile(v, 99)),
                max=float(v.max()), share_over_budget=float(np.mean(v > C.LATENCY_BUDGET_US)), n=int(len(v)),
                real_time=bool(np.percentile(v, 99) < C.LATENCY_BUDGET_US))


def time_calls(fn, inputs, n, warm=300):
    for i in range(warm):
        fn(*inputs[i % len(inputs)])
    ts = np.empty(n)
    for i in range(n):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter(); fn(*x); ts[i] = time.perf_counter() - t0
    return ts


def cmd_latency(a):
    names = read_json(OUT / "policies.json")["policies"]
    _, S_va = load_states()
    rng = np.random.default_rng(1)
    ii = rng.choice(len(S_va["y"]), size=min(256, len(S_va["y"])), replace=False)
    X = [(torch.as_tensor(S_va["y"][i][None], dtype=torch.float32), torch.as_tensor(S_va["rows"][i][None], dtype=torch.float32),
          torch.as_tensor([S_va["p_prev"][i]], dtype=torch.float32)) for i in ii]
    n = a.n_calls or 5000
    res = dict(budget_us=C.LATENCY_BUDGET_US, n_calls=n, rule="real time = p99 < budget", policies={},
               environment=environment(), loadavg_before=list(os.getloadavg()), threads=[1, 4])
    for name in names:
        pol = C.load_policy(name)
        r = {}
        for threads in (1, 4):
            torch.set_num_threads(threads)
            for filt in VARIANTS:
                m = deployed(pol, filt)
                with torch.no_grad():
                    r[f"cpu{threads}_pytorch_{filt}"] = stats_us(time_calls(m, X, n))
                    ts_m = torch.jit.trace(m, X[0], check_trace=False)
                    r[f"cpu{threads}_torchscript_{filt}"] = stats_us(time_calls(ts_m, X, n))
                try:
                    s, f = onnx_session(pol, name, filt, threads, X[0])
                    feeds = [{"y": x[0].numpy(), "rows": x[1].numpy(), "p_prev": x[2].numpy()} for x in X]
                    r[f"cpu{threads}_onnxruntime_{filt}"] = stats_us(time_calls(lambda fd: s.run(None, fd), [(fd,) for fd in feeds], n))
                    if threads == 1:
                        with torch.no_grad():
                            dev_ = max(abs(float(s.run(None, fd)[0][0]) - float(m(*x)[0][0])) for fd, x in zip(feeds[:64], X[:64]))
                        r[f"onnx_vs_torch_{filt}_max_abs_dP0_W"] = dev_
                except Exception as exc:                                          # onnxruntime missing or export failed
                    r[f"cpu{threads}_onnxruntime_{filt}_error"] = repr(exc)
                print(f"{name} cpu{threads} {filt}: " + ", ".join(
                    f"{b} p50 {r[f'cpu{threads}_{b}_{filt}']['median']:.0f} / p99 {r[f'cpu{threads}_{b}_{filt}']['p99']:.0f} us"
                    for b in ("pytorch", "torchscript", "onnxruntime") if f"cpu{threads}_{b}_{filt}" in r), flush=True)
        torch.set_num_threads(1)
        if torch.cuda.is_available() and not a.no_cuda:
            for filt in VARIANTS:
                try:
                    r[f"cuda_graph_{filt}"] = stats_us(cuda_graph_times(pol, filt, X, n))
                    print(f"{name} cuda graph {filt}: p50 {r[f'cuda_graph_{filt}']['median']:.0f} / p99 "
                          f"{r[f'cuda_graph_{filt}']['p99']:.0f} us", flush=True)
                except Exception as exc:
                    r[f"cuda_graph_{filt}_error"] = repr(exc)
        res["policies"][name] = r
    res["loadavg_after"] = list(os.getloadavg())
    res["provenance"] = provenance()
    write_json(OUT / "latency.json", res)
    for f in (OUT / "onnx").glob("*.onnx"):                       # keep the deployed grid model of seed 0 only
        if f.name != f"{C.policy_name(VAR, C.SEEDS[0])}_{C.FILTER}.onnx":
            f.unlink()


def cuda_graph_times(pol, filt, X, n, warm=300):
    """Host input -> host applied power, CUDA graph of the whole decision (float32, batch 1)."""
    dev = torch.device("cuda")
    m = deployed(pol, filt, device=dev)
    sin = [x.clone().to(dev) for x in X[0]]
    hin = [x.clone().pin_memory() for x in X[0]]
    hout = torch.empty(1, dtype=torch.float32).pin_memory()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(5):
            m(*sin)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out = m(*sin)
    ts = np.empty(n)
    for i in range(warm + n):
        x = X[i % len(X)]
        for h, v in zip(hin, x):
            h.copy_(v)
        t0 = time.perf_counter()
        for d_, h in zip(sin, hin):
            d_.copy_(h, non_blocking=True)
        g.replay()
        hout.copy_(out[0], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        if i >= warm:
            ts[i - warm] = time.perf_counter() - t0
    with torch.no_grad():                                         # graph result = eager result on the last input
        ref = float(m(*[v.to(dev) for v in X[(warm + n - 1) % len(X)]])[0][0])
    if abs(ref - float(hout[0])) > 1e-4:
        raise RuntimeError(f"CUDA graph output differs from eager ({float(hout[0])} vs {ref})")
    return ts


# ------------------------------------------------------------------------------------------ closed-loop check
def cmd_check_cl(a):
    """Decisions of the timed variants (float32; ONNX Runtime, batch 1) and of the float64 grid filter
    (batched) on every logged state of the closed-loop runs with filter, against the applied power."""
    import re
    names = read_json(OUT / "policies.json")["policies"]
    runs = sorted((ROOT / "runs" / V()["gate_e"]).glob("P[OF]__*__filter__*.npz"))
    res = dict(n_runs=len(runs), per_variant={}, float64_grid={})
    pols = {n: C.load_policy(n) for n in names}
    tot = {}
    f64 = dict(n=0, max_abs_dP0_W=0.0, n_over_1e9_W=0)
    for f in runs:
        name = re.match(r"P[OF]__(" + V()["prefix"] + r"_s\d+)__", f.name).group(1)
        d = np.load(f)
        P = d["P"].astype(float)
        pp = np.concatenate([[12.0], P[:-1]])
        y, rows = d["yh"].astype(float), d["rows"].astype(float)          # the extended trunk the controller used
        m64 = deployed(pols[name], "grid", dtype=torch.float64)
        with torch.no_grad():
            P0 = m64(torch.as_tensor(y), torch.as_tensor(rows), torch.as_tensor(pp))[0].numpy()
        e = np.abs(P0 - P)
        f64["n"] += len(P); f64["max_abs_dP0_W"] = max(f64["max_abs_dP0_W"], float(e.max()))
        f64["n_over_1e9_W"] += int((e > 1e-9).sum())
        for filt in ("grid", "two_stage", "bisect"):
            try:
                s, _ = onnx_session(pols[name], name, filt, 1, tuple(torch.as_tensor(v[:1], dtype=torch.float32) for v in (y, rows, pp)))
                P32 = np.array([s.run(None, {"y": y[k:k + 1].astype(np.float32), "rows": rows[k:k + 1].astype(np.float32),
                                             "p_prev": pp[k:k + 1].astype(np.float32)})[0][0] for k in range(len(P))])
            except Exception as exc:
                tot.setdefault(filt, {})["error"] = repr(exc)
                continue
            e = np.abs(P32.astype(float) - P)
            t = tot.setdefault(filt, dict(n=0, max_abs_dP0_W=0.0, n_over_1e3_W=0, n_over_1e2_W=0))
            t["n"] += len(P); t["max_abs_dP0_W"] = max(t["max_abs_dP0_W"], float(e.max()))
            t["n_over_1e3_W"] += int((e > 1e-3).sum()); t["n_over_1e2_W"] += int((e > 1e-2).sum())
    res["per_variant_onnxruntime_float32_batch1"] = tot
    res["float64_grid_batched"] = f64
    res["provenance"] = provenance()
    write_json(OUT / "cl_equivalence.json", res)
    print(f"check-cl: {len(runs)} runs; float64 grid max |dP0| {f64['max_abs_dP0_W']:.2e} W; " +
          "; ".join(f"{k}: {v.get('n_over_1e3_W', '?')} of {v.get('n', '?')} steps > 1e-3 W" for k, v in tot.items()))
    for f in (OUT / "onnx").glob("*.onnx"):
        if f.name != f"{C.policy_name(VAR, C.SEEDS[0])}_{C.FILTER}.onnx":
            f.unlink()


def cmd_eval(a):
    """Closed-loop evaluation of the variant's policies (lmpc/policy/o7.py eval_jobs), lock-step batches."""
    jobs = C.eval_jobs(VAR)
    if a.n_sim:
        for j in jobs:
            j["n_sim"] = min(int(j["n_sim"]), a.n_sim)
    if a.list:
        for j in jobs:
            print(j["id"])
        print(f"{len(jobs)} jobs ({V()['gate_e']})")
        return
    from lmpc.mpc.batch_runner import run_jobs_batched
    run_jobs_batched(jobs, V()["gate_e"], a.shard, a.nshards, a.device, a.compile, batch=a.batch, policy_device="cpu")


def main():
    global VAR, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["wh", "select", "train", "policies", "diagnose", "latency", "check-cl", "eval"])
    ap.add_argument("--variant", choices=list(C.VARIANTS), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=6, help="eval: lock-step batch size")
    ap.add_argument("--rollout-batch", type=int, default=None, help="train: paths per batched plant (default TRAIN batch 16)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-cuda", action="store_true", help="latency: skip the CUDA graph")
    ap.add_argument("--epochs0", type=int, default=None)
    ap.add_argument("--epochs-round", type=int, default=None)
    ap.add_argument("--paths", type=int, default=None)
    ap.add_argument("--n-sim", type=int, default=None)
    ap.add_argument("--n-states", type=int, default=None)
    ap.add_argument("--n-calls", type=int, default=None)
    a = ap.parse_args()
    VAR = a.variant
    OUT = ROOT / "results" / C.VARIANTS[VAR]["gate_p"]
    torch.set_num_threads(1)
    {"wh": cmd_wh, "select": cmd_select, "train": cmd_train, "policies": cmd_policies, "diagnose": cmd_diagnose,
     "latency": cmd_latency, "check-cl": cmd_check_cl, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
