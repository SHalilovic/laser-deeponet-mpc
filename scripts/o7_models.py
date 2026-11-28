#!/usr/bin/env python3
"""Option O7: data, models and checks of the history-aware surrogates (lmpc/models/history.py).

    python scripts/o7_models.py build                 # data_o7/: S1 windows with the extended trunk, TiDE inputs (L = 10)
    python scripts/o7_models.py train --index i       # i = 0..4: msdh_s{i}; i = 5, 6: tide_L10_s3, s4
    python scripts/o7_models.py norms                 # hist_norm.npz of tide_L10_s0..s4 (policy features)
    python scripts/o7_models.py ready --variant tide|msdh   # exit 0 if the 5 members are complete
    python scripts/o7_models.py check-export          # CasADi = PyTorch, MPC solve test
    python scripts/o7_models.py check-runner          # lock-step batch runner = batch-1 runner (GPU, production solver)
    python scripts/o7_models.py offline               # S4 blind test of all models (CPU)

Pre-registered (21 Nov 2026, before any O7 run):
  * MSD-H = the MS-DeepONet of the main models (p 100, width 128, the G4 activation, 2 hidden layers in branch and
    trunk) with the trunk input extended by the past of L = 10 steps (75 values); same S1 windows, splits
    (split seed = seed), training protocol (lmpc/models/train.py TRAIN_DEFAULTS); seeds 0-4.
  * TiDE: tide_L10_s0..s2 of option O6 (copied, unchanged) and tide_L10_s3, s4 trained here with the O6 protocol
    (lmpc/models/tide.py train_tide, split seed = seed), so both ensembles have 5 members as the O2 ensemble.
  * Offline: the G4 blind protocol on the 36 S4 runs (seen = H, V, S; unseen = diagonal), with the references
    main_corner_s0..s4, lstm_s0..s2, ssar_s0..s2 on the same windows.
Writes results/O7M/.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json                    # noqa: E402
from lmpc.data.windows import blind_anchors, load_run                       # noqa: E402
from lmpc.models import history as H                                        # noqa: E402
from lmpc.models import tide as T                                           # noqa: E402

OUT = ROOT / "results" / "O7M"
DATA = ROOT / "data_o7"
WIN = DATA / "windows" / f"S1_Nh5_hist{H.HIST_L}.npz"
TIDE_DATA = DATA / f"tide_S1_L{H.HIST_L}.npz"
NH, N_PRED = 5, 320
PATHS = ["HorizontalScanPath", "VerticalScanPath", "SpiralScanPath", "DiagonalScanPath"]
SEEN = PATHS[:3]
PROFILES = ["persistent", "hf_random", "bang_bang"]
MSDH = [f"msdh_s{s}" for s in range(5)]
TIDE = [f"tide_L{H.HIST_L}_s{s}" for s in range(5)]
TRAIN_ITEMS = [("msdh", s) for s in range(5)] + [("tide", 3), ("tide", 4)]
MEMBERS = dict(tide=TIDE, msdh=MSDH)


def T0():
    return float(read_json(ROOT / "configs" / "solver_production.json")["T0"])


def runs_dir(a):
    return Path(a.runs) if getattr(a, "runs", None) else ROOT / "runs" / "data_G3"


def complete(name):
    f = ROOT / "models" / name / "meta.json"
    return f.exists() and read_json(f).get("status") == "done"


# ------------------------------------------------------------------------------------------ data
def cmd_build(a):
    if WIN.exists() and TIDE_DATA.exists():
        print("data_o7: exists, skipped")
        return
    man = read_json(ROOT / "data" / "manifest_G3.json")["S1"]
    with np.load(ROOT / "data" / "windows" / "S1_Nh5_temps.npz") as z:
        W1 = {k: z[k] for k in ("run", "anchor", "U", "Y", "S", "p_prev")}
    acc, acct = defaultdict(list), defaultdict(list)
    t0 = T0()
    chk = dict(max_abs_U=0.0, max_abs_Y=0.0, max_abs_S=0.0, max_abs_p_prev=0.0, n_windows=0)
    for i, r in enumerate(man):
        d = load_run(runs_dir(a) / r["file"])
        W = H.hist_windows(d, t0)
        sel = W1["run"] == i
        if not np.array_equal(W1["anchor"][sel], W["anchor"]):
            raise SystemExit(f"anchors of run {i} differ from the S1 windows")
        for k, key in (("U", "max_abs_U"), ("S", "max_abs_S"), ("p_prev", "max_abs_p_prev")):
            chk[key] = max(chk[key], float(np.abs(W[k] - W1[k][sel]).max()))
        chk["max_abs_Y"] = max(chk["max_abs_Y"], float(np.abs(W["Y"][:, :6] - W1["Y"][sel]).max()))
        chk["n_windows"] += len(W["S"])
        for k in ("U", "Y", "S", "p_prev"):
            acc[k].append(W[k].astype(np.float32))
        acc["anchor"].append(W["anchor"].astype(np.int32)); acc["run"].append(np.full(len(W["S"]), i, np.int32))
        X, C, S = T.tide_inputs(d, W["anchor"], H.HIST_L, NH, t0)
        if np.abs(H.make_trunk(W["Y"][:, :6], X, C[:, :H.HIST_L]) - W["Y"]).max() > 0:
            raise SystemExit(f"run {i}: extended trunk differs from the TiDE inputs")
        for k, v in (("XLB", X), ("COV", C), ("S", S)):
            acct[k].append(v.astype(np.float32))
        acct["run"].append(np.full(len(S), i, np.int32)); acct["anchor"].append(W["anchor"].astype(np.int32))
        if (i + 1) % 40 == 0 or i + 1 == len(man):
            print(f"  {i + 1}/{len(man)} runs", flush=True)
    WIN.parent.mkdir(parents=True, exist_ok=True)
    np.savez(WIN, **{k: np.concatenate(v) for k, v in acc.items()}, L=H.HIST_L, Nh=NH, T0=t0)
    np.savez(TIDE_DATA, **{k: np.concatenate(v) for k, v in acct.items()}, L=H.HIST_L, Nh=NH, T0=t0)
    chk["rule"] = "U, S, p_prev and the first 6 trunk values equal the S1 windows of the main models (all differences 0)"
    write_json(OUT / "build.json", dict(check=chk, provenance=provenance()))
    print(f"built {WIN.name} and {TIDE_DATA.name}: {chk['n_windows']} windows; |dU| {chk['max_abs_U']:.1e}, "
          f"|dY| {chk['max_abs_Y']:.1e}, |dS| {chk['max_abs_S']:.1e}")
    if max(chk[k] for k in ("max_abs_U", "max_abs_Y", "max_abs_S", "max_abs_p_prev")) > 1e-3:
        raise SystemExit("O7 windows differ from the S1 windows (results/O7M/build.json)")


def load_hist_windows():
    with np.load(WIN) as z:
        return {k: z[k].astype(np.float64) if z[k].dtype == np.float32 else z[k] for k in ("U", "Y", "S", "run", "p_prev", "anchor")}


# ------------------------------------------------------------------------------------------ training
def cmd_train(a):
    from lmpc.models.registry import selected_activation
    from lmpc.models.train import train_model
    kind, s = TRAIN_ITEMS[a.index]
    sp = read_json(ROOT / "data" / "splits_G3.json")["splits"][str(s)]
    cfg = dict(max_epochs=a.max_epochs) if a.max_epochs else None
    if kind == "msdh":
        name = f"msdh_s{s}"
        if complete(name):
            print(f"{name}: done, skipped"); return
        act = selected_activation() or read_json(ROOT / "models" / "main_corner_s0" / "meta.json")["spec"]["activation"]
        spec = dict(kind="msdeeponet", p=100, width=128, activation=act, trunk=H.TRUNK, horizon=NH, L=H.HIST_L)
        meta = train_model(load_hist_windows(), sp["train"], sp["val"], spec, ROOT / "models" / name, seed=s,
                           device=a.device, train_cfg=cfg, extra_meta=dict(name=name, data=str(WIN.relative_to(ROOT)),
                                                                           group="O7 MSD-H"))
    else:
        name = f"tide_L{H.HIST_L}_s{s}"
        if complete(name):
            print(f"{name}: done, skipped"); return
        with np.load(TIDE_DATA) as z:
            data = {k: z[k] for k in ("XLB", "COV", "S", "run")}
        meta = T.train_tide(data, sp["train"], sp["val"], H.HIST_L, ROOT / "models" / name, seed=s, device=a.device,
                            train_cfg=cfg)
    print(f"{name}: best epoch {meta['best_epoch']} of {meta['epochs_run']}, val RMSE "
          f"{meta['metrics']['val']['rmse_horizon_K']:.2f} K ({meta['wall_s'] / 60:.1f} min)")


def cmd_norms(a):
    W = load_hist_windows()
    for s, name in enumerate(TIDE):
        f = ROOT / "models" / name / T.HIST_NORM
        if f.exists():
            continue
        tr = read_json(ROOT / "models" / name / "meta.json")["train_runs"]
        idx = np.where(np.isin(W["run"], tr))[0]
        Uf = W["U"][idx].reshape(len(idx), -1)
        Y, S = W["Y"][idx], W["S"][idx]
        np.savez(f, u_mean=Uf.mean(0), u_std=Uf.std(0) + 1e-6, y_mean=Y.mean(0), y_std=Y.std(0) + 1e-6,
                 s_mean=S.mean(0), s_std=S.std(0) + 1e-6)
        print(f"{name}: {T.HIST_NORM} written ({len(idx)} training windows)")


def cmd_ready(a):
    names = MEMBERS[a.variant]
    miss = [n for n in names if not complete(n)]
    if a.variant == "tide":
        miss += [f"{n}/{T.HIST_NORM}" for n in names if complete(n) and not (ROOT / "models" / n / T.HIST_NORM).exists()]
    if not (OUT / "export_check.json").exists() or read_json(OUT / "export_check.json").get("failed"):
        miss.append("results/O7M/export_check.json (passed)")
    if not (OUT / "runner_check.json").exists() or not read_json(OUT / "runner_check.json").get("passed"):
        miss.append("results/O7M/runner_check.json (passed)")
    print("ready" if not miss else "waiting for: " + ", ".join(miss))
    raise SystemExit(0 if not miss else 1)


# ------------------------------------------------------------------------------------------ checks
def cmd_check_export(a):
    from lmpc.models.ensemble import EnsembleSurrogate
    from lmpc.models.loader import load_surrogate
    from lmpc.mpc.casadi_export import export_check
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    W = load_hist_windows()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(W["S"]), size=min(a.n, len(W["S"])), replace=False)
    out, failed = dict(export={}, solve={}), []
    for name in TIDE + MSDH:
        r = export_check(load_surrogate(name), W["U"][idx], W["Y"][idx], n_grad=min(100, len(idx)))
        out["export"][name] = r
        print(f"{name}: output {r['max_abs_output_diff_K']:.1e} K, Jacobian {r['max_rel_jacobian_diff']:.1e}", flush=True)
        if r["max_abs_output_diff_K"] > 1e-6 or r["max_rel_jacobian_diff"] > 1e-6:
            failed.append(name)
    js = rng.choice(len(W["S"]), size=min(a.n_solve, len(W["S"])), replace=False)
    ctl = {"tide_s0": (load_surrogate(TIDE[0]), True), "tide_ens": (EnsembleSurrogate.from_names(TIDE), True),
           "msdh_s0": (load_surrogate(MSDH[0]), True), "msdh_ens": (EnsembleSurrogate.from_names(MSDH), True),
           "main_corner_s0": (load_surrogate("main_corner_s0"), False),
           "O2 ens": (EnsembleSurrogate.from_names([f"main_corner_s{s}" for s in range(5)]), False)}
    for name, (sur, hist) in ctl.items():
        mpc = SurrogateMPC(sur, MPCConfig(delta=[16.0] * NH))
        ts, ok = [], 0
        for i in js:
            y = W["Y"][i] if hist else W["Y"][i][:6]
            r = mpc.solve(y, W["U"][i][:, 1:].reshape(-1), float(W["p_prev"][i]))
            ts.append(r["solve_s"]); ok += bool(r["success"])
        out["solve"][name] = dict(n=len(js), success=ok, median_ms=1e3 * float(np.median(ts)), mean_ms=1e3 * float(np.mean(ts)),
                                  p95_ms=1e3 * float(np.percentile(ts, 95)))
        print(f"MPC {name}: {ok}/{len(js)} solved, median {1e3 * np.median(ts):.0f} ms", flush=True)
    out.update(failed=failed, rule="fails above 1e-6 K (outputs) or 1e-6 (relative Jacobian)", delta_K=16.0,
               provenance=provenance())
    write_json(OUT / "export_check.json", out)
    if failed:
        raise SystemExit(f"CasADi export differs from PyTorch: {failed}")


def cmd_check_runner(a):
    """Two short closed loops (TiDE with history and margins + rollout; MSD-H without) on the production solver:
    lock-step batch vs one batch-1 run each; all logged arrays must agree (expected: bitwise)."""
    from lmpc.experiments import EVAL_PATHS
    from lmpc.models.history import history_wrap
    from lmpc.models.loader import load_surrogate
    from lmpc.mpc.batch_runner import run_closed_loop_batch
    from lmpc.mpc.closed_loop import mpc_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    from lmpc.solver import SolverConfig
    cfg = SolverConfig.from_json(ROOT / "configs" / "solver_production.json")
    N = a.n_sim or 25
    specs = [EVAL_PATHS["Vertical"], EVAL_PATHS["Diagonal"]]
    mk = [lambda: history_wrap(mpc_controller(SurrogateMPC(load_surrogate(TIDE[0]), MPCConfig(delta=[12.0] * NH))), T0=cfg.T0),
          lambda: history_wrap(mpc_controller(SurrogateMPC(load_surrogate(MSDH[0]), MPCConfig(delta=0.0))), T0=cfg.T0)]
    roll = [True, False]
    coords = [path_coords(p, N, NH, cfg.dt_control, cfg.sigma) for p in specs]
    t0 = time.time()
    single = [run_closed_loop(mk[i](), Plant(cfg, specs[i], N + 12, device=a.device, compile_rhs=a.compile), coords[i], N, NH,
                              cfg.T0, cfg.dt_control, rollout=roll[i]) for i in range(2)]
    t1 = time.time()
    batch = run_closed_loop_batch([m() for m in mk], Plant(cfg, specs, N + 12, device=a.device, compile_rhs=a.compile), coords, N,
                                  NH, cfg.T0, cfg.dt_control, [12.0, 12.0], roll)
    t2 = time.time()
    diffs = {}
    for i in range(2):
        for k in sorted(set(single[i]) & set(batch[i]) - {"wall_s", "ctrl_s", "plant_s", "rollout_s", "solve_s", "status"}):
            va, vb = np.asarray(single[i][k]), np.asarray(batch[i][k])
            if va.dtype != object:
                diffs[f"run{i}:{k}"] = float(np.max(np.abs(va.astype(float) - vb.astype(float))))
    worst = max(diffs.values())
    res = dict(n_sim=N, max_abs_diff=worst, diffs=diffs, passed=bool(worst <= 1e-9), tolerance=1e-9,
               single_s=t1 - t0, batch_s=t2 - t1, device=a.device, compiled=a.compile, provenance=provenance())
    write_json(OUT / "runner_check.json", res)
    print(f"lock-step runner vs batch-1 runner: max difference {worst:.2e} ({'passed' if res['passed'] else 'FAILED'}); "
          f"{t1 - t0:.0f} s single, {t2 - t1:.0f} s batch")
    if not res["passed"]:
        raise SystemExit("lock-step runner differs from the batch-1 runner")


# ------------------------------------------------------------------------------------------ offline test
def cmd_offline(a):
    from lmpc.eval.offline import blind_errors, metrics
    from lmpc.models.loader import load_surrogate
    from lmpc.models.store import is_complete
    from lmpc.models.registry import model_dir
    torch.set_num_threads(1)
    man = read_json(ROOT / "data" / "manifest_G3.json")["S4"]
    t0 = T0()
    runs = [dict(path_type=r["path_type"], profile=r["profile"], data=load_run(runs_dir(a) / r["file"])) for r in man]
    hw = [H.hist_windows(r["data"], t0, anchors=blind_anchors(len(r["data"]["tmax"]), NH, N_PRED)) for r in runs]
    errs, info = {}, {}
    for name in TIDE + MSDH:
        sur = load_surrogate(name)
        errs[name] = [sur.predict(w["U"], w["Y"]) - w["S"] for w in hw]
        info[name] = dict(group="TiDE (L = 10)" if name.startswith("tide") else "MSD-H", seed=int(name[-1]))
    for m, g, ns in (("main_corner", "MS-DeepONet", 5), ("lstm", "LSTM", 3), ("ssar", "SS-AR", 3)):
        for s in range(ns):
            name = f"{m}_s{s}"
            if not is_complete(model_dir(name)):
                print(f"  {name}: not found, skipped"); continue
            sur = load_surrogate(name)
            errs[name] = [blind_errors(sur, r["data"], n_pred=N_PRED)[0] for r in runs]
            info[name] = dict(group=g, seed=s)
    res = {}
    for name, e in errs.items():
        r = dict(info[name])
        for kind, keep in (("seen", lambda x: x["path_type"] in SEEN), ("unseen", lambda x: x["path_type"] == PATHS[3])):
            r[kind] = metrics(np.concatenate([ee for x, ee in zip(runs, e) if keep(x)]))
            S = np.concatenate([w["S"] for x, w in zip(runs, hw) if keep(x)])
            E = np.concatenate([ee for x, ee in zip(runs, e) if keep(x)])
            band = (S >= 740) & (S <= 820)
            r[kind]["band_740_820_rmse_K"] = float(np.sqrt(np.mean(E[band] ** 2)))
            r[kind]["band_740_820_q95_abs_K"] = float(np.quantile(np.abs(E[band]), 0.95))
        by = defaultdict(list)
        for x, ee in zip(runs, e):
            by[(x["path_type"], x["profile"])].append(float(np.sqrt(np.mean(ee ** 2))))
        r["table1"] = {p: {q: float(np.mean(by[(p, q)])) for q in PROFILES} for p in PATHS}
        res[name] = r
    groups = defaultdict(list)
    for n, r in res.items():
        groups[r["group"]].append(n)
    table = []
    for g, names in groups.items():
        for p in PATHS:
            v = [np.mean([res[n]["table1"][p][q] for q in PROFILES]) for n in names]
            table.append(dict(group=g, path=p, n_seeds=len(v), **{q: round(float(np.mean([res[n]["table1"][p][q] for n in names])), 3)
                                                                  for q in PROFILES},
                              mean_over_classes=round(float(np.mean(v)), 3),
                              sd_over_seeds=round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else ""))
    write_json(OUT / "offline.json", dict(models=res, groups=groups, protocol="blind, Nh = 5, 320 predicted steps per S4 run; "
                                          "seen = H, V, S; unseen = diagonal", provenance=provenance()))
    with open(OUT / "offline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "seed", "seen_rmse_h", "unseen_rmse_h", "seen_rmse_1", "unseen_rmse_1",
                    "seen_band_rmse", "unseen_band_rmse", "seen_band_q95", "unseen_band_q95"])
        for n, r in res.items():
            w.writerow([n, r["group"], r["seed"]] + [round(r[k][m], 3) for m in ("rmse_horizon_K", "rmse_1step_K") for k in ("seen", "unseen")]
                       + [round(r[k][m], 3) for m in ("band_740_820_rmse_K", "band_740_820_q95_abs_K") for k in ("seen", "unseen")])
    with open(OUT / "table1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    for g, names in groups.items():
        se = [res[n]["seen"]["rmse_horizon_K"] for n in names]; un = [res[n]["unseen"]["rmse_horizon_K"] for n in names]
        print(f"  {g:16s} seen {np.mean(se):6.2f} K  unseen {np.mean(un):6.2f} K  ({len(names)} seeds)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "norms", "ready", "check-export", "check-runner", "offline"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--variant", choices=["tide", "msdh"], default="tide")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--runs", default=None, help="run files (default runs/data_G3)")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-solve", type=int, default=50)
    ap.add_argument("--n-sim", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "norms": cmd_norms, "ready": cmd_ready, "check-export": cmd_check_export,
     "check-runner": cmd_check_runner, "offline": cmd_offline}[a.cmd](a)


if __name__ == "__main__":
    main()
