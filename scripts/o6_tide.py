#!/usr/bin/env python3
"""Option O6, part A: information-matched TiDE baseline (R2.1), offline (lmpc/models/tide.py).

    python scripts/o6_tide.py build                  # data_o6/tide_S1_L20.npz from runs/data_G3 (S1 runs)
    python scripts/o6_tide.py train --index i        # i = 0..8: (L, seed) = (L_GRID x SEEDS)[i]
    python scripts/o6_tide.py select                 # look-back L by validation loss
    python scripts/o6_tide.py eval [--device cpu]    # S4 test runs, blind protocol, with the references

Pre-registered (20 Nov 2026, before any O6 run):
  * inputs, architecture, hyperparameters and training protocol: lmpc/models/tide.py;
  * L* = the look-back with the lowest mean (over seeds 0-2) best validation MSE (standardized; the
    target scaling is the same for every L); all 9 models are reported;
  * test: the blind protocol of G4 (lmpc/eval/offline.py: non-overlapping Nh-step windows, 320
    predicted steps per S4 run); seen = H, V, S paths, unseen = diagonal; the same windows for every
    model; references recomputed here: main_corner_s0-s2, lstm_s0-s2, ssar_s0-s2 (G4 models);
  * latency: batch 1, float32, CPU, median of 200 forward passes (as G4 latency_ms).
Writes results/O6A/: tide_build.json (input consistency with the S1 windows), tide_selection.json,
offline_o6.json, offline_o6.csv (per model), table1_o6.csv (per path and excitation class).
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
from lmpc.common import provenance, read_json, write_json                       # noqa: E402
from lmpc.data.windows import blind_anchors, load_run                          # noqa: E402
from lmpc.models import tide as T                                              # noqa: E402

OUT = ROOT / "results" / "O6A"
DATA = ROOT / "data_o6" / f"tide_S1_L{T.L_MAX}.npz"
NH = 5
N_PRED = 320
PATHS = ["HorizontalScanPath", "VerticalScanPath", "SpiralScanPath", "DiagonalScanPath"]
SEEN = PATHS[:3]
PROFILES = ["persistent", "hf_random", "bang_bang"]
REFS = [f"{m}_s{s}" for m in ("main_corner", "lstm", "ssar") for s in T.SEEDS]
GRID = [(L, s) for L in T.L_GRID for s in T.SEEDS]


def T0():
    return float(read_json(ROOT / "configs" / "solver_production.json")["T0"])


def runs_dir(a):
    return Path(a.runs) if a.runs else ROOT / "runs" / "data_G3"


def model_folder(L, s):
    return ROOT / "models" / f"tide_L{L}_s{s}"


def cmd_build(a):
    if DATA.exists():
        print(f"{DATA.name}: exists, skipped")
        return
    man = read_json(ROOT / "data" / "manifest_G3.json")["S1"]
    with np.load(ROOT / "data" / "windows" / "S1_Nh5_temps.npz") as z:
        W = {k: z[k] for k in ("run", "anchor", "U", "Y", "S")}
    acc = defaultdict(list)
    t0, chk = T0(), dict(max_abs_U=0.0, max_abs_Y=0.0, max_abs_S=0.0, max_abs_tmax_lookback0=0.0, n_windows=0)
    for i, r in enumerate(man):
        d = load_run(runs_dir(a) / r["file"])
        N = len(d["tmax"])
        anchors = np.arange(0, N - NH)                                       # as build_windows (stride 1)
        X, C, S = T.tide_inputs(d, anchors, T.L_MAX, NH, t0)
        sel = W["run"] == i                                                  # the MS-DeepONet windows of this run
        if not np.array_equal(W["anchor"][sel], anchors):
            raise SystemExit(f"anchors of run {i} differ from the S1 windows")
        chk["max_abs_U"] = max(chk["max_abs_U"], float(np.abs(C[:, T.L_MAX:, :5] - W["U"][sel]).max()))
        chk["max_abs_Y"] = max(chk["max_abs_Y"], float(np.abs(C[:, T.L_MAX:, 5] - W["Y"][sel][:, 1:]).max()))
        chk["max_abs_S"] = max(chk["max_abs_S"], float(np.abs(S - W["S"][sel]).max()))
        chk["max_abs_tmax_lookback0"] = max(chk["max_abs_tmax_lookback0"], float(np.abs(X[:, -1] - W["Y"][sel][:, 0]).max()))
        chk["n_windows"] += len(S)
        for k, v in (("XLB", X), ("COV", C), ("S", S)):
            acc[k].append(v.astype(np.float32))
        acc["run"].append(np.full(len(S), i, np.int32))
        acc["anchor"].append(anchors.astype(np.int32))
        if (i + 1) % 40 == 0 or i + 1 == len(man):
            print(f"  {i + 1}/{len(man)} runs", flush=True)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DATA, **{k: np.concatenate(v) for k, v in acc.items()}, L=T.L_MAX, Nh=NH, T0=t0)
    chk["rule"] = ("horizon covariate rows = MS-DeepONet branch rows U and trunk look-ahead Y[1:]; last look-back "
                   "target = trunk Y[0] = tmax[j]; target = S (all differences must be 0)")
    write_json(OUT / "tide_build.json", dict(check=chk, provenance=provenance()))
    print(f"built {DATA.name}: {chk['n_windows']} windows; |dU| {chk['max_abs_U']:.1e}, |dY| {chk['max_abs_Y']:.1e}, "
          f"|dS| {chk['max_abs_S']:.1e}")
    if max(chk["max_abs_U"], chk["max_abs_Y"], chk["max_abs_S"], chk["max_abs_tmax_lookback0"]) > 1e-3:
        raise SystemExit("TiDE inputs differ from the S1 windows (see results/O6A/tide_build.json)")


def cmd_train(a):
    L, s = GRID[a.index] if a.L is None else (a.L, a.seed)
    out = model_folder(L, s)
    if (out / "meta.json").exists():
        print(f"tide_L{L}_s{s}: done, skipped")
        return
    with np.load(DATA) as z:
        data = {k: z[k] for k in ("XLB", "COV", "S", "run")}
    sp = read_json(ROOT / "data" / "splits_G3.json")["splits"][str(s)]
    cfg = dict(max_epochs=a.max_epochs) if a.max_epochs else None
    meta = T.train_tide(data, sp["train"], sp["val"], L, out, seed=s, device=a.device, train_cfg=cfg)
    print(f"tide_L{L}_s{s}: best epoch {meta['best_epoch']} of {meta['epochs_run']}, val RMSE "
          f"{meta['metrics']['val']['rmse_horizon_K']:.2f} K ({meta['wall_s'] / 60:.1f} min)")


def cmd_select(a):
    rows = {}
    for L, s in GRID:
        m = read_json(model_folder(L, s) / "meta.json")
        rows[f"L{L}_s{s}"] = dict(L=L, seed=s, best_val_mse_std=m["best_val_mse_std"],
                                  val_rmse_K=m["metrics"]["val"]["rmse_horizon_K"], best_epoch=m["best_epoch"],
                                  epochs_run=m["epochs_run"], wall_s=m["wall_s"])
    mean = {L: float(np.mean([rows[f"L{L}_s{s}"]["best_val_mse_std"] for s in T.SEEDS])) for L in T.L_GRID}
    Ls = min(mean, key=mean.get)
    write_json(OUT / "tide_selection.json", dict(rule="look-back with the lowest mean best validation MSE over seeds 0-2",
                                                 mean_val_mse_std={str(k): v for k, v in mean.items()}, selected_L=Ls,
                                                 models=rows, provenance=provenance()))
    print(f"selected L = {Ls} (mean validation MSE " + ", ".join(f"L{k}: {v:.5f}" for k, v in mean.items()) + ")")


def latency_ms(fn, n=200):
    with torch.no_grad():
        for _ in range(20):
            fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return dict(mean=1e3 * float(np.mean(ts)), median=1e3 * float(np.median(ts)))


def cmd_eval(a):
    from lmpc.eval.offline import blind_errors, metrics
    from lmpc.models.registry import model_dir
    from lmpc.models.store import Surrogate, is_complete
    torch.set_num_threads(1)
    man = read_json(ROOT / "data" / "manifest_G3.json")["S4"]
    runs = [dict(path_type=r["path_type"], profile=r["profile"], realization=r["realization"],
                 data=load_run(runs_dir(a) / r["file"])) for r in man]
    sel = read_json(OUT / "tide_selection.json")["selected_L"]
    t0 = T0()
    errs, lat, info = {}, {}, {}
    for L, s in GRID:
        sur = T.TiDESurrogate(model_folder(L, s), device="cpu")
        e = []
        for r in runs:
            N = len(r["data"]["tmax"])
            X, C, S = T.tide_inputs(r["data"], blind_anchors(N, NH, N_PRED), L, NH, t0)
            e.append(sur.predict(X, C) - S)
        name = f"tide_L{L}_s{s}"
        errs[name] = e
        X1, C1, _ = T.tide_inputs(runs[0]["data"], [0], L, NH, t0)
        m32 = T.TiDESurrogate(model_folder(L, s), device="cpu", dtype=torch.float32)
        x1, c1 = (torch.as_tensor(v, dtype=torch.float32) for v in T._std(m32.norm, X1, C1))
        lat[name] = latency_ms(lambda: m32.model(x1, c1))
        info[name] = dict(group=f"TiDE L{L}", seed=s, selected=(L == sel))
    for name in REFS:
        d = model_dir(name)
        if not is_complete(d):
            print(f"  {name}: not found, skipped")
            continue
        sur = Surrogate(d, device="cpu")
        errs[name] = [blind_errors(sur, r["data"], n_pred=N_PRED)[0] for r in runs]
        _, W = blind_errors(sur, runs[0]["data"], n_pred=N_PRED)
        U1 = torch.as_tensor(W["U"][:1], dtype=torch.float32)
        Y1 = torch.as_tensor(W["Y"][:1, :1] if sur.kind == "ssar" else W["Y"][:1], dtype=torch.float32)
        s32 = Surrogate(d, device="cpu", dtype=torch.float32)
        lat[name] = latency_ms(lambda: s32.forward_t(U1, Y1))
        info[name] = dict(group={"main": "MS-DeepONet", "lstm": "LSTM", "ssar": "SS-AR"}[name.split("_")[0]],
                          seed=int(name[-1]), selected=True)
    res, table = {}, []
    for name, e in errs.items():
        r = dict(info[name], latency_cpu_batch1_ms=lat[name])
        for kind, keep in (("seen", lambda x: x["path_type"] in SEEN), ("unseen", lambda x: x["path_type"] == PATHS[3])):
            r[kind] = metrics(np.concatenate([ee for x, ee in zip(runs, e) if keep(x)]))
        by = defaultdict(list)
        for x, ee in zip(runs, e):
            by[(x["path_type"], x["profile"])].append(float(np.sqrt(np.mean(ee ** 2))))
        r["table1"] = {p: {q: float(np.mean(by[(p, q)])) for q in PROFILES} for p in PATHS}
        res[name] = r
    groups = defaultdict(list)
    for name, r in res.items():
        if r["selected"]:
            groups[r["group"] if not r["group"].startswith("TiDE") else "TiDE (selected L)"].append(name)
    for g, names in groups.items():
        for p in PATHS:
            v = [np.mean([res[n]["table1"][p][q] for q in PROFILES]) for n in names]
            table.append(dict(group=g, path=p, n_seeds=len(v), **{q: round(float(np.mean([res[n]["table1"][p][q] for n in names])), 3)
                                                                  for q in PROFILES},
                              mean_over_classes=round(float(np.mean(v)), 3), sd_over_seeds=round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else ""))
    write_json(OUT / "offline_o6.json", dict(models=res, selected_L=sel, groups=groups, protocol="blind, Nh = 5, 320 predicted "
                                             "steps per S4 run; seen = H, V, S; unseen = diagonal", provenance=provenance()))
    with open(OUT / "offline_o6.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "seed", "selected", "seen_rmse_h", "unseen_rmse_h", "seen_rmse_1", "unseen_rmse_1",
                    "seen_max_abs", "unseen_max_abs", "latency_ms_median"])
        for n, r in res.items():
            w.writerow([n, r["group"], r["seed"], r["selected"], round(r["seen"]["rmse_horizon_K"], 3),
                        round(r["unseen"]["rmse_horizon_K"], 3), round(r["seen"]["rmse_1step_K"], 3),
                        round(r["unseen"]["rmse_1step_K"], 3), round(r["seen"]["max_abs_K"], 2), round(r["unseen"]["max_abs_K"], 2),
                        round(r["latency_cpu_batch1_ms"]["median"], 4)])
    with open(OUT / "table1_o6.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    for g, names in groups.items():
        se = [res[n]["seen"]["rmse_horizon_K"] for n in names]; un = [res[n]["unseen"]["rmse_horizon_K"] for n in names]
        print(f"  {g:20s} seen {np.mean(se):6.2f} K  unseen {np.mean(un):6.2f} K  ({len(names)} seeds)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "select", "eval"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", default=None, help="run files (default runs/data_G3)")
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "select": cmd_select, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
