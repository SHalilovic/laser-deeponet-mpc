#!/usr/bin/env python3
"""Gate G4: offline evaluation on the test set S4 (blind protocol, Sec. 3.4).

    python scripts/g4_offline_eval.py [--runs runs/data_G3] [--device cpu]

Writes to results/G4/:
  offline_table1.json/.csv  main corner and base models, 5 seeds: horizon RMSE per path and
                            excitation class (mean over 3 realizations), mean and sd over seeds
  offline_ablation.json/.csv horizon / trunk / p / width ablations and the noise study:
                            seen = mean and sd over the H, V, S paths, unseen = diagonal
  offline_baselines.json    MS-DeepONet vs SS-AR vs LSTM: 1-step and horizon RMSE, per-step
                            error growth, CPU latency (batch 1)
  offline_traces.npz        predictions on one realization per path and class (figures)
  model_summary.csv         training summary of every model (epochs, time, validation RMSE)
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
from lmpc.common import provenance, read_json, write_json     # noqa: E402
from lmpc.data.windows import load_run                         # noqa: E402
from lmpc.eval.offline import blind_errors, metrics, trunk_kind  # noqa: E402
from lmpc.models.registry import SEEDS, model_dir, model_list, selected_activation  # noqa: E402
from lmpc.models.store import Surrogate, is_complete          # noqa: E402

PATHS = ["HorizontalScanPath", "VerticalScanPath", "SpiralScanPath", "DiagonalScanPath"]
SEEN = PATHS[:3]
PROFILES = ["persistent", "hf_random", "bang_bang"]
NOISE = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
N_PRED = 320


def load(name, device):
    d = model_dir(name)
    return Surrogate(d, device=device) if is_complete(d) else None


def per_run(sur, runs, sigma=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for r in runs:
        e, _ = blind_errors(sur, r["data"], n_pred=N_PRED, noise_sigma=sigma, rng=rng)
        out.append(e)
    return out


def table1(models_by_group, runs):
    res = {}
    for group, names in models_by_group.items():
        cells = defaultdict(list)        # (path, profile) -> [rmse per seed]
        per_path = defaultdict(list)
        worst = defaultdict(list)
        for name, sur in names:
            errs = per_run(sur, runs)
            by = defaultdict(list)
            for r, e in zip(runs, errs):
                by[(r["path_type"], r["profile"])].append(e)
            for p in PATHS:
                vals = []
                for q in PROFILES:
                    v = float(np.mean([np.sqrt(np.mean(e ** 2)) for e in by[(p, q)]]))
                    cells[(p, q)].append(v)
                    vals.append(v)
                per_path[p].append(float(np.mean(vals)))
                worst[p].append(float(max(np.abs(e).max() for q in PROFILES for e in by[(p, q)])))
        res[group] = {p: {**{q: dict(mean=float(np.mean(cells[(p, q)])), sd=float(np.std(cells[(p, q)])),
                                      per_seed=cells[(p, q)]) for q in PROFILES},
                          "mean_over_classes": dict(mean=float(np.mean(per_path[p])), sd=float(np.std(per_path[p])),
                                                    per_seed=per_path[p]),
                          "max_abs_K": dict(mean=float(np.mean(worst[p])), max=float(np.max(worst[p])),
                                            per_seed=worst[p])} for p in PATHS}
        res[group]["n_seeds"] = len(names)
    return res


def seen_unseen(sur, runs, sigma=0.0):
    errs = per_run(sur, runs, sigma=sigma)
    by = defaultdict(list)
    for r, e in zip(runs, errs):
        by[r["path_type"]].append(e)
    vals = {p: float(np.sqrt(np.mean(np.concatenate(by[p]) ** 2))) for p in PATHS}
    seen = np.array([vals[p] for p in SEEN])
    return dict(seen_mean=float(seen.mean()), seen_sd=float(seen.std()), unseen=vals["DiagonalScanPath"],
                per_path=vals)


def latency_ms(sur, run, n=200):
    _, W = blind_errors(sur, run, n_pred=N_PRED)
    U, Y = W["U"][:1], W["Y"][:1]
    if sur.kind == "ssar":
        Y = Y[:, :1]
    Ut = torch.as_tensor(U, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    sur.model.float()
    for k in sur.t:
        sur.t[k] = sur.t[k].float()
    with torch.no_grad():
        for _ in range(20):
            sur.forward_t(Ut, Yt)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            sur.forward_t(Ut, Yt)
            ts.append(time.perf_counter() - t0)
    return dict(mean=1e3 * float(np.mean(ts)), median=1e3 * float(np.median(ts)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "data_G3")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    man = read_json(ROOT / "data" / "manifest_G3.json")
    runs = []
    for r in man["S4"]:
        d = load_run(a.runs / r["file"])
        runs.append(dict(path_type=r["path_type"], profile=r["profile"], realization=r["realization"], data=d))
    out_dir = ROOT / "results" / "G4"
    act = selected_activation()
    ml = model_list(act)
    prov = provenance(activation=act)

    # ---- model summary
    with open(out_dir / "model_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "group", "data", "seed", "activation", "best_epoch", "epochs_run", "wall_s",
                    "time_to_best_s", "val_rmse_K", "train_rmse_K", "device"])
        for m in ml:
            mf = model_dir(m["name"]) / "meta.json"
            if mf.exists():
                mt = json.loads(mf.read_text())
                w.writerow([m["name"], m["group"], m["data"], m["seed"], m["spec"].get("activation", ""),
                            mt["best_epoch"], mt["epochs_run"], round(mt["wall_s"], 1), round(mt["time_to_best_s"], 1),
                            round(mt["metrics"]["val"]["rmse_horizon_K"], 3),
                            round(mt["metrics"]["train"]["rmse_horizon_K"], 3), mt["device"]])

    # ---- Table 1
    groups = {}
    for g, prefix in (("corner", "main_corner_s"), ("base", "main_base_s")):
        groups[g] = [(f"{prefix}{s}", sur) for s in SEEDS if (sur := load(f"{prefix}{s}", a.device)) is not None]
    t1 = table1(groups, runs)
    write_json(out_dir / "offline_table1.json", dict(table=t1, protocol="blind, Nh-step windows, 320 predicted "
                                                     "steps per run, 3 realizations per cell", provenance=prov))
    with open(out_dir / "offline_table1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "model"] + [f"{q}_mean" for q in PROFILES] + [f"{q}_sd" for q in PROFILES]
                   + ["mean", "mean_sd", "max_abs_worst"])
        for p in PATHS:
            for g in t1:
                c = t1[g][p]
                w.writerow([p, g] + [round(c[q]["mean"], 2) for q in PROFILES] + [round(c[q]["sd"], 2) for q in PROFILES]
                           + [round(c["mean_over_classes"]["mean"], 2), round(c["mean_over_classes"]["sd"], 2),
                              round(c["max_abs_K"]["max"], 1)])
    print("Table 1 written")

    # ---- ablations (offline) and noise study
    abl = {}
    for name in ["main_corner_s0", "abl_Nh3_s0", "abl_Nh7_s0", "abl_Nh10_s0", "abl_trunk_loc_s0",
                 "abl_trunk_both_s0", "abl_p50_s0", "abl_p150_s0", "abl_w64_s0", "abl_w256_s0"]:
        sur = load(name, a.device)
        if sur is not None:
            abl[name] = seen_unseen(sur, runs)
    noise = {}
    for name in ["main_corner_s0", "abl_trunk_loc_s0", "abl_trunk_both_s0"]:
        sur = load(name, a.device)
        if sur is not None:
            noise[name] = {str(s): seen_unseen(sur, runs, sigma=s) for s in NOISE}
    write_json(out_dir / "offline_ablation.json", dict(ablation=abl, noise=noise, noise_sigmas_K=NOISE,
                                                       provenance=prov))
    with open(out_dir / "offline_ablation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "sigma_K", "seen_mean", "seen_sd", "unseen"])
        for n, v in abl.items():
            w.writerow([n, 0.0, round(v["seen_mean"], 2), round(v["seen_sd"], 2), round(v["unseen"], 2)])
        for n, vs in noise.items():
            for s, v in vs.items():
                w.writerow([n, s, round(v["seen_mean"], 2), round(v["seen_sd"], 2), round(v["unseen"], 2)])
    print("ablations written")

    # ---- baselines (offline)
    base = {}
    for name in ["main_corner_s0", "ssar_s0", "ssar_s1", "ssar_s2", "lstm_s0", "lstm_s1", "lstm_s2"]:
        sur = load(name, a.device)
        if sur is None:
            continue
        errs = per_run(sur, runs)
        res = {}
        for kind, sel in (("seen", lambda r: r["path_type"] in SEEN),
                          ("unseen", lambda r: r["path_type"] == "DiagonalScanPath")):
            e = np.concatenate([x for r, x in zip(runs, errs) if sel(r)])
            res[kind] = metrics(e)
        res["latency_cpu_batch1_ms"] = latency_ms(Surrogate(model_dir(name), device="cpu"), runs[0]["data"])
        base[name] = res
    write_json(out_dir / "offline_baselines.json", dict(models=base, provenance=prov))
    print("baselines written")

    # ---- traces for the offline figure (one realization per path and class)
    tr = {}
    for name in ("main_corner_s0", "main_base_s0"):
        sur = load(name, a.device)
        if sur is None:
            continue
        for r in runs:
            if r["realization"] != 0:
                continue
            e, W = blind_errors(sur, r["data"], n_pred=N_PRED)
            key = f"{name}__{r['path_type']}__{r['profile']}"
            tr[key + "__pred"] = (e + W["S"]).ravel()
            tr[key + "__truth"] = W["S"].ravel()
    np.savez_compressed(out_dir / "offline_traces.npz", **tr)
    print("traces written; done")


if __name__ == "__main__":
    main()
