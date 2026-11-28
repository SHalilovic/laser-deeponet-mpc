#!/usr/bin/env python3
"""Option O3, step 4: offline evaluation of the retrained models (blind protocol of G4).

    python scripts/o3_offline_eval.py [--runs runs/data_G3] [--device cpu]

Writes results/O3G4/:
  offline_table1.json/.csv   cl_corner_s0..4 and main_corner_s0..4 on the test set S4 (same
                             runs, same protocol as v3 results/G4/offline_table1)
  validation.json            horizon RMSE of both model sets on (a) the S1 validation runs of
                             each seed (identical runs for both) and (b) the closed-loop
                             validation runs of data_o3/splits.json
  model_summary.csv          epochs, time, validation RMSE of the retrained models
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json     # noqa: E402
from lmpc.data.windows import load_run                         # noqa: E402
from lmpc.models.registry import model_dir                     # noqa: E402
from lmpc.models.store import Surrogate, is_complete           # noqa: E402

spec = importlib.util.spec_from_file_location("g4eval", ROOT / "scripts" / "g4_offline_eval.py")
G4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G4)


def rmse(sur, W, idx):
    if len(idx) == 0:
        return None
    out = []
    for i in range(0, len(idx), 20000):
        j = idx[i:i + 20000]
        out.append(sur.predict(W["U"][j], W["Y"][j]) - W["S"][j])
    e = np.concatenate(out)
    return dict(rmse_horizon_K=float(np.sqrt(np.mean(e ** 2))), rmse_per_step_K=np.sqrt(np.mean(e ** 2, 0)).tolist(),
                mean_signed_K=float(e.mean()), n_windows=int(len(e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "data_G3")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    out_dir = ROOT / "results" / "O3G4"
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = {"cl_corner": [f"cl_corner_s{s}" for s in range(5)], "corner": [f"main_corner_s{s}" for s in range(5)]}
    surs = {g: [(n, Surrogate(model_dir(n), device=a.device)) for n in names if is_complete(model_dir(n))]
            for g, names in sets.items()}
    # validation windows: S1 validation runs (same for both sets) and closed-loop validation runs
    with np.load(ROOT / "data_o3" / "windows" / "S1CL_Nh5_temps.npz") as d:
        W = {k: d[k] for k in ("U", "Y", "S", "run", "source")}
    splits = read_json(ROOT / "data_o3" / "splits.json")["splits"]
    val = {}
    for g, lst in surs.items():
        for n, sur in lst:
            s = n[-1]
            va = np.asarray(splits[s]["val"])
            i_s1 = np.where(np.isin(W["run"], va) & (W["source"] == 0))[0]
            i_cl = np.where(np.isin(W["run"], va) & (W["source"] == 1))[0]
            val[n] = dict(S1_val=rmse(sur, W, i_s1), closed_loop_val=rmse(sur, W, i_cl))
            print(f"  {n}: S1 val {val[n]['S1_val']['rmse_horizon_K']:.2f} K, closed-loop val "
                  f"{val[n]['closed_loop_val']['rmse_horizon_K']:.2f} K", flush=True)
    write_json(out_dir / "validation.json", dict(models=val, provenance=provenance()))
    # Table 1 on S4
    man = read_json(ROOT / "data" / "manifest_G3.json")
    runs = [dict(path_type=r["path_type"], profile=r["profile"], realization=r["realization"],
                 data=load_run(a.runs / r["file"])) for r in man["S4"]]
    t1 = G4.table1(surs, runs)
    write_json(out_dir / "offline_table1.json", dict(table=t1, protocol="v3 G4 blind protocol (scripts/g4_offline_eval.py)",
                                                     provenance=provenance()))
    with open(out_dir / "offline_table1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "model"] + [f"{q}_mean" for q in G4.PROFILES] + ["mean", "mean_sd", "max_abs_worst"])
        for p in G4.PATHS:
            for g in t1:
                c = t1[g][p]
                w.writerow([p, g] + [round(c[q]["mean"], 2) for q in G4.PROFILES]
                           + [round(c["mean_over_classes"]["mean"], 2), round(c["mean_over_classes"]["sd"], 2),
                              round(c["max_abs_K"]["max"], 1)])
    with open(out_dir / "model_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "best_epoch", "epochs_run", "wall_s", "val_rmse_K (S1 + closed-loop val)"])
        for n, _ in surs["cl_corner"]:
            mt = json.loads((model_dir(n) / "meta.json").read_text())
            w.writerow([n, mt["best_epoch"], mt["epochs_run"], round(mt["wall_s"], 1),
                        round(mt["metrics"]["val"]["rmse_horizon_K"], 3)])
    print("written results/O3G4/offline_table1.csv, validation.json, model_summary.csv")


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
