#!/usr/bin/env python3
"""Option O3, step 2: training windows S1 + closed-loop data, and the run-level splits.

    python scripts/o3_build_windows.py

Reads data/windows/S1_Nh5_temps.npz and data/splits_G3.json (v3 data, read only) and the 100
closed-loop logs runs/O3D/CL_*.npz (lmpc/data/cl_data.py). Writes (this folder only):
    data_o3/windows/S1CL_Nh5_temps.npz   S1 windows (run ids 0-319) + closed-loop windows
                                          (run ids 1000 + run index)
    data_o3/splits.json                  per seed s: S1 train/val of splits_G3.json (unchanged) +
                                          closed-loop runs split 80:20 (stratified by path type, seed s)
    data_o3/report.json                  counts, closed-loop data statistics
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json                 # noqa: E402
from lmpc.data.cl_data import cl_runs, data_jobs, windows_from_log       # noqa: E402
from lmpc.data.windows import stratified_run_split                       # noqa: E402

CL_OFFSET = 1000
OUT = ROOT / "data_o3"


def main():
    if OUT.is_symlink():
        raise SystemExit("data_o3 must be a folder of this bundle, not a link")
    runs = cl_runs()
    jobs = {j["cl_index"]: j for j in data_jobs()}
    acc, rid, labels, stats = [], [], [], []
    for r in runs:
        f = ROOT / "runs" / "O3D" / f"{jobs[r['index']]['id']}.npz"
        if not f.exists():
            raise SystemExit(f"closed-loop run missing: {f.name} (run: python scripts/opt_run.py --step data)")
        with np.load(f) as d:
            w = windows_from_log({k: d[k] for k in ("P", "rows", "y", "truth")})
            tr = d["truth"][10:]
            stats.append(dict(run=r["index"], path=r["path_name"], max_T=float(tr.max()), min_T=float(tr.min()),
                              pct_over_800=float(100 * (tr > 800).mean()), pct_under_760=float(100 * (tr < 760).mean()),
                              mean_P=float(d["P"][10:].mean()),
                              mean_abs_noise_W=float(np.abs(d["P"] - d["P_mpc"]).mean()) if "P_mpc" in d.files else None))
        acc.append(w)
        rid.append(np.full(len(w["S"]), CL_OFFSET + r["index"], dtype=int))
        labels.append((r["path_type"], "closed_loop"))
    with np.load(ROOT / "data" / "windows" / "S1_Nh5_temps.npz") as d:
        S1 = {k: d[k] for k in ("U", "Y", "S", "run", "p_prev", "anchor")}
    cl = {k: np.concatenate([w[k] for w in acc]) for k in ("U", "Y", "S", "p_prev", "anchor")}
    W = {k: np.concatenate([S1[k], cl[k]]) for k in ("U", "Y", "S", "p_prev", "anchor")}
    W["run"] = np.concatenate([S1["run"], np.concatenate(rid)])
    W["source"] = np.concatenate([np.zeros(len(S1["S"]), dtype=int), np.ones(len(cl["S"]), dtype=int)])
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "windows" / "S1CL_Nh5_temps.npz", **W, Nh=5, trunk="temps", set="S1CL")
    s1 = read_json(ROOT / "data" / "splits_G3.json")["splits"]
    splits = {}
    for s in range(5):
        tr, va = stratified_run_split(labels, seed=s, val_frac=0.2)
        splits[str(s)] = dict(train=sorted(s1[str(s)]["train"] + [CL_OFFSET + runs[i]["index"] for i in tr]),
                              val=sorted(s1[str(s)]["val"] + [CL_OFFSET + runs[i]["index"] for i in va]),
                              cl_train=len(tr), cl_val=len(va))
    write_json(OUT / "splits.json", dict(rule="S1 splits of splits_G3.json unchanged; closed-loop runs 80:20 at the run "
                                              "level, stratified by path type, split seed = model seed",
                                         splits=splits, cl_offset=CL_OFFSET, provenance=provenance()))
    st = np.array([[x["max_T"], x["pct_over_800"], x["pct_under_760"], x["mean_P"]] for x in stats])
    write_json(OUT / "report.json", dict(n_windows_S1=int(len(S1["S"])), n_windows_cl=int(len(cl["S"])),
                                         n_runs_cl=len(runs), runs=stats,
                                         summary=dict(max_T_K=float(st[:, 0].max()), mean_pct_over_800=float(st[:, 1].mean()),
                                                      mean_pct_under_760=float(st[:, 2].mean()), mean_P_W=float(st[:, 3].mean())),
                                         provenance=provenance()))
    print(f"S1 {len(S1['S'])} + closed loop {len(cl['S'])} windows ({len(runs)} runs); "
          f"closed-loop data: max T {st[:, 0].max():.1f} K, {st[:, 1].mean():.1f} % of steps > 800 K, "
          f"{st[:, 2].mean():.1f} % < 760 K, mean P {st[:, 3].mean():.2f} W")


if __name__ == "__main__":
    main()
