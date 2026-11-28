#!/usr/bin/env python3
"""Gate G3, step 3: windows and trajectory-level splits from the simulated runs.

    python scripts/g3_build_windows.py [--runs runs/data_G3]

Writes
    data/windows/S1_Nh{3,5,7,10}_temps.npz, S1_Nh5_loc.npz, S1_Nh5_both.npz,
    data/windows/S2_Nh5_temps.npz, S3_Nh5_temps.npz
    data/splits_G3.json   80:20 run-level splits of S1 for seeds 0-4, stratified by
                          (path, excitation class); S2 uses the same run indices (paired)
Each windows file holds U (n, Nh, 5), Y (n, d), S (n, Nh), run (n,) = index into the
set's run list in data/manifest_G3.json, anchor, turn_max_deg, preheat_max.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, read_json, write_json          # noqa: E402
from lmpc.data.windows import build_windows, concat_windows, load_run, stratified_run_split  # noqa: E402

VARIANTS = {"S1": [(5, "temps"), (3, "temps"), (7, "temps"), (10, "temps"), (5, "loc"), (5, "both")],
            "S2": [(5, "temps")], "S3": [(5, "temps")]}
SPLIT_SEEDS = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "data_G3")
    a = ap.parse_args()
    man = read_json(ROOT / "data" / "manifest_G3.json")
    out_dir = ROOT / "data" / "windows"
    out_dir.mkdir(parents=True, exist_ok=True)
    for set_name, variants in VARIANTS.items():
        runs = man[set_name]
        acc = {v: [] for v in variants}
        for i, r in enumerate(runs):
            d = load_run(a.runs / r["file"])
            for (Nh, trunk) in variants:
                acc[(Nh, trunk)].append(build_windows(d["power"], d["positions"], d["frames"], d["tmax"],
                                                      d["x_pix"], d["y_pix"], Nh=Nh, trunk=trunk))
            if (i + 1) % 50 == 0 or i + 1 == len(runs):
                print(f"  {set_name}: {i + 1}/{len(runs)} runs", flush=True)
        for (Nh, trunk), ws in acc.items():
            w = concat_windows(ws, range(len(runs)))
            f = out_dir / f"{set_name}_Nh{Nh}_{trunk}.npz"
            np.savez_compressed(f, **w, Nh=Nh, trunk=trunk, set=set_name,
                                path_type=np.array([r["path_type"] for r in runs]),
                                profile=np.array([r["profile"] for r in runs]))
            print(f"saved {f.name}: U{w['U'].shape} Y{w['Y'].shape} S{w['S'].shape}")
    labels = [(r["path_type"], r["profile"]) for r in man["S1"]]
    splits = {}
    for s in SPLIT_SEEDS:
        tr, va = stratified_run_split(labels, seed=s, val_frac=0.2)
        splits[str(s)] = {"train": tr, "val": va}
    write_json(ROOT / "data" / "splits_G3.json",
               {"rule": "run-level 80:20, stratified by (S1 path type, excitation class); "
                        "S2 uses the same run indices", "splits": splits, "provenance": provenance()})
    print("saved data/splits_G3.json")


if __name__ == "__main__":
    main()
