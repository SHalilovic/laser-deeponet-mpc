#!/usr/bin/env python3
"""Option O3, step 3: retrain the five corner models on S1 + closed-loop data.

    python scripts/o3_train.py [--seeds 0 1 2 3 4] [--shard i --nshards n] [--device cuda]

Same architecture, activation and training protocol as main_corner_s<s> (lmpc/models/train.py:
Adam 1e-3, weight decay 1e-5, batch 1024, plateau 0.5/100, early stopping 300, at most 5000
epochs, best-validation checkpoint); seed s = split seed s = initialization seed.
Data: data_o3/windows/S1CL_Nh5_temps.npz, splits data_o3/splits.json. Output models/cl_corner_s<s>.
Finished models are skipped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import read_json, shard                      # noqa: E402
from lmpc.models.registry import model_dir                     # noqa: E402
from lmpc.models.store import is_complete                      # noqa: E402
from lmpc.models.train import train_model                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    a = ap.parse_args()
    with np.load(ROOT / "data_o3" / "windows" / "S1CL_Nh5_temps.npz") as d:
        W = {k: d[k] for k in ("U", "Y", "S", "run")}
    splits = read_json(ROOT / "data_o3" / "splits.json")["splits"]
    for s in shard(a.seeds, a.shard, a.nshards):
        out = model_dir(f"cl_corner_s{s}")
        if is_complete(out):
            print(f"  cl_corner_s{s}: done, skipped", flush=True)
            continue
        ref = read_json(model_dir(f"main_corner_s{s}") / "meta.json")
        spec = {k: v for k, v in ref["spec"].items() if k in ("kind", "p", "width", "activation", "trunk", "horizon")}
        t0 = time.time()
        tc = {"max_epochs": a.max_epochs} if a.max_epochs else None
        meta = train_model(W, splits[str(s)]["train"], splits[str(s)]["val"], spec, out, seed=s, device=a.device,
                           train_cfg=tc, extra_meta=dict(name=f"cl_corner_s{s}", group="O3", data="S1CL_Nh5_temps",
                                                         split_seed=s, reference=f"main_corner_s{s}"), log_every=100)
        print(f"  cl_corner_s{s}: val RMSE {meta['metrics']['val']['rmse_horizon_K']:.2f} K, best epoch "
              f"{meta['best_epoch']}/{meta['epochs_run']}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
