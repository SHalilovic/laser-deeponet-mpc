#!/usr/bin/env python3
"""Gate G4: train the surrogates of the model list (lmpc/models/registry.py).

    python scripts/g4_train.py --group selection [--shard i --nshards n] [--device cuda]
    python scripts/g4_select_activation.py
    python scripts/g4_train.py --group main|ablation|baselines|all [--shard i --nshards n]

Finished models (models/<name>/meta.json with status "done") are skipped, so the
command can be restarted. Several shards can run at once on one GPU.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import read_json, shard                      # noqa: E402
from lmpc.models.registry import model_dir, model_list, selected_activation  # noqa: E402
from lmpc.models.store import is_complete                     # noqa: E402
from lmpc.models.train import train_model                     # noqa: E402

_W = {}


def windows(name):
    if name not in _W:
        with np.load(ROOT / "data" / "windows" / f"{name}.npz") as d:
            _W[name] = {k: d[k] for k in ("U", "Y", "S", "run")}
    return _W[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["selection", "main", "ablation", "baselines", "all"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--only", default=None, help="comma list of model names")
    a = ap.parse_args()
    act = selected_activation()
    if a.group != "selection" and act is None:
        sys.exit("run g4_select_activation.py first (results/G4/activation_selection.json missing)")
    models = [m for m in model_list(act) if a.group == "all" or m["group"] == a.group]
    if a.only:
        keep = set(a.only.split(","))
        models = [m for m in models if m["name"] in keep]
    splits = read_json(ROOT / "data" / "splits_G3.json")["splits"]
    mine = shard(models, a.shard, a.nshards)
    print(f"[shard {a.shard}/{a.nshards}] {len(mine)} of {len(models)} models (activation {act})", flush=True)
    for m in mine:
        out = model_dir(m["name"])
        if is_complete(out):
            print(f"  {m['name']}: done, skipped", flush=True)
            continue
        if "alias_of" in m:
            src = model_dir(m["alias_of"])
            if not is_complete(src):
                print(f"  {m['name']}: waits for {m['alias_of']} (train the selection group first)")
                continue
            shutil.copytree(src, out, dirs_exist_ok=True)
            print(f"  {m['name']}: copied from {m['alias_of']} (same configuration and seed)", flush=True)
            continue
        sp = splits[str(m["split_seed"])]
        t0 = time.time()
        tc = {"max_epochs": a.max_epochs} if a.max_epochs else None
        meta = train_model(windows(m["data"]), sp["train"], sp["val"], m["spec"], out, seed=m["seed"],
                           device=a.device, train_cfg=tc,
                           extra_meta=dict(name=m["name"], group=m["group"], data=m["data"],
                                           split_seed=m["split_seed"]), log_every=100)
        print(f"  {m['name']}: val RMSE {meta['metrics']['val']['rmse_horizon_K']:.2f} K, best epoch "
              f"{meta['best_epoch']}/{meta['epochs_run']}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
