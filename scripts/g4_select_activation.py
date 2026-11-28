#!/usr/bin/env python3
"""Gate G4: apply the pre-registered activation rule to the selection runs.

    python scripts/g4_select_activation.py   -> results/G4/activation_selection.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, write_json                       # noqa: E402
from lmpc.models.registry import SELECTION_ACTS, SELECTION_FILE, model_dir, select_activation  # noqa: E402


def main():
    val, info = {}, {}
    for act in SELECTION_ACTS:
        meta = json.loads((model_dir(f"sel_{act}_S1_s0") / "meta.json").read_text())
        val[act] = meta["metrics"]["val"]["rmse_horizon_K"]
        info[act] = dict(best_epoch=meta["best_epoch"], epochs_run=meta["epochs_run"], wall_s=meta["wall_s"],
                         train_rmse_K=meta["metrics"]["train"]["rmse_horizon_K"])
    res = select_activation(val)
    res.update(details=info, provenance=provenance())
    write_json(SELECTION_FILE, res)
    print(json.dumps({k: res[k] for k in ("val_rmse_K", "ties", "selected")}, indent=1))


if __name__ == "__main__":
    main()
