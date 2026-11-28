#!/usr/bin/env python3
"""Training data of the O4 margin networks: the ensemble's under-prediction along the plans of
every existing closed-loop calibration run (the 8 calibration scans only; never a Table 2,
family or oracle path).

    python scripts/o4_build_margin_data.py OUT.npz RUNDIR [RUNDIR ...]

RUNDIR: folders with CAL_*.npz logs that hold plan rollouts (v3 runs/G5, v4 runs/O1C, runs/O2C,
runs/O3C). For every logged step k >= 10 of every run:
    u_i = T_roll[k, i] - T_ens(P_plan[k], rows[k], y[k])_i,    T_ens = mean of main_corner_s0..s4
(the plan, the path rows and the trunk input are those the run's controller used; T_roll is the FDM
response to that plan from the true state, so u is the ensemble's error on that state and plan).
Stored per step: rows (Nh, 4), y (6), re-entry distance (mm), u (Nh), scan, source run, k.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.models.ensemble import EnsembleSurrogate            # noqa: E402
from lmpc.mpc.calibrate import CAL_PATHS                      # noqa: E402
from lmpc.mpc.learned_margin import reentry_mm                # noqa: E402
from lmpc.options import CORNER                               # noqa: E402

SETTLE = 10


def main():
    out, dirs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    ens = EnsembleSurrogate.from_names(CORNER)
    acc = {k: [] for k in ("rows", "y", "reentry", "u", "scan", "source", "k")}
    files = sorted(f for d in dirs for f in d.glob("CAL_*.npz"))
    used = []
    for f in files:
        scan = f.stem.split("__")[-1]
        if scan not in CAL_PATHS:
            raise SystemExit(f"{f}: {scan} is not a calibration scan")
        with np.load(f) as d:
            if "T_roll" not in d.files:
                continue
            n = len(d["truth"])
            U = np.concatenate([d["P_plan"][..., None], d["rows"]], axis=-1)
            mu = ens.predict(U, d["y"])
            ks = np.arange(SETTLE, n)
            acc["rows"].append(d["rows"][ks]); acc["y"].append(d["y"][ks])
            acc["u"].append((d["T_roll"] - mu)[ks])
            acc["reentry"].append(np.array([reentry_mm(d["rows"][k], d["coords"], k) for k in ks]))
            acc["scan"].append(np.array([scan] * len(ks))); acc["source"].append(np.array([f"{f.parent.name}/{f.name}"] * len(ks)))
            acc["k"].append(ks)
        used.append(f"{f.parent.name}/{f.name} sha256={hashlib.sha256(f.read_bytes()).hexdigest()[:16]}")
    data = {k: np.concatenate(v) for k, v in acc.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data, files=np.array(used))
    print(f"{len(used)} runs, {len(data['u'])} steps -> {out}")
    for s in CAL_PATHS:
        m = data["scan"] == s
        print(f"  {s}: {m.sum()} steps, u1 q95 {np.quantile(data['u'][m, 0], 0.95):.1f} K")


if __name__ == "__main__":
    main()
