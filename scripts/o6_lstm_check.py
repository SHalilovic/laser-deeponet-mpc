#!/usr/bin/env python3
"""Option O6, part B, first step: the LSTM in the NLP (CasADi export) before any closed-loop run.

    python scripts/o6_lstm_check.py [--n 2000] [--n-solve 50]

For lstm_s0..s2 (and main_corner_s0 as the reference): CasADi function vs PyTorch on S1 windows
(output difference in K, relative Jacobian difference d T_hat / d u), and an MPC solve test on S1
states (success count, solve time; margins of the v3 rule are not used here: delta = 16 K, the order
of the calibrated values). Fails (exit 1) if an output differs by more than 1e-6 K or a Jacobian by more
than 1e-6 relative. Writes results/O6B/lstm_check.json.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, write_json                  # noqa: E402
from lmpc.models.registry import model_dir                      # noqa: E402
from lmpc.models.store import Surrogate                         # noqa: E402
from lmpc.mpc.casadi_export import export_check                 # noqa: E402
from lmpc.mpc.controller import MPCConfig, SurrogateMPC         # noqa: E402

MODELS = ["lstm_s0", "lstm_s1", "lstm_s2", "main_corner_s0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-solve", type=int, default=50)
    a = ap.parse_args()
    with np.load(ROOT / "data" / "windows" / "S1_Nh5_temps.npz") as z:
        W = {k: z[k] for k in ("U", "Y", "p_prev")}
    rng = np.random.default_rng(0)
    idx = rng.choice(len(W["U"]), size=min(a.n, len(W["U"])), replace=False)
    sidx = rng.choice(len(W["U"]), size=min(a.n_solve, len(W["U"])), replace=False)
    res, bad = {}, []
    for name in MODELS:
        sur = Surrogate(model_dir(name), device="cpu")
        ex = export_check(sur, W["U"][idx], W["Y"][idx], n_grad=100)
        mpc = SurrogateMPC(sur, MPCConfig(delta=[16.0] * sur.Nh))
        ts, ok = [], 0
        for i in sidx:
            t0 = time.perf_counter()
            r = mpc.solve(W["Y"][i], W["U"][i][:, 1:].reshape(-1), float(W["p_prev"][i]))
            ts.append(time.perf_counter() - t0)
            ok += bool(r["success"])
        res[name] = dict(export=ex, solve=dict(n=len(sidx), success=ok, median_ms=1e3 * float(np.median(ts)),
                                               mean_ms=1e3 * float(np.mean(ts)), p95_ms=1e3 * float(np.percentile(ts, 95))))
        if ex["max_abs_output_diff_K"] > 1e-6 or ex["max_rel_jacobian_diff"] > 1e-6:
            bad.append(name)
        print(f"{name}: output {ex['max_abs_output_diff_K']:.1e} K, Jacobian {ex['max_rel_jacobian_diff']:.1e}; "
              f"MPC solves {ok}/{len(sidx)}, median {res[name]['solve']['median_ms']:.1f} ms", flush=True)
    write_json(ROOT / "results" / "O6B" / "lstm_check.json", dict(models=res, failed=bad, provenance=provenance()))
    if bad:
        raise SystemExit(f"CasADi export differs from PyTorch: {bad}")


if __name__ == "__main__":
    main()
