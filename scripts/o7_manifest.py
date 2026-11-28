#!/usr/bin/env python3
"""Computation manifest of option O7 (schema v1 of the computation-audit skill).

    python scripts/o7_manifest.py --started ISO --runtime SECONDS --exit CODE

Writes results/O7S/manifest.json: command, environment, inputs (with SHA-256), bounds, non-claims, seeds,
the SHA-256 of every summary, check and margin file, and the run checks (failed runs, solver failures,
rollout check).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import environment, pipeline_hash, write_json  # noqa: E402
from lmpc.solver.io import code_hash                            # noqa: E402

GATES = ("O7AC", "O7AT", "O7AF", "O7AE", "O7BC", "O7BT", "O7BF", "O7BE")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--started", required=True)
    ap.add_argument("--runtime", type=float, required=True)
    ap.add_argument("--exit", type=int, required=True)
    a = ap.parse_args()
    out_dir = ROOT / "results" / "O7S"
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = ["configs/solver_production.json", "data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data/manifest_G3.json",
              "data_o7/windows/S1_Nh5_hist10.npz", "data_o7/tide_S1_L10.npz"]
    inputs += [f"models/main_corner_s{s}/model.pth" for s in range(5)]
    inputs += [f"models/{m}_s{s}/model.pth" for m in ("lstm", "ssar") for s in range(3)]
    inputs += [f"models/tide_L10_s{s}/model.pth" for s in range(5)] + [f"models/msdh_s{s}/model.pth" for s in range(5)]
    inputs += [f"policies/{p}_s{s}/policy.pth" for p in ("tpol", "hpol") for s in range(3)]
    inp = [f"{p} sha256={sha(ROOT / p)}" for p in inputs if (ROOT / p).exists()]
    outs = []
    files = sorted((ROOT / "results" / "O7S").glob("*")) + sorted((ROOT / "results" / "O7M").glob("*"))
    for g in ("O7AP", "O7BP"):
        files += sorted((ROOT / "results" / g).glob("*.json"))
    files += [ROOT / "results" / f"{o}C" / "delta.json" for o in ("O7A", "O7B")]
    for p in files:
        if p.is_file() and p.name != "manifest.json":
            outs.append(dict(path=str(p.relative_to(ROOT)), sha256=sha(p)))
    n_runs, n_fail_runs, n_solver_fail, roll = 0, 0, 0, 0.0
    for gate in GATES:
        d = ROOT / "results" / gate / "runs"
        for f in d.glob("*.json") if d.exists() else []:
            if f.name.endswith(".failed.json"):
                n_fail_runs += 1
                continue
            r = json.loads(f.read_text())
            n_runs += 1
            n_solver_fail += int(r["metrics"]["timing"].get("n_not_converged", 0))
            roll = max(roll, float(r["metrics"].get("horizon", {}).get("rollout_step1_vs_plant_max_abs_K", 0.0)))
    checks = [f"closed-loop runs finished: {n_runs}; failed runs: {n_fail_runs}",
              f"IPOPT steps not converged (after the fallback), all MPC runs: {n_solver_fail}",
              f"max |rollout step 1 - plant step| over runs with rollouts: {roll:.2e} K"]
    for name, f in (("lock-step runner = batch-1 runner", "results/O7M/runner_check.json"),
                    ("CasADi export = PyTorch", "results/O7M/export_check.json")):
        if (ROOT / f).exists():
            r = json.loads((ROOT / f).read_text())
            checks.append(f"{name}: " + (f"max difference {r['max_abs_diff']:.2e}" if "max_abs_diff" in r else
                                         f"failed models {r.get('failed')}"))
    env = environment()
    software = [f"{k} {v}" for k, v in env.items() if k in ("python", "torch", "numpy", "casadi", "scipy", "cuda") and v]
    man = dict(
        schema_version=1, claim_id="REV1_O7",
        repository=dict(commit=f"no git; lmpc pipeline hash {pipeline_hash()}, solver code hash {code_hash()}; "
                               f"folder checksums in SHA256SUMS", dirty=False),
        command="bash scripts/o7_lane.sh prep | mpc-tide | mpc-msdh | pol-tide | pol-msdh | final (run/stage.sh O7)",
        environment=dict(software=software, hardware=f"{env.get('cpu')}; GPUs {env.get('gpus')}"),
        mathematics=dict(
            assertion_tested="offline accuracy (S4 blind test) and closed-loop behavior (steps > 800 K, time below 760 K, "
                             "power, solve time) of two history-aware surrogates, the information-matched TiDE (L = 10) and "
                             "MSD-H (the MS-DeepONet with the same past inputs), each as single-model MPC (seeds 0-2), "
                             "ensemble MPC (seeds 0-4) with margins by the v3 closed-loop rule, and learned policy with the "
                             "grid filter on the ensemble (O5 protocol, seeds 0-2), on the Table 2 paths and the 23 family "
                             "paths, against the v3 MS-DeepONet MPC, the O2 ensemble, the O5 policy and the O6 LSTM MPC",
            coefficient_domain="IEEE float64 (FDM plant, MPC, CasADi/IPOPT, metrics, policy training); float32 surrogate "
                               "training; float32 latency",
            conventions="v3 conventions: production FDM discretization (configs/solver_production.json), control interval "
                        "125 us, window [760, 800] K, settled steps k >= 10, MPC cost and IPOPT settings of "
                        "lmpc/mpc/controller.py, margins by lmpc/mpc/calib_opt.py, metrics by lmpc/eval/cl_metrics.py; "
                        "past inputs by lmpc/models/history.py",
            inputs=inp,
            bounds=dict(history_L=10, msdh_seeds=[0, 1, 2, 3, 4], tide_seeds=[0, 1, 2, 3, 4], mpc_single_seeds=[0, 1, 2],
                        ensemble_members=5, policy_seeds=[0, 1, 2], calibration_scans=8, steps_per_closed_loop=320,
                        table2_paths=["Vertical", "Spiral", "Diagonal"], family_paths=23, horizon=5, offline_test_runs=36,
                        aggregation_rounds=3, paths_per_round=96, latency_calls_per_configuration=5000, latency_budget_us=125),
            non_claims=["Results hold for the simulated FDM plant only (no experiment).",
                        "The margin coverage is empirical on the calibration scans and evaluation paths; no finite-sample "
                        "guarantee is claimed (time-correlated residuals).",
                        "Table 2 and family results are single runs per seed and path; each ensemble is one ensemble.",
                        "TiDE keeps the Revision 0 hyperparameters (only L was selected, in O6); MSD-H keeps the main-model "
                        "hyperparameters; neither was tuned for the closed loop.",
                        "TiDE in the NLP uses its exact ReLU, so the constraints are only piecewise smooth for IPOPT; solve "
                        "failures are counted and reported, not removed.",
                        "Latency is measured on the GPU machine under a general-purpose OS; p99 < 125 us is an empirical "
                        "statement for that machine; the bookkeeping of the past values (ring buffer) is not timed.",
                        "The lock-step batch runner was checked against the batch-1 runner on short runs (CPU test P36, GPU "
                        "check results/O7M/runner_check.json), not on every run."]),
        randomness=dict(used=True, generator="torch manual_seed (training), S1 generator seeds (policy paths)",
                        seed="MSD-H and TiDE seeds = split seeds 0-4; policy seeds 0-2 (+100 r per round); paths 50000 + 1000 "
                             "seed + round"),
        run=dict(started_at=a.started, runtime_seconds=a.runtime, exit_status=a.exit),
        outputs=outs, checks=checks,
        result="see results/O7S/summary.json (offline, table2, family_summary, margins, policies)",
        residual_risks=["GPU nondeterminism of compiled kernels (v3 test V5c: compiled = eager within tolerance).",
                        "Comparison with v3, O2, O5 and O6 assumes the same hardware and solver build (same GPU machine)."])
    write_json(out_dir / "manifest.json", man)
    print(f"written results/O7S/manifest.json ({len(outs)} outputs, {n_runs} runs, {n_fail_runs} failed)")


if __name__ == "__main__":
    main()
