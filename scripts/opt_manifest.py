#!/usr/bin/env python3
"""Computation manifest of the option's chain (schema v1 of the computation-audit skill).

    python scripts/opt_manifest.py --started ISO --runtime SECONDS --exit CODE

Writes results/<O>S/manifest.json: command, environment, inputs (with SHA-256), bounds,
non-claims, seeds, and the SHA-256 of every summary and margin file, plus the run checks
(failed runs, solver failures, rollout check).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import options as O                                   # noqa: E402
from lmpc.common import environment, pipeline_hash, write_json  # noqa: E402
from lmpc.solver.io import code_hash                            # noqa: E402


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


ASSERT = {
    "O1": "closed-loop behavior (steps > 800 K, time below 760 K, power, coverage of the margins) of the offset-free "
          "surrogate MPC (bias filter gain 0.1) with the v3 corner models s0-s4 on the Table 2 paths and the 23 family "
          "paths, with margins calibrated by the v3 closed-loop rule",
    "O2": "closed-loop behavior of the MPC with the mean of the five v3 corner models, with constant and with "
          "spread-normalized conformal margins, on the Table 2 paths and the 23 family paths",
    "O3": "offline accuracy (S4) and closed-loop behavior of corner models retrained on S1 plus 100 closed-loop runs on "
          "training-class paths, with margins calibrated by the v3 closed-loop rule",
    "O6": "R2.1 baselines: closed-loop behavior of the MPC with the G4 LSTM surrogate (seeds 0-2, margins by the v3 "
          "closed-loop rule) on the Table 2 paths and the 23 family paths, against the v3 MS-DeepONet MPC of the same "
          "seeds and the O2 ensemble; offline horizon RMSE of an information-matched TiDE (darts architecture, L by "
          "validation loss, seeds 0-2) against the MS-DeepONet, LSTM and SS-AR on the S4 test runs",
    "O5": "closed-loop behavior (steps > 800 K, time below 760 K, power) of the learned policy trained by the v3 G9 "
          "protocol through the O2 ensemble with the O2 'ens' margins and the grid safety filter (seeds 0-2), on the Table 2 "
          "paths with and without the filter and the 23 family paths; decision latency at batch 1 (float32) against the "
          "125 us control interval; equality of the timed filter variants with the evaluated decisions",
    "O4": "closed-loop behavior of the O2 ensemble MPC with learned path-dependent margins max(floor, q(x) + c) "
          "(variant A: DeepONet path inputs; variant B: plus the re-entry distance), networks trained on 5 calibration "
          "scans, correction c calibrated in closed loop on the other 3, on the Table 2 paths and the 23 family paths",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--started", required=True)
    ap.add_argument("--runtime", type=float, required=True)
    ap.add_argument("--exit", type=int, required=True)
    a = ap.parse_args()
    opt = O.option()
    g = O.gates(opt)
    out_dir = ROOT / "results" / f"{opt}S"
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = ["configs/solver_production.json"] + [f"models/main_corner_s{s}/model.pth" for s in range(5)]
    if opt == "O3":
        inputs += ["results/G5/delta.json", "data/windows/S1_Nh5_temps.npz", "data/splits_G3.json"]
        inputs += [f"models/cl_corner_s{s}/model.pth" for s in range(5)]
    if opt == "O4":
        inputs += ["data_o4/margin_data.npz"] + [f"models/margin_{v}/{f}" for v in "AB"
                                                 for f in ["meta.json"] + [f"net_s{s}.npz" for s in range(5)]]
    if opt == "O5":
        inputs += ["data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data_o5/O2C_delta.json"]
    if opt == "O6":
        inputs += ["data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data/manifest_G3.json", "results/G5/delta.json"]
        inputs += [f"models/{m}_s{s}/model.pth" for m in ("lstm", "ssar") for s in range(3)]
        inputs += [f"models/tide_L{L}_s{s}/model.pth" for L in (10, 15, 20) for s in range(3)]
        inputs += [f"policies/epol_s{s}/policy.pth" for s in range(3)]
    inp = [f"{p} sha256={sha(ROOT / p)}" for p in inputs if (ROOT / p).exists()]
    outs = []
    for p in sorted((ROOT / "results" / f"{opt}S").glob("*")) + [O.delta_file(opt)] + \
            sorted((ROOT / "results" / "O3G4").glob("*") if opt == "O3" else []) + \
            sorted((ROOT / "results" / "O5P").glob("*.json") if opt == "O5" else []) + \
            sorted([*(ROOT / "results" / "O6A").glob("*"), *(ROOT / "results" / "O6B").glob("*")] if opt == "O6" else []):
        if p.is_file() and p.name != "manifest.json":
            outs.append(dict(path=str(p.relative_to(ROOT)), sha256=sha(p)))
    checks, n_runs, n_fail_runs, n_solver_fail, roll = [], 0, 0, 0, 0.0
    gl = (g["cal"], g["table2"], g["family"]) + ((g["data"],) if opt == "O3" else ())
    for gate in (("O5E",) if opt == "O5" else gl + (("O6V",) if opt == "O6" else ())):
        d = ROOT / "results" / gate / "runs"
        for f in d.glob("*.json") if d.exists() else []:
            if f.name.endswith(".failed.json"):
                n_fail_runs += 1
                continue
            r = json.loads(f.read_text())
            n_runs += 1
            n_solver_fail += int(r["metrics"]["timing"].get("n_not_converged", 0))
            roll = max(roll, float(r["metrics"].get("horizon", {}).get("rollout_step1_vs_plant_max_abs_K", 0.0)))
    checks += [f"closed-loop runs finished: {n_runs}; failed runs: {n_fail_runs}",
               f"IPOPT steps not converged (after the fallback), all runs: {n_solver_fail}",
               f"max |rollout step 1 - plant step| over runs with rollouts: {roll:.2e} K"]
    env = environment()
    software = [f"{k} {v}" for k, v in env.items() if k in ("python", "torch", "numpy", "casadi", "scipy", "cuda") and v]
    man = dict(
        schema_version=1, claim_id=f"REV1_{opt}",
        repository=dict(commit=f"no git; lmpc pipeline hash {pipeline_hash()}, solver code hash {code_hash()}; "
                               f"folder checksums in SHA256SUMS", dirty=False),
        command="bash run/stage.sh " + opt + " (scripts/opt_chain.sh)"
                + (" -> bash scripts/o5_chain.sh" if opt == "O5" else ""),
        environment=dict(software=software, hardware=f"{env.get('cpu')}; GPUs {env.get('gpus')}"),
        mathematics=dict(
            assertion_tested=ASSERT[opt],
            coefficient_domain="IEEE float64 (FDM plant, MPC, CasADi/IPOPT, metrics); float32 network training "
                               "(O3 models, O6 TiDE)" + ("; O5 policy training float64, latency float32" if opt == "O5" else ""),
            conventions="v3 conventions: production FDM discretization (configs/solver_production.json), control "
                        "interval 125 us, window [760, 800] K, settled steps k >= 10, MPC cost and IPOPT settings of "
                        "lmpc/mpc/controller.py, margins by lmpc/mpc/calib_opt.py, metrics by lmpc/eval/cl_metrics.py",
            inputs=inp,
            bounds=(dict(calibration_scans=8, steps_per_closed_loop=320, table2_paths=["Vertical", "Spiral", "Diagonal"],
                         **(dict(lstm_seeds=[0, 1, 2], v3_family_completion_seeds=[1, 2], tide_L=[10, 15, 20],
                                 tide_seeds=[0, 1, 2], offline_test_runs=36) if opt == "O6" else {}),
                         family_paths=23, seeds=O.OPTIONS[opt]["table2"], horizon=5,
                         cl_data_runs=(100 if opt == "O3" else 0)) if opt != "O5" else
                    dict(policy_seeds=[0, 1, 2], aggregation_rounds=3, paths_per_round=96, steps_per_closed_loop=320,
                         table2_paths=["Vertical", "Spiral", "Diagonal"], family_paths=23, horizon=5,
                         latency_calls_per_configuration=5000, latency_budget_us=125)),
            non_claims=["Results hold for the simulated FDM plant only (no experiment).",
                        "The margin coverage is empirical on the calibration scans and evaluation paths; residuals "
                        "along a scan are time-correlated, so no finite-sample guarantee is claimed.",
                        "Family and Table 2 results are single runs per seed and path; no statement beyond these paths.",
                        "O2 is one ensemble; there is no spread over seeds for O2.",
                        "O4: the margin networks were designed after an offline preview that included the logged family "
                        "runs of O2 (go/no-go of the method and of the two variants); no network, epoch count or "
                        "correction was fitted or chosen on family or Table 2 data.",
                        "O4 is one ensemble per variant; there is no spread over seeds for O4.",
                        "O5: latency is measured on the GPU machine under a general-purpose OS; p99 < 125 us over 5000 "
                        "calls is an empirical statement for that machine, not a hard real-time guarantee.",
                        "O5: the closed-loop runs use the float64 grid filter; the timed float32 variants are compared with "
                        "these decisions on the logged states only (results/O5P/cl_equivalence.json).",
                        "O6: TiDE is evaluated offline only; its hyperparameters are those of the Revision 0 sweep, "
                        "only L is selected; a larger sweep could change its numbers. The LSTM MPC uses the G4 LSTMs "
                        "unchanged (no retraining)."]),
        randomness=dict(used=(opt in ("O3", "O4", "O5", "O6")),
                        generator=("numpy default_rng (noise), torch manual_seed (training)" if opt == "O3" else
                                   "torch manual_seed / numpy default_rng (margin networks, trained before the runs)"
                                   if opt == "O4" else "torch manual_seed (policy training), S1 generator seeds (paths)"
                                   if opt == "O5" else "torch seeds of the TiDE trainings (split seed = seed)"
                                   if opt == "O6" else ""),
                        seed=("CL_SEED 70707 (+1000 + run index for the noise); training seeds 0-4" if opt == "O3" else
                              "margin networks: seeds 0-4 per variant; epoch choice seed 0" if opt == "O4" else
                              "policy seeds 0-2 (+100 r per round); paths 50000 + 1000 seed + round" if opt == "O5" else
                              "TiDE seeds 0-2" if opt == "O6" else None)),
        run=dict(started_at=a.started, runtime_seconds=a.runtime, exit_status=a.exit),
        outputs=outs, checks=checks,
        result=f"see results/{opt}S/summary.json (table2, family_summary, " + ("latency_verdict)" if opt == "O5" else "margins)"),
        residual_risks=["GPU nondeterminism of compiled kernels (v3 test V5c: compiled = eager within tolerance).",
                        "Comparison with v3 assumes the same hardware and solver build (both on the same GPU machine)."])
    write_json(out_dir / "manifest.json", man)
    print(f"written results/{opt}S/manifest.json ({len(outs)} outputs, {n_runs} runs, {n_fail_runs} failed)")


if __name__ == "__main__":
    main()
