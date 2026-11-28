#!/usr/bin/env python3
"""Computation manifest of option O8 (schema v1 of the computation-audit skill).

    python scripts/o8_manifest.py --started ISO --runtime SECONDS --exit CODE

Writes results/O8S/manifest.json: command, environment, inputs (with SHA-256), bounds, non-claims, seeds, the SHA-256 of
every summary, start-up margin and check file, and the run checks (failed runs, solver failures, rollout check).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import startup as S                                   # noqa: E402
from lmpc.common import environment, pipeline_hash, write_json  # noqa: E402
from lmpc.solver.io import code_hash                            # noqa: E402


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
    out_dir = ROOT / "results" / S.GATE_S
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = ["configs/solver_production.json"]
    inputs += [f"models/tide_L10_s{s}/model.pth" for s in range(5)] + [f"models/msdh_s{s}/model.pth" for s in range(5)]
    inputs += [f"policies/{p}_s{s}/policy.pth" for p in ("tpol", "hpol") for s in range(3)]
    inputs += [str(S.o7_delta_file(v).relative_to(ROOT)) for v in S.VARIANTS]
    inp = [f"{p} sha256={sha(ROOT / p)}" for p in inputs if (ROOT / p).exists()]
    files = sorted(out_dir.glob("*"))
    gates = []
    for v in S.VARIANTS:
        g = S.gates(v)
        gates += list(g.values())
        files += sorted((ROOT / "results" / g["su"]).glob("startup_*.json"))
        files += sorted((ROOT / "results" / g["su"] / "calibration").glob("*.json"))
        files += [ROOT / "results" / g["check"] / "settled_check.json"]
    outs = [dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in files if p.is_file() and p.name != "manifest.json"]
    n_runs, n_fail_runs, n_solver_fail, roll = 0, 0, 0, 0.0
    for gate in gates:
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
    env = environment()
    software = [f"{k} {v}" for k, v in env.items() if k in ("python", "torch", "numpy", "casadi", "scipy", "cuda") and v]
    man = dict(
        schema_version=1, claim_id="REV1_O8",
        repository=dict(commit=f"no git; lmpc pipeline hash {pipeline_hash()}, solver code hash {code_hash()}; "
                               f"folder checksums in SHA256SUMS", dirty=False),
        command="bash run/stage.sh O8 (lanes scripts/o8_lane.sh mpc-msdh pol-msdh mpc-tide pol-tide, then final)",
        environment=dict(software=software, hardware=f"{env.get('cpu')}; GPUs {env.get('gpus')}"),
        mathematics=dict(
            assertion_tested="start-up margins (steps k < 10) of the O7 ensemble MPC and learned controllers (TiDE, MSD-H), "
                             "calibrated by the conformal 95 % rule in their own closed loops on start-ups from 96 new "
                             "corner-rich polylines (lmpc/startup.py), and the closed-loop behaviour with them (steps > 800 K "
                             "and time below 760 K, settled k >= 10, start-up k < 10, all steps) on the Table 2 paths and the "
                             "23 family paths, against the same O7 controllers without start-up margin, O2 and O5",
            coefficient_domain="IEEE float64 (FDM plant, MPC, CasADi/IPOPT, policy, filter, metrics)",
            conventions="v3/O7 conventions: production FDM discretization, control interval 125 us, window [760, 800] K, "
                        "MPC cost and IPOPT settings of lmpc/mpc/controller.py, past inputs of lmpc/models/history.py, grid "
                        "filter of lmpc/policy/ensemble_policy.py; settled O7 margins unchanged",
            inputs=inp,
            bounds=dict(k_su=S.K_SU, startup_paths=S.N_SU, startup_seed=S.SU_SEED, quantile=S.Q, tol_K=S.TOL_K,
                        max_rounds=S.MAX_ROUNDS, policy_seeds=list(S.POLICY_SEEDS), table2_paths=3, family_paths=23,
                        calibration_scans_settled_check=8, steps_per_closed_loop=320, horizon=5),
            non_claims=["Results hold for the simulated FDM plant only (no experiment).",
                        "The start-up margin targets 95 % per-step coverage on the start-up paths; no finite-sample "
                        "guarantee is claimed for other paths (time-correlated residuals, other start geometries).",
                        "Table 2 and family results are single runs per seed and path; each ensemble is one ensemble.",
                        "The policies are the O7 policies, trained with the settled margins; they are not retrained.",
                        "The settled check is reported only; the O7 settled margins are kept."]),
        randomness=dict(used=True, generator="S1 corner-rich generator (lmpc/data/generators.py)",
                        seed=f"start-up paths: corner_rich_runs({S.N_SU}, {S.SU_SEED}); no other randomness"),
        run=dict(started_at=a.started, runtime_seconds=a.runtime, exit_status=a.exit),
        outputs=outs, checks=checks,
        result="see results/O8S/summary.json (start-up margins, settled check, Table 2, family)",
        residual_risks=["GPU nondeterminism of compiled kernels (v3 test V5c: compiled = eager within tolerance).",
                        "Comparison with O7, O2 and O5 assumes the same hardware and solver build (same GPU machine)."])
    write_json(out_dir / "manifest.json", man)
    print(f"written results/O8S/manifest.json ({len(outs)} outputs, {n_runs} runs, {n_fail_runs} failed)")


if __name__ == "__main__":
    main()
