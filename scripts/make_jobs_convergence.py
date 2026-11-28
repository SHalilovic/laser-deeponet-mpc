#!/usr/bin/env python3
"""Build the jobs files for gate G2 (convergence study and physics checks).

    python scripts/make_jobs_convergence.py        -> jobs/convergence_G2.json
                                                      jobs/physics_checks_G2.json

Design (pre-registered in Revision1_Implementation_Strategy_v1.md, Section 5):
  base grid  : in-plane h = 100 um, graded depth grid with top cell 50 um and
               growth <= 1.15, conservative form, SSP-RK2, sources at stage times.
  depth      : nested refinement z_refine = 1, 2, 4, 8 (top cell 50, 25, 12.5, 6.25 um)
               at in-plane h = 100 um, 2x the stability-limited number of sub-steps
  in-plane   : xy_refine = 1, 2, 4 (100, 50, 25 um) at z_refine = 4, 2x sub-steps
  time       : sub-steps = 1, 2, 4, 8 x stability limit at xy = 1, z_refine = 4
  form       : Revision 0 form (alpha*lap) and harmonic face conductivity at the same grid
  legacy     : the submitted Revision 0 discretization
  reference  : xy = 2, z_refine = 8, 2x sub-steps (finest affordable)
Signals (320 control steps each): the published closed-loop power sequences on the
vertical, diagonal and spiral paths (corner-augmented, delta = 13 K), one seeded
piecewise-constant excitation and constant 15 W on the vertical path.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.solver import Material, SolverConfig, fe_stable_dt, make_grid   # noqa: E402

PARAMS = {"length_x": 0.006, "length_y": 0.003, "num_interval": 2, "x_center": 0.0, "y_center": 0.0}
PATHS = {p: {"kind": "legacy", "type": f"{p}ScanPath", "params": PARAMS}
         for p in ("Vertical", "Diagonal", "Spiral", "Horizontal")}
N = 320


def auto_m(cfg: SolverConfig) -> int:
    g = make_grid(cfg)
    a = Material(cfg.material, cfg.T0).alpha_bound()
    return math.ceil(cfg.dt_control / (cfg.stability_safety * fe_stable_dt(g, a)) - 1e-12)


def level(xy=1, z=1, mfac=2, **kw) -> SolverConfig:
    cfg = SolverConfig.candidate(dz_top=50e-6, z_growth_max=1.15, xy_refine=xy, z_refine=z, **kw)
    cfg.substeps = mfac * auto_m(cfg)
    return cfg


def main():
    configs = {}
    for z in (1, 2, 4, 8):
        configs[f"z{z}_xy1_m2"] = level(xy=1, z=z)
    for xy in (2, 4):
        configs[f"z4_xy{xy}_m2"] = level(xy=xy, z=4)
    for mf in (1, 4, 8):
        configs[f"z4_xy1_m{mf}"] = level(xy=1, z=4, mfac=mf)
    configs["z4_xy1_m2_alphalap"] = level(xy=1, z=4, form="alpha_lap")
    configs["z4_xy1_m2_harmonic"] = level(xy=1, z=4, face_k="harmonic")
    configs["ref_z8_xy2_m2"] = level(xy=2, z=8)
    configs["legacy"] = SolverConfig.legacy()

    signals = {
        "clvert": (PATHS["Vertical"], {"csv": "legacy:results for the paper/"
                                       "timeseries_corneraug_VerticalScanPath_tight13.csv", "column": "power_W"}),
        "cldiag": (PATHS["Diagonal"], {"csv": "legacy:results for the paper/"
                                       "timeseries_corneraug_DiagonalScanPath_tight13.csv", "column": "power_W"}),
        "clspir": (PATHS["Spiral"], {"csv": "legacy:results for the paper/"
                                     "timeseries_corneraug_SpiralScanPath_tight13.csv", "column": "power_W"}),
        "pwvert": (PATHS["Vertical"], {"piecewise": {"seed": 7, "n": N}}),
        "c15vert": (PATHS["Vertical"], {"constant": 15.0, "n": N}),
    }
    jobs = [{"id": f"{sig}__{ck}", "solver": ck, "path": path, "power": power,
             "n_steps": N, "store_frames": sig in ("clvert", "cldiag"), "out": f"{sig}/{ck}.npz"}
            for sig, (path, power) in signals.items() for ck in configs]
    out = ROOT / "jobs"
    out.mkdir(exist_ok=True)
    spec = {"name": "convergence_G2", "solver_configs": {k: v.to_dict() for k, v in configs.items()},
            "jobs": jobs}
    (out / "convergence_G2.json").write_text(json.dumps(spec, indent=1))

    # physics checks (R1.3 / R1.4), on a fine level until the production grid is fixed
    pc = {"z4_xy1_m2": configs["z4_xy1_m2"]}
    pjobs = [{"id": f"p20__{p.lower()}", "solver": "z4_xy1_m2", "path": PATHS[p],
              "power": {"constant": 20.0, "n": N}, "n_steps": N, "store_frames": False,
              "out": f"p20_{p.lower()}.npz"} for p in PATHS]
    pjobs += [{"id": f"pvert__{P:g}W", "solver": "z4_xy1_m2", "path": PATHS["Vertical"],
               "power": {"constant": float(P), "n": N}, "n_steps": N, "store_frames": False,
               "out": f"pvert_{P:g}W.npz"} for P in (25, 30, 35, 40, 50, 60, 80, 100, 200)]
    (out / "physics_checks_G2.json").write_text(json.dumps(
        {"name": "physics_checks_G2", "solver_configs": {k: v.to_dict() for k, v in pc.items()},
         "jobs": pjobs}, indent=1))

    for k, c in configs.items():
        g = make_grid(c)
        print(f"{k:22s} nodes {g.shape} = {g.n_nodes/1e6:6.2f} M, dz_top {1e6*g.dz_face[-1]:6.2f} um, "
              f"h {1e6*g.h:5.1f} um, substeps {c.substeps}")
    print(f"{len(jobs)} convergence jobs, {len(pjobs)} physics-check jobs written to {out}")


if __name__ == "__main__":
    main()
