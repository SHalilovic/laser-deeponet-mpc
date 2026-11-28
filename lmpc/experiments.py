"""Closed-loop experiment lists of gates G6-G9 (implementation strategy WP8-WP11).

Every list is fixed here before the runs (pre-registration, Section 5 of the strategy).
Margins: "cal" = the per-step closed-loop margins of the job's model (gate G5,
lmpc/mpc/calibrate.py); jobs with rollout=True also simulate every plan with the FDM, which
gives the per-step coverage of the margins on the evaluation paths.
v3 change (13 Nov, before any closed-loop run): the delta sweep uses 5 K, 10 K, 1.5 and 2
times the calibrated margins, and the open-loop S3 margin of the v2 rule ("ol0").
"""
from __future__ import annotations

from .data.family import family_paths
from .data.generators import LEGACY_PARAMS

EVAL_PATHS = {p: {"kind": "legacy", "type": f"{p}ScanPath", "params": dict(LEGACY_PARAMS)}
              for p in ("Vertical", "Spiral", "Diagonal")}
N_SIM = 320


def _job(id_, model, path, delta=0.0, block="", **kw):
    return dict(id=id_, kind="mpc", model=model, path=EVAL_PATHS[path], path_name=path, delta=delta,
                n_sim=N_SIM, block=block, **kw)


def g6_jobs():
    jobs = []
    # Table 2: base, corner, corner + delta (each seed with its own calibrated delta)
    for s in range(5):
        for p in EVAL_PATHS:
            jobs.append(_job(f"T2__base_s{s}__{p}", f"main_base_s{s}", p, 0.0, "table2"))
            jobs.append(_job(f"T2__corner_s{s}__{p}", f"main_corner_s{s}", p, 0.0, "table2"))
            jobs.append(_job(f"T2__cornerdelta_s{s}__{p}", f"main_corner_s{s}", p, "cal", "table2",
                             rollout=True))
    # Table 3: horizon (no tightening; N_h = 5 is T2__corner_s0) and SS-AR
    for Nh in (3, 7, 10):
        for p in ("Vertical", "Diagonal"):
            jobs.append(_job(f"T3__Nh{Nh}__{p}", f"abl_Nh{Nh}_s0", p, 0.0, "table3"))
    for p in EVAL_PATHS:
        jobs.append(_job(f"T3__ssar_s0__{p}", "ssar_s0", p, 0.0, "table3"))
    # delta sweep (0 and delta* are the Table 2 runs of seed 0)
    for d, tag in ((5.0, "5K"), (10.0, "10K"), ("cal0x1.5", "1.5x"), ("cal0x2", "2x"), ("ol0", "OL")):
        for p in EVAL_PATHS:
            jobs.append(_job(f"DS__corner_s0__{tag}__{p}", "main_corner_s0", p, d, "delta_sweep"))
    # R2.5: ReLU model with the smooth ReLU of Revision 0
    for p in ("Vertical", "Diagonal"):
        jobs.append(_job(f"R25__relu_s0__{p}", "sel_relu_S1_s0", p, 0.0, "relu"))
    # WP6/WP12 option: exact Hessian (adopted only if the closed loop is unchanged and faster)
    for p in ("Vertical", "Diagonal"):
        jobs.append(_job(f"HX__cornerdelta_s0__{p}", "main_corner_s0", p, "cal", "exact_hessian",
                         mpc={"hessian": "exact"}))
    return jobs


def g7_jobs(seeds=(0,)):
    """Geometry family: base, corner and corner + delta on all 23 geometries."""
    jobs = []
    for g in family_paths():
        for s in seeds:
            for tag, model, delta in (("base", f"main_base_s{s}", 0.0), ("corner", f"main_corner_s{s}", 0.0),
                                      ("cornerdelta", f"main_corner_s{s}", "cal")):
                jobs.append(dict(id=f"F__{g['name']}__{tag}_s{s}", kind="mpc", model=model, path=g["path"],
                                 path_name=g["name"], delta=delta, n_sim=g["n_sim"], block="family",
                                 family=g["family"], param=g["param"], corner_steps=g["corner_steps"],
                                 rollout=(tag == "cornerdelta")))
    return jobs


def g8_jobs():
    """FDM-in-the-loop oracle on the vertical, diagonal and spiral paths."""
    return [dict(id=f"OR__{p}", kind="oracle", path=EVAL_PATHS[p], path_name=p, n_sim=N_SIM, block="oracle")
            for p in ("Vertical", "Diagonal", "Spiral")]


def g9_eval_jobs(policy_names, with_family=True):
    jobs = []
    for pol in policy_names:
        for p in EVAL_PATHS:
            for filt in (True, False):
                tag = "filter" if filt else "nofilter"
                jobs.append(dict(id=f"PO__{pol}__{tag}__{p}", kind="policy", policy=pol, filter=filt,
                                 path=EVAL_PATHS[p], path_name=p, n_sim=N_SIM, delta="cal0", block="policy"))
        if with_family:
            for g in family_paths():
                jobs.append(dict(id=f"PF__{pol}__filter__{g['name']}", kind="policy", policy=pol, filter=True,
                                 path=g["path"], path_name=g["name"], n_sim=g["n_sim"], delta="cal0",
                                 block="policy_family", family=g["family"], param=g["param"],
                                 corner_steps=g["corner_steps"]))
    return jobs
