"""Options O1-O6 of the v4 bundles (O4: 17 Nov, O5: 18 Nov, O6: 20 Nov; O5 is defined in lmpc/policy/o5.py) (decided 15 Nov 2026, after G6-G10 of v3, before any v4 run).

Every option is evaluated exactly like the v3 corner MPC: closed-loop calibration of per-step
margins on the 8 calibration scans (rule of lmpc/mpc/calibrate.py, applied to the option's
controller), Table 2 paths (vertical, spiral, diagonal) without and with the margins, and the
23 paths of the geometry family. The v3 results are the reference (ref_v3/results).

O1  offset-free MPC: output-disturbance estimate with a first-order filter,
    d_k = (1 - a) d_{k-1} + a (T_max(t_k) - T_hat_raw(k | k-1)), all predictions shifted by d_k.
    a = BIAS_GAIN = 0.1, fixed before any O1 run: the value of the grid {0.1, 0.2, 0.3, 0.5,
    0.7, 1.0} with the lowest horizon RMS of the corrected plan predictions on the v3 G5
    calibration logs (calibration scans only; round 1, 5 seeds x 8 scans): 10.33 K, vs 11.45 K
    without correction and 12.81 K with a = 1 (scripts/o1_gain_offline.py; a finer grid
    0.02-0.2 is flat between 0.08 and 0.15, 10.32-10.36 K). Controllers bc_s0..s4.
O2  ensemble of the five corner models (mean prediction):
    ens      per-step margins delta_i (constant, as v3)
    ensnorm  normalized margins: T_mean_i + c_i sqrt(s_i^2 + 1 K^2) <= 800 K, s_i = spread of the
             members along the plan; c_i = conformal 95 % quantile of u_i / sqrt(s_i^2 + 1)
O3  corner models retrained on S1 plus closed-loop data (lmpc/data/cl_data.py): 100 MPC runs
    with exploration noise on training-class paths only (new corner-rich polylines of the S1
    generator and new sizes of the H/V/S scans; never an evaluation path, a calibration scan or
    a family path). Controllers cl_s0..s4 (models cl_corner_s0..s4, same training protocol).
O6  baselines for R2.1 (20 Nov 2026, before any O6 run):
    lstm_s0..s2  the G4 LSTM baselines (same S1 data and split seeds as main_corner_s0..s2) embedded in the
                 MPC (CasADi export lmpc/mpc/casadi_export.py), margins by the v3 closed-loop rule, Table 2 and
                 family like every option; reference: v3 corner MPC seeds 0-2 (ref_v3 G6/G7, plus the family
                 runs of seeds 1-2 made here, gate O6V) and the O2 ensemble (ref_o2)
    TiDE         offline, information-matched (lmpc/models/tide.py, scripts/o6_tide.py)
O7  history-aware surrogates in the whole pipeline of the main approach (21 Nov 2026, before any O7 run;
    lmpc/models/history.py): O7A = the O6 TiDE (L = 10), O7B = MSD-H (the MS-DeepONet with the same past
    inputs). Per surrogate: single-model MPC seeds 0-2 and the ensemble MPC of seeds 0-4, all with
    constant margins by the v3 closed-loop rule (as O6 and O2 'ens'); the learned policy with the grid
    filter on the ensemble is in lmpc/policy/o7.py. The folder option is O7; the two calibrations are
    the options O7A and O7B (gates O7AC/O7AT/O7AF and O7BC/O7BT/O7BF).
O8  calibrated start-up margins (25 Nov 2026, before any O8 run; lmpc/startup.py): at the steps k < 10, where the past
    data are padded, the O7 ensemble MPC and the O7 learned controllers use start-up margins calibrated in their own
    closed loop on start-ups from 96 new corner-rich polylines; the settled O7 margins are kept for k >= 10.
    O8A = TiDE, O8B = MSD-H (gates <opt>U, <opt>K, <opt>T, <opt>F, <opt>E; summary O8S).
"""
from __future__ import annotations

from typing import Dict, List

from .common import ROOT, read_json
from .data.family import family_paths
from .experiments import EVAL_PATHS, N_SIM

BIAS_GAIN = 0.1
CORNER = [f"main_corner_s{s}" for s in range(5)]
PATHS3 = ("Vertical", "Spiral", "Diagonal")

OPTIONS: Dict[str, dict] = {
    "O1": dict(title="offset-free MPC (output-disturbance filter, gain 0.1), corner models s0-s4",
               controllers={f"bc_s{s}": dict(model=f"main_corner_s{s}", mpc=dict(bias_gain=BIAS_GAIN),
                                             mode="constant") for s in range(5)},
               table2=[f"bc_s{s}" for s in range(5)], family=["bc_s0"]),
    "O2": dict(title="ensemble of the five corner models (constant and normalized margins)",
               controllers={"ens": dict(ensemble=CORNER, mode="constant"),
                            "ensnorm": dict(ensemble=CORNER, mode="normalized", round0_from="ens")},
               table2=["ens", "ensnorm"], family=["ens", "ensnorm"]),
    "O3": dict(title="corner models retrained on S1 + closed-loop data, seeds s0-s4",
               controllers={f"cl_s{s}": dict(model=f"cl_corner_s{s}", mode="constant") for s in range(5)},
               table2=[f"cl_s{s}" for s in range(5)], family=["cl_s0"]),
    "O4": dict(title="O2 ensemble with learned path-dependent margins (A: DeepONet inputs, B: + re-entry distance)",
               controllers={"ensL": dict(ensemble=CORNER, mode="learned", margin="A"),
                            "ensLR": dict(ensemble=CORNER, mode="learned", margin="B")},
               table2=["ensL", "ensLR"], family=["ensL", "ensLR"]),
    "O5": dict(title="learned policy (G9 protocol) on the O2 ensemble with the O2 margins and a real-time filter "
                     "(lmpc/policy/o5.py; own chain scripts/o5_chain.sh)",
               controllers={}, table2=[], family=[]),
    "O6": dict(title="baselines (R2.1): LSTM surrogate in the closed-loop MPC (seeds s0-s2, v3 rule) and a fair TiDE "
                     "baseline offline (lmpc/models/tide.py)",
               controllers={f"lstm_s{s}": dict(model=f"lstm_s{s}", mode="constant") for s in range(3)},
               table2=[f"lstm_s{s}" for s in range(3)], family=[f"lstm_s{s}" for s in range(3)],
               family_nomargin=["lstm_s0"]),                    # as v3 (G7: corner without margin for seed 0 only)
}
TIDE = [f"tide_L10_s{s}" for s in range(5)]
MSDH = [f"msdh_s{s}" for s in range(5)]


def _o7(prefix, members, title):
    ctl = {f"{prefix}_s{s}": dict(model=members[s], mode="constant") for s in range(3)}
    ctl[f"{prefix}_ens"] = dict(ensemble=list(members), mode="constant")
    return dict(title=title, controllers=ctl, table2=list(ctl), family=list(ctl),
                family_nomargin=[f"{prefix}_s0", f"{prefix}_ens"])


OPTIONS["O7"] = dict(title="history-aware surrogates (TiDE, MSD-H) in the whole pipeline: options O7A, O7B and the "
                           "policies of lmpc/policy/o7.py (own lanes scripts/o7_lane.sh)", controllers={}, table2=[], family=[])
OPTIONS["O7A"] = _o7("tide", TIDE, "TiDE (L = 10): MPC with seeds s0-s2 and with the ensemble of s0-s4, constant margins")
OPTIONS["O7B"] = _o7("msdh", MSDH, "MSD-H (MS-DeepONet + past inputs, L = 10): MPC with seeds s0-s2 and with the ensemble "
                                   "of s0-s4, constant margins")
OPTIONS["O8"] = dict(title="calibrated start-up margins (k < 10) for the O7 ensemble MPC and learned controllers of TiDE and "
                           "MSD-H: options O8A, O8B (lmpc/startup.py; own lanes scripts/o8_lane.sh)", controllers={}, table2=[],
                     family=[])
OPTIONS["O8A"] = dict(title="TiDE (O7A) ensemble MPC and policies with calibrated start-up margins (lmpc/startup.py)",
                      controllers={"tide_ens": dict(ensemble=list(TIDE), mode="startup")}, table2=[], family=[])
OPTIONS["O8B"] = dict(title="MSD-H (O7B) ensemble MPC and policies with calibrated start-up margins (lmpc/startup.py)",
                      controllers={"msdh_ens": dict(ensemble=list(MSDH), mode="startup")}, table2=[], family=[])
O6_V3FAM_SEEDS = (1, 2)            # v3 corner MPC with its G5 margins on the family (seed 0 is in ref_v3/results/G7)


def v3fam_jobs() -> List[dict]:
    """Option O6: the v3 corner MPC (main_corner_s1, s2 with their v3 G5 margins) on the 23 family paths,
    exactly as gate G7 ran seed 0 (lmpc/experiments.py g7_jobs, tag cornerdelta), so the LSTM family runs
    (seeds 0-2) have a matched MS-DeepONet reference."""
    from .experiments import g7_jobs
    return [j for j in g7_jobs(seeds=O6_V3FAM_SEEDS) if j["id"].split("__")[-1].startswith("cornerdelta")]


def option() -> str:
    """Stage of the current run: the environment variable LMPC_OPTION (set by run/stage.sh), else the file
    OPTION of a stage folder."""
    import os
    if os.environ.get("LMPC_OPTION"):
        return os.environ["LMPC_OPTION"]
    f = ROOT / "OPTION"
    return f.read_text().strip() if f.exists() else "O1"


def gates(opt: str) -> dict:
    return dict(cal=f"{opt}C", table2=f"{opt}T", family=f"{opt}F", data=f"{opt}D", offline=f"{opt}G4")


def delta_file(opt: str):
    return ROOT / "results" / gates(opt)["cal"] / "delta.json"


def resolve_margins(job: dict):
    """(delta, sd_scale) of a job. 'optcal' = the deployed calibration of the job's controller."""
    d, c = job.get("delta", 0.0), job.get("sd_scale")
    if d == "optcal" or c == "optcal":
        m = read_json(delta_file(job["option"]))["models"][job["controller"]]
        if d == "optcal":
            d = [float(v) for v in m["delta_K"]]
        if c == "optcal":
            c = [float(v) for v in m["sd_scale"]]
    return d, c


def resolve_learned(job: dict):
    """(variant, correction c) of a learned-margin job (O4); c = 'optcal' -> deployed calibration."""
    spec = OPTIONS[job["option"]]["controllers"][job["controller"]]
    c = job["learned"]
    if c == "optcal":
        c = read_json(delta_file(job["option"]))["models"][job["controller"]]["c"]
    return spec["margin"], [float(v) for v in c]


def controller_job(opt: str, name: str, **kw) -> dict:
    spec = OPTIONS[opt]["controllers"][name]
    job = dict(kind="mpc", option=opt, controller=name, mpc=dict(spec.get("mpc", {})))
    if "ensemble" in spec:
        job["ensemble"] = list(spec["ensemble"])
        job["model"] = "ensemble"
    else:
        job["model"] = spec["model"]
    job.update(kw)
    return job


def table2_jobs(opt: str) -> List[dict]:
    o = OPTIONS[opt]
    jobs = []
    for name in o["table2"]:
        mode = o["controllers"][name]["mode"]
        for p in PATHS3:
            if mode == "learned":                    # O4: with margins only (without margin = O2 'ens')
                jobs.append(controller_job(opt, name, id=f"T2__{name}__margin__{p}", path=EVAL_PATHS[p], path_name=p,
                                           n_sim=N_SIM, block="table2", rollout=True, delta=0.0, learned="optcal"))
                continue
            if mode == "constant":                   # without margin (normalized: same run as 'ens')
                jobs.append(controller_job(opt, name, id=f"T2__{name}__nomargin__{p}", path=EVAL_PATHS[p],
                                           path_name=p, delta=0.0, n_sim=N_SIM, block="table2"))
            kw = dict(delta="optcal") if mode == "constant" else dict(delta=0.0, sd_scale="optcal")
            jobs.append(controller_job(opt, name, id=f"T2__{name}__margin__{p}", path=EVAL_PATHS[p],
                                       path_name=p, n_sim=N_SIM, block="table2", rollout=True, **kw))
    return jobs


def family_jobs(opt: str) -> List[dict]:
    o = OPTIONS[opt]
    jobs = []
    for g in family_paths():
        base = dict(path=g["path"], path_name=g["name"], n_sim=g["n_sim"], block="family", family=g["family"],
                    param=g["param"], corner_steps=g["corner_steps"])
        for name in o["family"]:
            mode = o["controllers"][name]["mode"]
            if mode == "learned":
                jobs.append(controller_job(opt, name, id=f"F__{g['name']}__{name}__margin", rollout=True, delta=0.0,
                                           learned="optcal", **base))
                continue
            if mode == "constant" and name in o.get("family_nomargin", o["family"]):
                jobs.append(controller_job(opt, name, id=f"F__{g['name']}__{name}__nomargin", delta=0.0, **base))
            kw = dict(delta="optcal") if mode == "constant" else dict(delta=0.0, sd_scale="optcal")
            jobs.append(controller_job(opt, name, id=f"F__{g['name']}__{name}__margin", rollout=True, **kw, **base))
    return jobs
