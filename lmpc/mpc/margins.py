"""Safety margins of the MPC upper bound: per-step bounds, margin files and job specs.

Deployed margins (gate G5, closed-loop calibration, lmpc/mpc/calibrate.py):
    results/G5/delta.json             models[name]["delta_K"] = [delta_1, ..., delta_Nh]
Open-loop margins (pre-registered rule of the v2 bundle, reported for comparison):
    results/G5/delta_open_loop.json   models[name]["delta_K"] = one number

Margin specifications in the job lists (lmpc/experiments.py):
    number        the same margin for every horizon step
    "cal"         per-step closed-loop margins of the job's own model
    "cal0"        per-step closed-loop margins of main_corner_s0 (deployed model)
    "cal0x<f>"    f times the margins of main_corner_s0 (delta sweep)
    "ol0"         open-loop margin of main_corner_s0 (one number for all steps)
"""
from __future__ import annotations

from typing import List, Union

import numpy as np

from ..common import ROOT, read_json

DELTA_FILE = ROOT / "results" / "G5" / "delta.json"
DELTA_OL_FILE = ROOT / "results" / "G5" / "delta_open_loop.json"
DEPLOYED = "main_corner_s0"

Margin = Union[float, List[float]]


def upper_bounds(T_upper: float, delta, Nh: int) -> np.ndarray:
    """Tightened bounds T_upper - delta_i (i = 1..Nh) for one margin or Nh margins."""
    d = np.asarray(delta, dtype=float)
    if d.ndim == 0:
        d = np.full(Nh, float(d))
    if d.shape != (Nh,):
        raise ValueError(f"delta must be a number or {Nh} per-step values, got shape {d.shape}")
    return T_upper - d


def resolve_delta(spec, model_name: str) -> Margin:
    """Margin of a job: a float (same for all steps) or a list of per-step floats."""
    if isinstance(spec, (int, float)):
        return float(spec)
    if isinstance(spec, (list, tuple, np.ndarray)):
        return [float(v) for v in spec]
    if spec == "ol0":
        return float(read_json(DELTA_OL_FILE)["models"][DEPLOYED]["delta_K"])
    d = read_json(DELTA_FILE)["models"]
    if spec == "cal":
        return [float(v) for v in d[model_name]["delta_K"]]
    if spec == "cal0":
        return [float(v) for v in d[DEPLOYED]["delta_K"]]
    if spec.startswith("cal0x"):
        f = float(spec[5:])
        return [f * float(v) for v in d[DEPLOYED]["delta_K"]]
    raise ValueError(f"unknown delta spec {spec!r}")


def first_step(delta) -> float:
    """Margin of the applied step (delta_1)."""
    d = np.atleast_1d(np.asarray(delta, dtype=float))
    return float(d[0])


def fmt(delta) -> str:
    d = np.atleast_1d(np.asarray(delta, dtype=float))
    return f"{d[0]:.2f} K" if d.size == 1 else "[" + ", ".join(f"{v:.2f}" for v in d) + "] K"
