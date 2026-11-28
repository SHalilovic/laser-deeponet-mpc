"""Excitation signals, corner-rich geometry and scheduling for the training data.

The functions are ports of Generate_DeepONet_Data_CornerRich.py (Revision 0) with the
random-number calls in the same order, so that a given seed gives the same power
sequences, the same geometry schedule and the same corner-rich waypoints as the
submitted data set (checked by tests/test_pipeline.py against the Revision 0 files).

Time convention of the Revision 0 generator: a power sequence of length N_TOTAL = 401
is drawn and the FDM step n (n = 0..399, interval [n dt, (n+1) dt]) applies element
n + 1. The Revision 1 runs therefore apply ``power[1:]`` (400 values), which is
exactly the applied Revision 0 sequence.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

DT = 1.25e-4
N_TOTAL = 401                      # values drawn per run (Revision 0 convention)
N_FRAMES = N_TOTAL - 1             # applied control intervals and stored frames
P_MIN, P_MAX = 0.0, 20.0
V_SCAN = 0.3
BOX = (0.006, 0.003)               # path area length_x, length_y (centered at the origin)

# Revision 0 design of D_corner (unchanged)
POWER_PROFILE_RATIOS = {"persistent": 0.34, "hf_random": 0.33, "bang_bang": 0.33}
PATH_TYPE_RATIOS = {"CornerRichPath": 0.40, "SpiralScanPath": 0.20,
                    "VerticalScanPath": 0.20, "HorizontalScanPath": 0.20}
CORNER_SEG_LEN_RANGE = (0.12e-3, 0.25e-3)
CORNER_SHARP_FRACTION = 0.5
CORNER_PATH_LEN_FACTOR = 1.05
D_CORNER_SEED = 12345
LEGACY_PARAMS = {"length_x": 0.006, "length_y": 0.003, "num_interval": 2,
                 "x_center": 0.0, "y_center": 0.0}


# ------------------------------------------------------------------ power signals
def generate_persistent(n, p_min, p_max, rng):
    """Random level held for 5-20 steps."""
    p = np.zeros(n)
    k = 0
    while k < n:
        dur = rng.integers(5, 21)
        val = rng.uniform(p_min, p_max)
        end = min(k + dur, n)
        p[k:end] = val
        k = end
    return p


def generate_hf_random(n, p_min, p_max, rng):
    """New U(p_min, p_max) level every step."""
    return rng.uniform(p_min, p_max, size=n)


def generate_bang_bang(n, p_min, p_max, rng):
    """p_min or p_max every step."""
    return rng.choice([p_min, p_max], size=n)


POWER_FUNCS = {"persistent": generate_persistent, "hf_random": generate_hf_random,
               "bang_bang": generate_bang_bang}


# ------------------------------------------------------------------ corner-rich geometry
def generate_corner_rich_waypoints(length_x, length_y, seg_range, sharp_frac, total_len, rng):
    """Random polyline with many sharp corners inside the path area (wall reflection)."""
    xmin, xmax = -length_x / 2.0, length_x / 2.0
    ymin, ymax = -length_y / 2.0, length_y / 2.0
    px = [rng.uniform(xmin, xmax)]
    py = [rng.uniform(ymin, ymax)]
    heading = rng.uniform(-np.pi, np.pi)
    acc = 0.0
    while acc < total_len:
        if rng.random() < sharp_frac:
            mag = rng.uniform(np.deg2rad(120), np.deg2rad(170))
        else:
            mag = rng.uniform(np.deg2rad(30), np.deg2rad(120))
        heading += mag * rng.choice([-1.0, 1.0])
        seg = rng.uniform(*seg_range)
        nx = px[-1] + seg * np.cos(heading)
        ny = py[-1] + seg * np.sin(heading)
        if nx < xmin or nx > xmax:
            heading = np.pi - heading
            nx = px[-1] + seg * np.cos(heading)
        if ny < ymin or ny > ymax:
            heading = -heading
            ny = py[-1] + seg * np.sin(heading)
        nx = float(np.clip(nx, xmin, xmax))
        ny = float(np.clip(ny, ymin, ymax))
        px.append(nx)
        py.append(ny)
        acc += np.hypot(nx - px[-2], ny - py[-2])
    return np.asarray(px), np.asarray(py)


def build_schedule(n: int, ratios: Dict[str, float], rng) -> np.ndarray:
    """Shuffled label sequence with exact per-label counts (Revision 0 algorithm)."""
    labels = list(ratios)
    w = np.array([ratios[l] for l in labels], dtype=float)
    counts = np.floor(w / w.sum() * n).astype(int)
    while counts.sum() < n:
        counts[rng.integers(len(counts))] += 1
    seq = np.concatenate([[labels[i]] * counts[i] for i in range(len(labels))])
    rng.shuffle(seq)
    return seq


def path_spec(path_type: str, waypoints: Tuple[np.ndarray, np.ndarray] = None) -> dict:
    """JSON path specification understood by lmpc.solver.make_path."""
    if path_type == "CornerRichPath":
        px, py = waypoints
        return {"kind": "polyline", "x": [float(v) for v in px], "y": [float(v) for v in py],
                "x_center": 0.0, "y_center": 0.0}
    return {"kind": "legacy", "type": path_type, "params": dict(LEGACY_PARAMS)}


def corner_rich_runs(n_runs: int, seed: int, power_ratios=None, path_ratios=None,
                     p_min: float = P_MIN, p_max: float = P_MAX):
    """The D_corner generator. Returns one dict per run with keys
    sim_id, path_type, profile, power_full (N_TOTAL,), power (N_FRAMES,), path (spec)."""
    power_ratios = power_ratios or POWER_PROFILE_RATIOS
    path_ratios = path_ratios or PATH_TYPE_RATIOS
    master = np.random.default_rng(seed)
    power_schedule = build_schedule(n_runs, power_ratios, master)
    path_schedule = build_schedule(n_runs, path_ratios, master)
    t_final = (N_TOTAL - 1) * DT
    corner_total_len = CORNER_PATH_LEN_FACTOR * V_SCAN * t_final
    runs = []
    for i in range(n_runs):
        sim_id = i + 1
        profile, path_type = str(power_schedule[i]), str(path_schedule[i])
        rng = np.random.default_rng(seed + sim_id)
        power_full = POWER_FUNCS[profile](N_TOTAL, p_min, p_max, rng)
        wp = None
        if path_type == "CornerRichPath":
            wp = generate_corner_rich_waypoints(BOX[0], BOX[1], CORNER_SEG_LEN_RANGE,
                                                CORNER_SHARP_FRACTION, corner_total_len, rng)
        runs.append(dict(sim_id=sim_id, path_type=path_type, profile=profile,
                         power_full=power_full, power=power_full[1:].copy(),
                         path=path_spec(path_type, wp)))
    return runs


def paired_base_runs(corner_runs: Sequence[dict], seed: int):
    """D_base paired with D_corner: run i keeps the power sequence of D_corner run i.
    Runs on smooth paths keep their path; the corner-rich runs get smooth paths in a
    seeded shuffled assignment that balances H/V/S overall (107/107/106 for 320 runs)."""
    smooth = ["HorizontalScanPath", "VerticalScanPath", "SpiralScanPath"]
    have = {p: sum(r["path_type"] == p for r in corner_runs) for p in smooth}
    cr = [i for i, r in enumerate(corner_runs) if r["path_type"] == "CornerRichPath"]
    n_total = len(corner_runs)
    target = {p: n_total // 3 for p in smooth}
    for p in smooth[: n_total - 3 * (n_total // 3)]:
        target[p] += 1
    need = {p: target[p] - have[p] for p in smooth}
    if min(need.values()) < 0 or sum(need.values()) != len(cr):
        raise ValueError(f"cannot balance smooth paths: have {have}, target {target}")
    labels = np.concatenate([[p] * need[p] for p in smooth])
    np.random.default_rng(seed).shuffle(labels)
    out = []
    for i, r in enumerate(corner_runs):
        q = dict(r)
        if r["path_type"] == "CornerRichPath":
            p = str(labels[cr.index(i)])
            q.update(path_type=p, path=path_spec(p), paired_from_corner=True)
        else:
            q.update(paired_from_corner=False)
        out.append(q)
    return out


def offline_test_runs(seed: int, n_real: int = 3, n_steps: int = 330,
                      paths=("HorizontalScanPath", "VerticalScanPath", "SpiralScanPath",
                             "DiagonalScanPath")):
    """S4: every path x excitation class x realization, levels U(P_MIN, P_MAX) as in
    training (bang-bang: {P_MIN, P_MAX}). Applied sequence has n_steps values."""
    runs = []
    for ip, p in enumerate(paths):
        for ic, prof in enumerate(POWER_FUNCS):
            for r in range(n_real):
                s = seed + 1000 * ip + 100 * ic + r
                rng = np.random.default_rng(s)
                power = POWER_FUNCS[prof](n_steps, P_MIN, P_MAX, rng)
                runs.append(dict(sim_id=len(runs) + 1, path_type=p, profile=prof, realization=r,
                                 seed=s, power=power, path=path_spec(p)))
    return runs
