"""Geometry family for R2.8 (implementation strategy WP9), fixed before the runs.

All paths run at v = 0.3 m/s inside the 6 x 3 mm path area of the training data
([-3, 3] x [-1.5, 1.5] mm), so that the laser positions (branch inputs) stay inside the
training range and only the geometry is new. Correction to the plan of 11 Nov: the
listed 6 mm legs, 4 mm zigzag legs and 2 mm arc radius do not fit this area; the leg
lengths below are the longest that fit, and l = 4 mm and R = 2 mm are replaced by
3 mm and 1.5 mm.

F1 single corner: leg 1 of 4.2 mm along +x from (-3.0, -0.75) mm to the corner at
   (1.2, -0.75) mm (112 steps), leg 2 of 1.8 mm at turn angle theta (48 steps).
F2 re-entry spacing: zigzag with turn angle 150 deg (legs at +75 / -75 deg, drift along +x)
   and 180 deg hairpins (retracing along x), leg length l; 160 steps.
F3 arcs: semicircular U-turn of radius R between two 2 mm legs along x.
Every path is extended by Nh + 2 steps along its last direction (look-ahead of the MPC).
"""
from __future__ import annotations

import numpy as np

V, DT = 0.3, 1.25e-4
STEP = V * DT                  # 37.5 um per control interval
EXT = 7 * STEP                 # extension for the look-ahead (Nh + 2 steps)
THETAS = [30, 60, 90, 120, 135, 150, 170, 180]
LEGS_MM = [0.25, 0.5, 1.0, 2.0, 3.0]
ZIG_TURNS = [150, 180]
RADII_MM = [0.1, 0.2, 0.5, 1.0, 1.5]


def _spec(px, py):
    return {"kind": "polyline", "x": [float(v) for v in px], "y": [float(v) for v in py],
            "x_center": 0.0, "y_center": 0.0}


def _extend(px, py, ext=EXT):
    d = np.array([px[-1] - px[-2], py[-1] - py[-2]])
    d /= np.linalg.norm(d)
    return list(px) + [px[-1] + ext * d[0]], list(py) + [py[-1] + ext * d[1]]


def _steps_at_vertices(px, py):
    seg = np.hypot(np.diff(px), np.diff(py))
    return [int(round(c / STEP)) for c in np.cumsum(seg)[:-1]]


def single_corner(theta_deg):
    c = np.array([1.2e-3, -0.75e-3])
    p0 = np.array([-3.0e-3, -0.75e-3])
    h = np.deg2rad(theta_deg)
    p2 = c + 1.8e-3 * np.array([np.cos(h), np.sin(h)])
    px, py = _extend([p0[0], c[0], p2[0]], [p0[1], c[1], p2[1]])
    return dict(name=f"F1_theta{theta_deg}", family="F1", param=float(theta_deg), path=_spec(px, py),
                n_sim=160, corner_steps=[112])


def zigzag(turn_deg, leg_mm, n_sim=160):
    l = leg_mm * 1e-3
    n_legs = int(np.ceil(n_sim * STEP / l)) + 1
    if turn_deg == 180:
        px, py = [-l / 2], [0.0]
        for i in range(n_legs):
            px.append(px[-1] + (l if i % 2 == 0 else -l))
            py.append(0.0)
    elif turn_deg == 150:
        a = np.deg2rad(75.0)
        px, py = [-0.5 * n_sim * STEP * np.cos(a)], [-0.5 * l * np.sin(a)]
        for i in range(n_legs):
            s = 1.0 if i % 2 == 0 else -1.0
            px.append(px[-1] + l * np.cos(a))
            py.append(py[-1] + s * l * np.sin(a))
    else:
        raise ValueError(turn_deg)
    px, py = _extend(px, py)
    corners = [k for k in _steps_at_vertices(px, py) if k < n_sim]
    return dict(name=f"F2_turn{turn_deg}_l{leg_mm:g}mm", family="F2", param=float(leg_mm), turn=turn_deg,
                path=_spec(px, py), n_sim=n_sim, corner_steps=corners)


def arc(R_mm, leg_mm=2.0, ds=5e-6):
    R, L = R_mm * 1e-3, leg_mm * 1e-3
    x0 = -1.5e-3
    xc = x0 + L
    n_arc = max(8, int(np.ceil(np.pi * R / ds)))
    ang = np.linspace(-np.pi / 2, np.pi / 2, n_arc + 1)
    px = [x0] + list(xc + R * np.cos(ang)) + [xc - L]
    py = [-R] + list(R * np.sin(ang)) + [R]
    px, py = _extend(px, py)
    total = 2 * L + np.pi * R
    n_sim = int(round(total / STEP))
    k0, k1 = int(round(L / STEP)), int(round((L + np.pi * R) / STEP))
    return dict(name=f"F3_R{R_mm:g}mm", family="F3", param=float(R_mm), path=_spec(px, py), n_sim=n_sim,
                corner_steps=[k0, k1])


def family_paths():
    out = [single_corner(t) for t in THETAS]
    out += [zigzag(t, l) for t in ZIG_TURNS for l in LEGS_MM]
    out += [arc(R) for R in RADII_MM]
    return out
