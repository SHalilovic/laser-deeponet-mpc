"""Laser path positions x_c(t), y_c(t).

The path geometries are taken from the legacy (Revision 0) path code, so that
every path is identical to the one used for the submitted paper. The legacy
folder is found as follows:

    1. environment variable LMPC_LEGACY_DIR, if set;
    2. otherwise the folder "legacy" next to "lmpc" (self-contained bundle);
    3. otherwise the parent folder of the code folder ("Python version").

Path specifications (JSON-compatible dicts):

    {"kind": "legacy", "type": "VerticalScanPath",
     "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2,
                "x_center": 0.0, "y_center": 0.0}}
        -> legacy get_laser_path_functions; "dt_path" defaults to the control
           interval (as in all Revision 0 runs; the spiral geometry depends on it).

    {"kind": "polyline", "x": [...], "y": [...], "x_center": 0.0, "y_center": 0.0}
        -> constant-speed motion along the waypoints with the legacy
           diagonal_scan_position (used by the corner-rich generator).

    {"kind": "linear", "start": [x0, y0], "angle": rad}
        -> straight line at speed v (used by tests).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

V_SCAN = 0.3  # m/s, legacy config.v

_LEGACY_CACHE = {}


def legacy_dir() -> Path:
    env = os.environ.get("LMPC_LEGACY_DIR")
    if env:
        return Path(env).resolve()
    bundled = Path(__file__).resolve().parents[2] / "legacy"
    if (bundled / "get_laser_path_functions.py").exists():
        return bundled
    return Path(__file__).resolve().parents[3]


def _legacy(module: str):
    if module not in _LEGACY_CACHE:
        d = str(legacy_dir())
        if d not in sys.path:
            sys.path.insert(0, d)
        _LEGACY_CACHE[module] = importlib.import_module(module)
    return _LEGACY_CACHE[module]


def _legacy_config(spec: dict, dt_control: float, sigma: float):
    cfg = _legacy("get_default_config").get_default_config()
    cfg.dt = dt_control
    cfg.sigma = sigma
    cfg.v = spec.get("v", V_SCAN)
    cfg.laser_path.type = spec["type"]
    params = dict(spec.get("params", {}))
    params.setdefault("dt_path", dt_control)
    for key, val in params.items():
        setattr(cfg.laser_path.params, key, val)
    return cfg


def make_path(spec: dict, dt_control: float, sigma: float = 100e-6
              ) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Return f(times) -> (x, y) for a path specification."""
    kind = spec.get("kind", "legacy")
    v = spec.get("v", V_SCAN)

    if kind == "linear":
        x0, y0 = spec.get("start", [0.0, 0.0])
        ang = spec.get("angle", 0.0)

        def f(t):
            t = np.asarray(t, dtype=float)
            return x0 + v * t * np.cos(ang), y0 + v * t * np.sin(ang)
        return f

    if kind == "polyline":
        dsp = _legacy("diagonal_scan_position").diagonal_scan_position
        px = np.asarray(spec["x"], dtype=float)
        py = np.asarray(spec["y"], dtype=float)
        xc, yc = spec.get("x_center", 0.0), spec.get("y_center", 0.0)
        seg = np.hypot(np.diff(px), np.diff(py))
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        tot = float(seg.sum())

        def f(t):
            t = np.atleast_1d(np.asarray(t, dtype=float))
            out = np.array([dsp(ti, v, px, py, seg, cum, tot, xc, yc) for ti in t.ravel()])
            return out[:, 0].reshape(t.shape), out[:, 1].reshape(t.shape)
        return f

    if kind == "legacy":
        cfg = _legacy_config(spec, dt_control, sigma)
        mod = _legacy("get_laser_path_functions")
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):     # legacy code prints
            a, b = mod.get_laser_path_functions(cfg)

        def f(t):
            # Evaluated point by point on purpose: some legacy path functions are
            # written for scalars and would broadcast silently on arrays.
            t = np.atleast_1d(np.asarray(t, dtype=float))
            xa = np.array([float(np.asarray(a(ti))) for ti in t.ravel()]).reshape(t.shape)
            ya = np.array([float(np.asarray(b(ti))) for ti in t.ravel()]).reshape(t.shape)
            return xa, ya
        return f

    raise ValueError(f"unknown path kind {kind!r}")
