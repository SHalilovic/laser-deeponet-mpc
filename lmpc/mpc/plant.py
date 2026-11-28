"""FDM plant for closed-loop runs and the measurement / feature construction.

The plant is the Revision 1 solver (production discretization) advanced one control
interval per step. The measurement is the surface temperature on the 100 um camera
pixels; T_max is their maximum. Features are built exactly as the training windows
(lmpc.data.windows): trunk = [T_max(t_k), T(xi(t_{k+1})), ..., T(xi(t_{k+Nh}))] from the
current pixel field, path rows = [xi(t_{k+i-1}), (xi(t_{k+i}) - xi(t_{k+i-1})) / dt].
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch

from ..data.windows import nearest_index
from ..solver import FVHeatSolver, SolverConfig, make_path


def path_coords(path_spec: dict, n_steps: int, Nh: int, dt: float, sigma: float = 100e-6) -> np.ndarray:
    """xi(t_j) for j = 0 .. n_steps + Nh + 1 (np.linspace grid as in Revision 0)."""
    f = make_path(path_spec, dt, sigma)
    t = np.linspace(0.0, (n_steps + Nh + 1) * dt, n_steps + Nh + 2)
    x, y = f(t)
    return np.column_stack([x, y])


def path_rows(coords: np.ndarray, k: int, Nh: int, dt: float) -> np.ndarray:
    """(Nh, 4) rows [X, Y, Vx, Vy] of the window starting at t_k."""
    cs = coords[k:k + Nh]
    ce = coords[k + 1:k + Nh + 1]
    return np.hstack([cs, (ce - cs) / dt])


def trunk_temps(field: np.ndarray, tmax_k: float, coords: np.ndarray, k: int, Nh: int,
                x_pix: np.ndarray, y_pix: np.ndarray) -> np.ndarray:
    fe = coords[k + 1:k + Nh + 1]
    ix = nearest_index(x_pix, fe[:, 0])
    iy = nearest_index(y_pix, fe[:, 1])
    return np.concatenate([[tmax_k], field[ix, iy]])


class Plant:
    """Wrapper of FVHeatSolver (one run, or a batch of runs on different paths) with timing.
    The solver object is kept across reset() calls, so a compiled right-hand side is reused."""

    def __init__(self, cfg: SolverConfig, path_spec, n_steps: int, device: str = "cpu",
                 compile_rhs: bool = False):
        specs = path_spec if isinstance(path_spec, (list, tuple)) else [path_spec]
        self.cfg = cfg
        self.solver = FVHeatSolver(cfg, batch=len(specs), device=device, compile_rhs=compile_rhs)
        self.reset(specs, n_steps)
        s = self.solver.grid.pixel_stride
        self.x_pix = np.asarray(self.solver.grid.x[::s])
        self.y_pix = np.asarray(self.solver.grid.y[::s])
        self.device = device
        self.step_s = []

    def reset(self, path_spec, n_steps: int) -> None:
        specs = path_spec if isinstance(path_spec, (list, tuple)) else [path_spec]
        if len(specs) != self.solver.B:
            raise ValueError("number of paths must equal the plant batch size")
        self.solver.reset()
        self.solver.set_paths([make_path(p, self.cfg.dt_control, self.cfg.sigma) for p in specs], n_steps)
        self.step_s = []

    @property
    def n(self) -> int:
        return self.solver.n

    def field(self, b: int = 0) -> np.ndarray:
        return self.solver.surface_pixels()[b].double().cpu().numpy()

    def fields(self) -> np.ndarray:
        return self.solver.surface_pixels().double().cpu().numpy()

    def step(self, P) -> np.ndarray:
        t0 = time.perf_counter()
        self.solver.step(np.atleast_1d(np.asarray(P, dtype=float)))
        tm = self.solver.tmax().cpu().numpy()          # synchronizes the device
        self.step_s.append(time.perf_counter() - t0)
        return tm

    def state(self):
        return self.solver.state()

    def set_state(self, T: torch.Tensor, n: int):
        self.solver.set_state(T, n)
