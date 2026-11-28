"""Batched finite-volume solver for the laser heating problem (PyTorch).

PDE (form = "conservative", Eq. (1) of the paper):
    rho(T) cp(T) dT/dt = div( k(T) grad T )                in the plate
    k dT/dz = q(x, y, t)        at z = Lz (laser flux enters the plate)
    dT/dn = 0                   on the four side faces
    T = T0                      at z = 0
    T(x, 0) = T0
    q = P / (2 pi sigma^2) exp(-|x - x_c(t)|^2 / (2 sigma^2))

form = "alpha_lap" reproduces the Revision 0 solver, which computes
rho cp dT/dt = k lap(T) (the k'(T)|grad T|^2 term is missing).

Vertex-centered finite volumes (see grid.py), explicit time integration with
m sub-steps per control interval (forward Euler or SSP-RK2), zero-order hold
of the laser power over the control interval. All B runs of a batch advance
together on one device.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import SolverConfig
from .grid import Grid, fe_stable_dt, make_grid
from .materials import Material


class UnstableConfigError(ValueError):
    pass


def _raise_recompile_limit(limit: int = 256) -> None:
    """torch.compile builds one kernel set per tensor shape (grid x batch size). Its
    default limit of 8 shapes per function is too low for a study with many grids;
    beyond the limit PyTorch silently falls back to the slow uncompiled path."""
    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):              # name depends on version
        if hasattr(cfg, name) and getattr(cfg, name) < limit:
            setattr(cfg, name, limit)
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(cfg, name) and getattr(cfg, name) < 4 * limit:
            setattr(cfg, name, 4 * limit)


class FVHeatSolver:
    def __init__(self, cfg: SolverConfig, batch: int = 1, device: str = "cpu",
                 dtype: torch.dtype = torch.float64, allow_unstable: bool = False,
                 compile_rhs: bool = False):
        cfg.validate()
        self.cfg = cfg
        self.B = int(batch)
        self.device = torch.device(device)
        self.dtype = dtype
        self.grid: Grid = make_grid(cfg)
        self.mat = Material(cfg.material, cfg.T0, cfg.k_const, cfg.rho_const, cfg.cp_const)

        g, kw = self.grid, dict(device=self.device, dtype=dtype)
        self.x = torch.as_tensor(g.x, **kw)
        self.y = torch.as_tensor(g.y, **kw)
        self.inv_h = 1.0 / g.h
        self.inv_dx_cv = torch.as_tensor(1.0 / g.dx_cv, **kw).view(1, -1, 1, 1)
        self.inv_dy_cv = torch.as_tensor(1.0 / g.dy_cv, **kw).view(1, 1, -1, 1)
        self.inv_dz_cv = torch.as_tensor(1.0 / g.dz_cv, **kw).view(1, 1, 1, -1)
        self.inv_dz_face = torch.as_tensor(1.0 / g.dz_face, **kw).view(1, 1, 1, -1)
        self.area_xy = torch.as_tensor(np.outer(g.dx_cv, g.dy_cv), **kw)           # (Nx, Ny)
        self.vol = torch.as_tensor(g.dx_cv[:, None, None] * g.dy_cv[None, :, None]
                                   * g.dz_cv[None, None, :], **kw)                  # (Nx, Ny, Nz)

        # time stepping
        self.alpha_bound = self.mat.alpha_bound()
        self.dt_fe_max = fe_stable_dt(g, self.alpha_bound)
        if cfg.substeps is None:
            m = math.ceil(cfg.dt_control / (cfg.stability_safety * self.dt_fe_max) - 1e-12)
        else:
            m = int(cfg.substeps)
        self.m = max(1, m)
        self.dt_sub = cfg.dt_control / self.m
        if self.dt_sub > self.dt_fe_max and not allow_unstable:
            raise UnstableConfigError(
                f"dt_sub = {self.dt_sub:.3e} s exceeds the stability bound {self.dt_fe_max:.3e} s; "
                f"use substeps >= {math.ceil(cfg.dt_control / self.dt_fe_max)} or substeps=None")
        if cfg.integrator == "rk2":
            self.stage_offsets = [0.0, self.dt_sub]
        elif cfg.source_time == "legacy_end":
            self.stage_offsets = [self.dt_sub]
        else:
            self.stage_offsets = [0.0]

        if compile_rhs:                       # optional kernel fusion (checked by test V5c)
            _raise_recompile_limit()
            self.rhs = torch.compile(self.rhs, dynamic=False)
        self.T: Optional[torch.Tensor] = None
        self.n = 0
        self._xc = self._yc = None   # (B, N, m, S) stage positions
        self._xe = self._ye = None   # (B, N) positions at the end of each control interval
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, T_init: Optional[torch.Tensor] = None) -> None:
        shape = (self.B,) + self.grid.shape
        if T_init is None:
            self.T = torch.full(shape, self.cfg.T0, device=self.device, dtype=self.dtype)
        else:
            self.T = T_init.to(self.device, self.dtype).clone().expand(shape).clone()
        self.n = 0

    def state(self):
        return self.T.clone(), self.n

    def set_state(self, T: torch.Tensor, n: int) -> None:
        self.T = T.to(self.device, self.dtype).clone()
        self.n = int(n)

    # ------------------------------------------------------------------ paths
    def set_paths(self, path_fns: Sequence[Callable], n_steps: int) -> None:
        """path_fns: one callable per batch member, f(times) -> (x, y)."""
        if len(path_fns) != self.B:
            raise ValueError(f"need {self.B} path functions, got {len(path_fns)}")
        dt_c, m = self.cfg.dt_control, self.m
        base = (np.arange(n_steps)[:, None] * dt_c + np.arange(m)[None, :] * self.dt_sub)
        times = base[:, :, None] + np.asarray(self.stage_offsets)[None, None, :]      # (N, m, S)
        t_end = (np.arange(n_steps) + 1) * dt_c
        xs, ys, xe, ye = [], [], [], []
        for f in path_fns:
            x, y = f(times)
            xs.append(x); ys.append(y)
            a, b = f(t_end)
            xe.append(a); ye.append(b)
        kw = dict(device=self.device, dtype=self.dtype)
        self._xc = torch.as_tensor(np.stack(xs), **kw)
        self._yc = torch.as_tensor(np.stack(ys), **kw)
        self._xe, self._ye = np.stack(xe), np.stack(ye)
        self.n_steps = n_steps

    # ------------------------------------------------------------------ physics
    def _face(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.cfg.face_k == "arithmetic":
            return 0.5 * (a + b)
        return 2.0 * a * b / (a + b)

    def laser_flux(self, P: torch.Tensor, xc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
        """q (B, Nx, Ny) [W/m^2] for powers P (B,) and centers (B,)."""
        s2 = 2.0 * self.cfg.sigma ** 2
        gx = torch.exp(-(self.x[None, :] - xc[:, None]) ** 2 / s2)
        gy = torch.exp(-(self.y[None, :] - yc[:, None]) ** 2 / s2)
        amp = P / (math.pi * s2)
        return amp[:, None, None] * gx[:, :, None] * gy[:, None, :]

    def _net(self, T: torch.Tensor, k: Optional[torch.Tensor], q_top: torch.Tensor) -> torch.Tensor:
        """Sum over faces of the heat flux into each node divided by its CV size
        (k = None: unit conductivity, flux q_top / k_top at the top)."""
        dT = T[:, 1:] - T[:, :-1]
        Fx = dT * self.inv_h if k is None else self._face(k[:, :-1], k[:, 1:]) * dT * self.inv_h
        out = (F.pad(Fx, (0, 0, 0, 0, 0, 1)) - F.pad(Fx, (0, 0, 0, 0, 1, 0))) * self.inv_dx_cv
        dT = T[:, :, 1:] - T[:, :, :-1]
        Fy = dT * self.inv_h if k is None else self._face(k[:, :, :-1], k[:, :, 1:]) * dT * self.inv_h
        out = out + (F.pad(Fy, (0, 0, 0, 1)) - F.pad(Fy, (0, 0, 1, 0))) * self.inv_dy_cv
        dT = T[..., 1:] - T[..., :-1]
        Fz = dT * self.inv_dz_face if k is None else \
            self._face(k[..., :-1], k[..., 1:]) * dT * self.inv_dz_face
        top = torch.zeros_like(T[..., :1])
        top = top + q_top.unsqueeze(-1)
        net_z = F.pad(Fz, (0, 1)) - F.pad(Fz, (1, 0))
        net_z = torch.cat([net_z[..., :-1], net_z[..., -1:] + top], dim=-1)
        return out + net_z * self.inv_dz_cv

    def rhs(self, T: torch.Tensor, q_top: torch.Tensor,
            S: Optional[torch.Tensor] = None) -> torch.Tensor:
        """dT/dt at every node. q_top (B, Nx, Ny) W/m^2, S optional volumetric
        source (B, Nx, Ny, Nz) W/m^3. The bottom row is overwritten by the caller."""
        k, C = self.mat.props(T)
        if self.cfg.form == "conservative":
            div = self._net(T, k, q_top)
            if S is not None:
                div = div + S
            return div / C
        k_top = k[..., -1]
        lap = self._net(T, None, q_top / k_top)
        out = (k / C) * lap
        if S is not None:
            out = out + S / C
        return out

    def _bottom(self, T: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.full_like(T[..., :1], self.cfg.T0), T[..., 1:]], dim=-1)

    def advance(self, T: torch.Tensor, dt: float, q_stages: List[torch.Tensor],
                S_stages: Optional[List[Optional[torch.Tensor]]] = None) -> torch.Tensor:
        """One sub-step. q_stages / S_stages hold the source at self.stage_offsets."""
        S_stages = S_stages or [None] * len(q_stages)
        if self.cfg.integrator == "euler":
            return self._bottom(T + dt * self.rhs(T, q_stages[0], S_stages[0]))
        T1 = self._bottom(T + dt * self.rhs(T, q_stages[0], S_stages[0]))
        return self._bottom(0.5 * (T + T1 + dt * self.rhs(T1, q_stages[1], S_stages[1])))

    # ------------------------------------------------------------------ control-level API
    def step(self, P) -> None:
        """Advance all runs by one control interval with powers P (B,)."""
        if self._xc is None:
            raise RuntimeError("call set_paths() first")
        if self.n >= self.n_steps:
            raise RuntimeError("path positions were precomputed for fewer steps")
        P = torch.as_tensor(P, device=self.device, dtype=self.dtype).reshape(self.B)
        n, T = self.n, self.T
        for j in range(self.m):
            q = [self.laser_flux(P, self._xc[:, n, j, s], self._yc[:, n, j, s])
                 for s in range(len(self.stage_offsets))]
            T = self.advance(T, self.dt_sub, q)
        self.T = T
        self.n += 1

    def surface_pixels(self) -> torch.Tensor:
        s = self.grid.pixel_stride
        return self.T[:, ::s, ::s, -1]

    def tmax(self) -> torch.Tensor:
        """Measured peak temperature: maximum over the camera pixels (B,)."""
        return self.surface_pixels().amax(dim=(1, 2))

    def check_finite(self) -> None:
        if not bool(torch.isfinite(self.T).all()):
            raise FloatingPointError(f"non-finite temperature after step {self.n}")

    def run(self, powers, store_frames: bool = True, check_every: int = 50):
        """powers (B, N) in W. Returns dict with tmax (B, N), frames (B, N, Nxp, Nyp)
        float32 on the CPU (if store_frames), and laser positions (B, N, 2) at the
        end of each control interval."""
        powers = np.asarray(powers, dtype=float)
        if powers.ndim == 1:
            powers = powers[None, :]
        Bn, N = powers.shape
        if Bn != self.B or N > self.n_steps:
            raise ValueError("powers must have shape (B, N) with N <= precomputed steps")
        # results are accumulated on the device and copied once (no per-step sync)
        tmax = torch.empty((self.B, N), device=self.device, dtype=torch.float64)
        frames = None
        if store_frames:
            s = self.grid.pixel_stride
            frames = torch.empty((self.B, N, len(self.grid.x[::s]), len(self.grid.y[::s])),
                                 device=self.device, dtype=torch.float32)
        P_all = torch.as_tensor(powers, device=self.device, dtype=self.dtype)
        for k in range(N):
            self.step(P_all[:, k])
            tmax[:, k] = self.tmax().double()
            if store_frames:
                frames[:, k] = self.surface_pixels().float()
            if (k + 1) % check_every == 0:
                self.check_finite()
        self.check_finite()
        pos = np.stack([self._xe[:, :N], self._ye[:, :N]], axis=-1)
        return dict(tmax=tmax.cpu().numpy(), frames=None if frames is None else frames.cpu().numpy(),
                    positions=pos)

    # ------------------------------------------------------------------ diagnostics
    def energy_balance(self, T: torch.Tensor, q_top: torch.Tensor):
        """Discrete energy balance of the conservative form at state T:
        returns (sum_i C_i V_i dT_i/dt over non-Dirichlet nodes,
                 boundary heat flow = laser input - heat leaving through z = 0)."""
        if self.cfg.form != "conservative":
            raise ValueError("energy balance holds for the conservative form only")
        k, C = self.mat.props(T)
        dTdt = self.rhs(T, q_top)
        lhs = (C * dTdt * self.vol)[..., 1:].sum(dim=(1, 2, 3))
        Fz0 = self._face(k[..., 0], k[..., 1]) * (T[..., 1] - T[..., 0]) * float(1.0 / self.grid.dz_face[0])
        rhs = ((q_top - Fz0) * self.area_xy).sum(dim=(1, 2))
        return lhs, rhs

    def describe(self) -> dict:
        g = self.grid
        return dict(config=self.cfg.to_dict(), config_hash=self.cfg.hash(),
                    nodes=list(g.shape), n_nodes=g.n_nodes, h=g.h,
                    dz_top=float(g.dz_face[-1]), dz_bottom=float(g.dz_face[0]),
                    substeps=self.m, dt_sub=self.dt_sub, dt_fe_max=self.dt_fe_max,
                    alpha_bound=self.alpha_bound, device=str(self.device),
                    dtype=str(self.dtype).replace("torch.", ""), batch=self.B)
