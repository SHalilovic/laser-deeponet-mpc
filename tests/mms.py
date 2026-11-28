"""Manufactured solution for verification test V3.

T_ex = T0 + A g(t) X(x) Y(y) Z(z) with
    X = 1 + 0.5 cos(pi (x - x_min) / Lx)       (dX/dx = 0 at both side faces)
    Y = 1 + 0.5 cos(pi (y - y_min) / Ly)
    Z = sin(pi z / (3 Lz))                      (Z = 0 at z = 0, dZ/dz != 0 at z = Lz)
    g = sin(pi t / (2 t_end))                   (g = 0 at t = 0)
With T0 = 400 K and A = 200 K the solution stays in [400, 790] K, where the
304 correlations are smooth single polynomial pieces. The volumetric source and
the top flux are chosen so that T_ex solves
    C(T) dT/dt = div(k(T) grad T) + S,   k dT/dz = q_top at z = Lz.
"""
import math

import torch

from lmpc.solver import materials as M


class MMS:
    def __init__(self, solver, T0=400.0, A=200.0, t_end=1e-3):
        self.s, self.T0, self.A, self.t_end = solver, T0, A, t_end
        g = solver.grid
        kw = dict(device=solver.device, dtype=solver.dtype)
        x = torch.as_tensor(g.x, **kw); y = torch.as_tensor(g.y, **kw); z = torch.as_tensor(g.z, **kw)
        Lx, Ly, Lz = solver.cfg.Lx, solver.cfg.Ly, solver.cfg.Lz
        ax, ay, az = math.pi / Lx, math.pi / Ly, math.pi / (3 * Lz)
        px, py = ax * (x - x[0]), ay * (y - y[0])
        self.X, self.dX, self.ddX = 1 + 0.5 * torch.cos(px), -0.5 * ax * torch.sin(px), -0.5 * ax**2 * torch.cos(px)
        self.Y, self.dY, self.ddY = 1 + 0.5 * torch.cos(py), -0.5 * ay * torch.sin(py), -0.5 * ay**2 * torch.cos(py)
        self.Z, self.dZ, self.ddZ = torch.sin(az * z), az * torch.cos(az * z), -az**2 * torch.sin(az * z)

    def _g(self, t):
        w = math.pi / (2 * self.t_end)
        return math.sin(w * t), w * math.cos(w * t)

    def _outer(self, a, b, c):
        return a[:, None, None] * b[None, :, None] * c[None, None, :]

    def exact(self, t):
        g, _ = self._g(t)
        return self.T0 + self.A * g * self._outer(self.X, self.Y, self.Z)

    def source(self, t):
        g, dg = self._g(t)
        A = self.A
        T = self.T0 + A * g * self._outer(self.X, self.Y, self.Z)
        lap = A * g * (self._outer(self.ddX, self.Y, self.Z) + self._outer(self.X, self.ddY, self.Z)
                       + self._outer(self.X, self.Y, self.ddZ))
        grad2 = (A * g) ** 2 * (self._outer(self.dX, self.Y, self.Z) ** 2
                                + self._outer(self.X, self.dY, self.Z) ** 2
                                + self._outer(self.X, self.Y, self.dZ) ** 2)
        k, C = self.s.mat.props(T)
        dk = self.s.mat.dk(T)
        dTdt = A * dg * self._outer(self.X, self.Y, self.Z)
        S = C * dTdt - (k * lap + dk * grad2)
        return S.unsqueeze(0).expand(self.s.B, -1, -1, -1)

    def top_flux(self, t):
        g, _ = self._g(t)
        T_top = self.T0 + self.A * g * (self.X[:, None] * self.Y[None, :]) * self.Z[-1]
        k, _ = self.s.mat.props(T_top)
        q = k * self.A * g * (self.X[:, None] * self.Y[None, :]) * self.dZ[-1]
        return q.unsqueeze(0).expand(self.s.B, -1, -1)

    def solve(self, n_sub=None):
        """Integrate to t_end with the solver's integrator; returns max-norm error."""
        s = self.s
        n = n_sub or math.ceil(self.t_end / (s.cfg.stability_safety * s.dt_fe_max))
        dt = self.t_end / n
        offs = [0.0, dt] if s.cfg.integrator == "rk2" else [0.0]
        T = torch.full((s.B,) + s.grid.shape, self.T0, device=s.device, dtype=s.dtype)
        for i in range(n):
            t = i * dt
            T = s.advance(T, dt, [self.top_flux(t + o) for o in offs],
                          [self.source(t + o) for o in offs])
        err = (T[0] - self.exact(self.t_end)).abs().max().item()
        return err, T
