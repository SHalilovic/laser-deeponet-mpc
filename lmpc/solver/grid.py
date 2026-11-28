"""Tensor-product vertex-centered grid with a graded depth direction.

Nodes sit on the domain boundary. Every node owns a control volume bounded by
the mid-points to its neighbors; boundary nodes own half volumes. With a uniform
grid and constant properties this finite-volume scheme coincides with the
legacy central-difference scheme (mirror nodes on the sides, ghost node at the
top), which is what verification test V1 checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import SolverConfig


@dataclass
class Grid:
    x: np.ndarray          # (Nx,) node coordinates
    y: np.ndarray          # (Ny,)
    z: np.ndarray          # (Nz,) z[0] = 0 (bottom), z[-1] = Lz (top)
    h: float               # in-plane spacing (uniform)
    dx_cv: np.ndarray      # (Nx,) control-volume widths (h/2 at the two ends)
    dy_cv: np.ndarray      # (Ny,)
    dz_face: np.ndarray    # (Nz-1,) node-to-node distances in z
    dz_cv: np.ndarray      # (Nz,) control-volume heights (half cells at bottom and top)
    pixel_stride: int      # every pixel_stride-th node in x and y is a camera pixel

    @property
    def shape(self):
        return (len(self.x), len(self.y), len(self.z))

    @property
    def n_nodes(self) -> int:
        return len(self.x) * len(self.y) * len(self.z)


def _uniform_nodes(L: float, h: float, lo: float) -> np.ndarray:
    n = L / h
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"length {L} is not an integer multiple of spacing {h}")
    return np.linspace(lo, lo + L, int(round(n)) + 1)


def graded_cells_from_top(Lz: float, dz_top: float, g_max: float) -> np.ndarray:
    """Cell sizes ordered from the top surface downward.

    Geometric growth with the fewest cells such that the ratio g <= g_max and
    the sizes sum exactly to Lz: dz_top * (g^N - 1) / (g - 1) = Lz.
    """
    if dz_top <= 0 or dz_top > Lz:
        raise ValueError("need 0 < dz_top <= Lz")
    n_uni = Lz / dz_top
    if g_max <= 1.0 + 1e-12:
        if abs(n_uni - round(n_uni)) > 1e-9:
            raise ValueError("uniform depth grid needs Lz / dz_top integer")
        return np.full(int(round(n_uni)), dz_top)

    def total(g, n):
        return dz_top * n if abs(g - 1) < 1e-14 else dz_top * (g**n - 1) / (g - 1)

    n = 1
    while total(g_max, n) < Lz:
        n += 1
    if n >= n_uni - 1e-12:           # uniform cells already fit
        n_int = int(math.floor(n_uni + 1e-9))
        if abs(n_uni - n_int) < 1e-9:
            return np.full(n_int, dz_top)
    lo, hi = 1.0 + 1e-15, g_max      # bisection for g with total(g, n) = Lz
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid, n) < Lz:
            lo = mid
        else:
            hi = mid
    g = 0.5 * (lo + hi)
    cells = dz_top * g ** np.arange(n)
    cells *= Lz / cells.sum()         # remove round-off in the sum
    return cells


def make_grid(cfg: SolverConfig) -> Grid:
    cfg.validate()
    h = cfg.h_xy / cfg.xy_refine
    x = _uniform_nodes(cfg.Lx, h, -cfg.Lx / 2)
    y = _uniform_nodes(cfg.Ly, h, -cfg.Ly / 2)

    stride = cfg.pixel_h / h
    if abs(stride - round(stride)) > 1e-9:
        raise ValueError("pixel_h must be an integer multiple of the in-plane spacing")
    stride = int(round(stride))
    if abs(cfg.Lx / cfg.pixel_h - round(cfg.Lx / cfg.pixel_h)) > 1e-9:
        raise ValueError("Lx must be an integer multiple of pixel_h")

    if cfg.z_mode == "uniform":
        cells_bottom_up = np.diff(_uniform_nodes(cfg.Lz, cfg.dz, 0.0))
    else:
        cells_bottom_up = graded_cells_from_top(cfg.Lz, cfg.dz_top, cfg.z_growth_max)[::-1]
    if cfg.z_refine > 1:
        cells_bottom_up = np.repeat(cells_bottom_up / cfg.z_refine, cfg.z_refine)
    z = np.concatenate(([0.0], np.cumsum(cells_bottom_up)))
    z[-1] = cfg.Lz

    dz_face = np.diff(z)
    dz_cv = np.empty_like(z)
    dz_cv[0] = dz_face[0] / 2
    dz_cv[-1] = dz_face[-1] / 2
    dz_cv[1:-1] = (dz_face[:-1] + dz_face[1:]) / 2

    def cv(n):
        w = np.full(n, h)
        w[0] = w[-1] = h / 2
        return w

    return Grid(x=x, y=y, z=z, h=h, dx_cv=cv(len(x)), dy_cv=cv(len(y)),
                dz_face=dz_face, dz_cv=dz_cv, pixel_stride=stride)


def fe_stable_dt(grid: Grid, alpha_bound: float) -> float:
    """Sufficient forward-Euler stability limit dt <= 1 / max_i D_i (Gershgorin),
    with D_i = alpha_bound * (sum of face conductances / control volume) at node i.
    SSP-RK2 has the same limit on the negative real axis."""
    gx = 2.0 / grid.h**2                      # interior and half-cell nodes alike
    gz = np.zeros_like(grid.z)
    gz[1:-1] = (1.0 / grid.dz_face[:-1] + 1.0 / grid.dz_face[1:]) / grid.dz_cv[1:-1]
    gz[-1] = (1.0 / grid.dz_face[-1]) / grid.dz_cv[-1]
    return 1.0 / (alpha_bound * (2 * gx + gz[1:].max()))
