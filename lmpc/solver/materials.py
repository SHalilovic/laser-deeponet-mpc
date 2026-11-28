"""Thermophysical properties of AISI 304 stainless steel (torch port).

The piecewise polynomials and the clamping ranges are copied verbatim from the
legacy ``material_properties.py`` and ``FD_solver_3D.py`` (Revision 0), so the
material model is unchanged. Only the discretization of the PDE changes in
Revision 1.

Clamping used by the legacy solver before evaluating the properties:
    k   : T in [1, 887] K   (constant above 887 K)
    rho : T in [4, 1700] K  (constant above 1700 K)
    cp  : T in [4, 1311] K  (constant above 1311 K)
Non-finite temperatures are replaced by T0 for the property evaluation only.
"""
from __future__ import annotations

import torch

K_RANGE = (1.0, 887.0)
RHO_RANGE = (4.0, 1700.0)
CP_RANGE = (4.0, 1311.0)


def _clean(T: torch.Tensor, T0: float) -> torch.Tensor:
    return torch.where(torch.isfinite(T), T, torch.full_like(T, T0))


def k_304(T: torch.Tensor) -> torch.Tensor:
    """Thermal conductivity [W/(m K)]; T is clamped to [1, 887] K."""
    T = T.clamp(*K_RANGE)
    k1 = -0.03740871 + 0.06460546 * T + 0.003720604 * T**2 - 8.390067e-5 * T**3 + 6.006594e-7 * T**4
    k2 = -1.031521 + 0.1813807 * T - 0.001088656 * T**2 + 3.411681e-6 * T**3 - 3.988389e-9 * T**4
    k3 = -1.258169 + 0.1023945 * T - 2.189547e-4 * T**2 + 2.312931e-7 * T**3 - 8.903937e-11 * T**4
    return torch.where(T < 45.0, k1, torch.where(T < 283.0, k2, k3))


def dk_304(T: torch.Tensor) -> torch.Tensor:
    """dk/dT [W/(m K^2)] of ``k_304`` (zero where the clamp is active)."""
    Tc = T.clamp(*K_RANGE)
    d1 = 0.06460546 + 2 * 0.003720604 * Tc - 3 * 8.390067e-5 * Tc**2 + 4 * 6.006594e-7 * Tc**3
    d2 = 0.1813807 - 2 * 0.001088656 * Tc + 3 * 3.411681e-6 * Tc**2 - 4 * 3.988389e-9 * Tc**3
    d3 = 0.1023945 - 2 * 2.189547e-4 * Tc + 3 * 2.312931e-7 * Tc**2 - 4 * 8.903937e-11 * Tc**3
    d = torch.where(Tc < 45.0, d1, torch.where(Tc < 283.0, d2, d3))
    inside = (T > K_RANGE[0]) & (T < K_RANGE[1])
    return torch.where(inside, d, torch.zeros_like(d))


def rho_304(T: torch.Tensor) -> torch.Tensor:
    """Density [kg/m^3]; T is clamped to [4, 1700] K."""
    T = T.clamp(*RHO_RANGE)
    r1 = 7930.967 + 0.03300298 * T - 9.663581e-4 * T**2 - 2.917178e-6 * T**3
    r2 = 7945.333 - 0.1981948 * T - 3.713764e-4 * T**2 + 2.213069e-7 * T**3 - 5.128456e-11 * T**4
    return torch.where(T < 93.0, r1, r2)


def cp_304(T: torch.Tensor) -> torch.Tensor:
    """Specific heat capacity [J/(kg K)]; T is clamped to [4, 1311] K."""
    T = T.clamp(*CP_RANGE)
    c1 = 4.80349978 - 1.97398861 * T + 0.433444409 * T**2 - 0.0314324757 * T**3 + 8.32403453e-4 * T**4
    c2 = -0.224295746 + 0.760568357 * T - 0.0400750758 * T**2 + 0.00218176061 * T**3 - 1.83602372e-5 * T**4
    c3 = 8.9262753 - 2.90098686 * T + 0.147079315 * T**2 - 0.00125489708 * T**3 + 3.41401137e-6 * T**4
    c4 = 270.215021 - 1.21051111 * T + 0.0215156635 * T**2 - 7.51184063e-5 * T**3 + 8.13679634e-8 * T**4
    c5 = (109.207295 + 2.5717751 * T - 0.00652809855 * T**2 + 7.78752439e-6 * T**3
          - 4.16791252e-9 * T**4 + 8.09061335e-13 * T**5)
    return torch.where(T < 14.0, c1, torch.where(T < 47.0, c2, torch.where(
        T < 128.0, c3, torch.where(T < 310.0, c4, c5))))


class Material:
    """Property model used by the solver.

    kind = "ss304"    : the legacy 304 correlations with the legacy clamps.
    kind = "constant" : constant k, rho, cp (used by verification tests).
    """

    def __init__(self, kind: str = "ss304", T0: float = 293.15,
                 k: float = 20.0, rho: float = 7900.0, cp: float = 500.0):
        if kind not in ("ss304", "constant"):
            raise ValueError(f"unknown material kind {kind!r}")
        self.kind, self.T0 = kind, T0
        self.k_c, self.rho_c, self.cp_c = k, rho, cp

    def props(self, T: torch.Tensor):
        """Return (k, rho*cp) at the nodes."""
        if self.kind == "constant":
            return (torch.full_like(T, self.k_c), torch.full_like(T, self.rho_c * self.cp_c))
        Tc = _clean(T, self.T0)
        return k_304(Tc), rho_304(Tc) * cp_304(Tc)

    def dk(self, T: torch.Tensor) -> torch.Tensor:
        if self.kind == "constant":
            return torch.zeros_like(T)
        return dk_304(_clean(T, self.T0))

    def alpha_bound(self, T_hi: float = 2000.0, n: int = 20001) -> float:
        """Upper bound max_T k(T) / min_T (rho cp)(T) on [T0, T_hi] (stability)."""
        if self.kind == "constant":
            return self.k_c / (self.rho_c * self.cp_c)
        T = torch.linspace(self.T0, T_hi, n, dtype=torch.float64)
        k, C = self.props(T)
        return float(k.max() / C.min())
