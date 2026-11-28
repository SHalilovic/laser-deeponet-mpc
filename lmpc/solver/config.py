"""Solver configuration (one dataclass, serializable to JSON)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SolverConfig:
    # --- domain (m); x, y centered on 0, bottom at z = 0, top (laser) at z = Lz
    Lx: float = 0.015
    Ly: float = 0.010
    Lz: float = 0.002
    # --- in-plane grid: base spacing and nested refinement factor (h = h_xy / xy_refine)
    h_xy: float = 100e-6
    xy_refine: int = 1
    # --- depth grid
    z_mode: str = "graded"          # "uniform" | "graded"
    dz: float = 100e-6              # uniform spacing (z_mode = "uniform")
    dz_top: float = 25e-6           # spacing of the top cell (z_mode = "graded")
    z_growth_max: float = 1.15      # max ratio of neighboring cells (graded)
    z_refine: int = 1               # nested subdivision of every depth cell
    # --- PDE form and discretization
    form: str = "conservative"      # "conservative": rho cp dT/dt = div(k grad T)
                                    # "alpha_lap"   : rho cp dT/dt = k lap(T)  (Revision 0 form)
    face_k: str = "arithmetic"      # "arithmetic" | "harmonic" face conductivity
    integrator: str = "rk2"         # "euler" | "rk2" (SSP-RK2 / Heun)
    substeps: Optional[int] = None  # sub-steps per control interval; None = automatic
    stability_safety: float = 0.9   # used for the automatic choice and for the check
    source_time: str = "stage"      # "stage": source at the stage times (consistent)
                                    # "legacy_end": source at the end of each step (Revision 0)
    # --- time, laser, material
    dt_control: float = 1.25e-4     # control interval (zero-order hold of the power)
    sigma: float = 100e-6           # Gaussian standard deviation of the laser flux
    T0: float = 293.15              # initial temperature and bottom Dirichlet value
    material: str = "ss304"         # "ss304" | "constant"
    k_const: float = 20.0
    rho_const: float = 7900.0
    cp_const: float = 500.0
    # --- measurement grid (thermal-camera pixels), independent of the solver grid
    pixel_h: float = 100e-6

    # ------------------------------------------------------------------
    @classmethod
    def legacy(cls, **kw) -> "SolverConfig":
        """Exact Revision 0 scheme (FD_solver_3D.py / fd_stepper_3D.py)."""
        base = dict(z_mode="uniform", dz=100e-6, form="alpha_lap", integrator="euler",
                    substeps=1, source_time="legacy_end", xy_refine=1, z_refine=1)
        base.update(kw)
        return cls(**base)

    @classmethod
    def candidate(cls, **kw) -> "SolverConfig":
        """Starting point for the convergence study (production grid fixed at gate G2)."""
        base = dict(z_mode="graded", dz_top=25e-6, z_growth_max=1.15, form="conservative",
                    integrator="rk2", substeps=None, source_time="stage")
        base.update(kw)
        return cls(**base)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SolverConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown SolverConfig keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path) -> "SolverConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def hash(self) -> str:
        s = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    def validate(self) -> None:
        opts = dict(z_mode=("uniform", "graded"), form=("conservative", "alpha_lap"),
                    face_k=("arithmetic", "harmonic"), integrator=("euler", "rk2"),
                    source_time=("stage", "legacy_end"), material=("ss304", "constant"))
        for k, allowed in opts.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"{k} must be one of {allowed}, got {getattr(self, k)!r}")
        if self.source_time == "legacy_end" and self.integrator != "euler":
            raise ValueError("source_time='legacy_end' is defined for the euler integrator only")
        if self.xy_refine < 1 or self.z_refine < 1:
            raise ValueError("refinement factors must be >= 1")
