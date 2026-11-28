"""Ensemble of trained surrogates (option O2): mean prediction and member spread.

All members must be models of one kind with the same horizon and trunk (O2: the five corner
models main_corner_s0..s4, which differ only in the split and initialization seed; O7: five TiDE or
five MSD-H models, lmpc/models/history.py).
Each member keeps its own standardization; the ensemble prediction is the plain mean of the
members' predictions in K, the spread is their sample standard deviation (ddof = 1).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .registry import model_dir
from .store import Surrogate


class EnsembleSurrogate:
    kind = "msdeeponet"

    def __init__(self, members: Sequence[Surrogate], name: str = "ensemble"):
        if len(members) < 2:
            raise ValueError("an ensemble needs at least two members")
        k0 = members[0]
        for m in members:
            if m.kind != k0.kind or m.kind not in ("msdeeponet", "tide") or m.Nh != k0.Nh \
                    or int(m.spec["trunk_dim"]) != int(k0.spec["trunk_dim"]) or m.trunk != k0.trunk:
                raise ValueError("ensemble members must be MS-DeepONets (or TiDEs) with the same horizon and trunk")
        self.members = list(members)
        self.kind = k0.kind
        self.name = name
        self.Nh = k0.Nh
        self.spec = dict(k0.spec)
        self.meta = dict(ensemble=[str(m.folder) for m in members])

    @classmethod
    def from_names(cls, names: Sequence[str], device: str = "cpu"):
        from .loader import load_surrogate
        return cls([load_surrogate(n, device=device) for n in names], name="+".join(names))

    @property
    def trunk(self) -> str:
        return self.members[0].trunk

    def predict_members(self, U, Y) -> np.ndarray:
        return np.stack([m.predict(U, Y) for m in self.members])          # (M, n, Nh)

    def predict(self, U, Y) -> np.ndarray:
        return self.predict_members(U, Y).mean(axis=0)

    def predict_sd(self, U, Y) -> np.ndarray:
        return self.predict_members(U, Y).std(axis=0, ddof=1)
