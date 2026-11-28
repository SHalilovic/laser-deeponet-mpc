"""Model folders (model.pth, norm.npz, meta.json) and a physical-units predictor."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..common import write_json
from .deeponet import build_model

NORM_KEYS = ("u_mean", "u_std", "y_mean", "y_std", "s_mean", "s_std")


def save_model(folder, model, spec: dict, norm: dict, meta: dict) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pth")
    np.savez(folder / "norm.npz", **{k: np.asarray(norm[k], dtype=np.float64) for k in NORM_KEYS})
    write_json(folder / "meta.json", dict(spec=spec, **meta))


def is_complete(folder) -> bool:
    f = Path(folder) / "meta.json"
    return f.exists() and json.loads(f.read_text()).get("status") == "done"


class Surrogate:
    """Loaded model with its normalization; all inputs and outputs in physical units.

    U: (n, Nh, 5) branch rows [P, X, Y, Vx, Vy]; Y: (n, trunk_dim); returns (n, Nh) in K.
    For kind 'ssar' (single step, scalar trunk) predict() unrolls the model Nh times
    and feeds each prediction back as the next trunk (autoregressive mode).
    """

    def __init__(self, folder, device: str = "cpu", dtype=torch.float64):
        folder = Path(folder)
        self.folder = folder
        self.meta = json.loads((folder / "meta.json").read_text())
        self.spec = self.meta["spec"]
        self.kind = self.spec.get("kind", "msdeeponet")
        self.Nh = int(self.spec.get("deploy_horizon", self.spec["horizon"]))
        with np.load(folder / "norm.npz") as d:
            self.norm = {k: d[k] for k in NORM_KEYS}
        self.device, self.dtype = torch.device(device), dtype
        self.model = build_model(self.spec)
        sd = torch.load(folder / "model.pth", map_location="cpu")
        self.model.load_state_dict(sd)
        self.model.to(self.device, dtype).eval()
        self.model.requires_grad_(False)          # frozen: gradients flow to the inputs only
        self.t = {k: torch.as_tensor(v, device=self.device, dtype=dtype) for k, v in self.norm.items()}

    @classmethod
    def from_legacy(cls, pth, norm_npz, activation: str = "relu", device="cpu"):
        """Revision 0 model files (MS-DeepONet, Nh = 5, trunk 'temps')."""
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        with np.load(norm_npz) as d:
            norm = {k: d[k] for k in NORM_KEYS}
        spec = dict(kind="msdeeponet", branch_dim=25, trunk_dim=6, p=100, horizon=5, width=128,
                    activation=activation, trunk="temps")
        model = build_model(spec)
        model.load_state_dict(torch.load(pth, map_location="cpu"))
        save_model(tmp, model, spec, norm, dict(status="done", source=str(pth)))
        return cls(tmp, device=device)

    # ------------------------------------------------------------------ torch API
    def forward_t(self, U: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Differentiable prediction in physical units (U (n, Nh, 5), Y (n, d))."""
        n = U.shape[0]
        t = self.t
        if self.kind == "msdeeponet":
            u = (U.reshape(n, -1) - t["u_mean"]) / t["u_std"]
            y = (Y - t["y_mean"]) / t["y_std"]
            return self.model(u, y) * t["s_std"] + t["s_mean"]
        if self.kind == "lstm":
            u = (U - t["u_mean"]) / t["u_std"]
            y = (Y - t["y_mean"]) / t["y_std"]
            return self.model(u.reshape(n, -1), y) * t["s_std"] + t["s_mean"]
        if self.kind == "ssar":
            out, state = [], Y[:, :1]
            for i in range(U.shape[1]):
                u = (U[:, i, :] - t["u_mean"]) / t["u_std"]
                y = (state - t["y_mean"]) / t["y_std"]
                state = self.model(u, y) * t["s_std"] + t["s_mean"]
                out.append(state)
            return torch.cat(out, dim=1)
        raise ValueError(self.kind)

    def predict(self, U, Y) -> np.ndarray:
        U = torch.as_tensor(np.asarray(U), device=self.device, dtype=self.dtype)
        Y = torch.as_tensor(np.asarray(Y), device=self.device, dtype=self.dtype)
        if self.kind == "ssar":
            Y = Y[:, :1]
        with torch.no_grad():
            return self.forward_t(U, Y).cpu().numpy()

    @property
    def trunk(self) -> str:
        return self.spec.get("trunk", "temps")
