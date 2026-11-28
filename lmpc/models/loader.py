"""Load any trained surrogate by folder name (option O7): TiDE folders (meta kind 'tide') as TiDEHist,
every other model as Surrogate (lmpc/models/store.py)."""
from __future__ import annotations

import json
from pathlib import Path

from .registry import model_dir


def load_surrogate(name, device: str = "cpu"):
    folder = Path(name) if Path(str(name)).is_dir() else model_dir(str(name))
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("kind") == "tide":
        from .tide import TiDEHist
        return TiDEHist(folder, device=device)
    from .store import Surrogate
    return Surrogate(folder, device=device)
