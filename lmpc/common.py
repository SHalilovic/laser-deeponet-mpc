"""Shared helpers: provenance, seeding, atomic JSON output, paths."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent


def ref_dir(name: str) -> Path:
    """Folder with the results of an earlier stage (name: v3, o2, o5, o6 or o7).

    Each stage was first run in a folder of its own, with the earlier stages linked as ref_<name>. In the
    merged tree of the data archive all stages share one folder, and ref_dir falls back to ROOT."""
    p = ROOT / f"ref_{name}"
    return p if p.exists() else ROOT


def pipeline_hash() -> str:
    """sha256 over all package sources (lmpc/**/*.py)."""
    h = hashlib.sha256()
    for p in sorted(PKG.rglob("*.py")):
        h.update(str(p.relative_to(PKG)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def environment() -> dict:
    from .solver.io import environment as env
    out = env()
    for mod in ("casadi", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    out["cpu_count"] = os.cpu_count()
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                out["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return out


def provenance(**extra) -> dict:
    from .solver.io import code_hash
    return dict(pipeline_hash=pipeline_hash(), solver_code_hash=code_hash(),
                utc=_dt.datetime.now(_dt.timezone.utc).isoformat(), environment=environment(), **extra)


def set_seed(seed: int, deterministic: bool = True) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(path, obj, indent: int = 1) -> None:
    """Atomic JSON write (numpy types allowed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=indent, default=_default)
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def shard(items, shard_idx: int, nshards: int):
    return [x for i, x in enumerate(items) if i % nshards == shard_idx]
