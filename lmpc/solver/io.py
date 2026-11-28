"""Provenance and atomic output for simulation runs."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import torch

SOLVER_DIR = Path(__file__).resolve().parent


def code_hash() -> str:
    """sha256 over the solver package sources (part of every cache key)."""
    h = hashlib.sha256()
    for p in sorted(SOLVER_DIR.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def environment() -> dict:
    env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               platform=platform.platform(),
               cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env


def job_hash(job: dict, solver_cfg: dict) -> str:
    """Cache key: everything that changes the numbers (job, solver config, code)."""
    payload = json.dumps(dict(job={k: v for k, v in job.items() if k not in ("out",)},
                              solver=solver_cfg, code=code_hash()), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def save_run(path: Path, meta: dict, compress: bool = True, **arrays) -> None:
    """Write arrays + JSON metadata to an .npz atomically (tmp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp.npz")
    os.close(fd)
    try:
        (np.savez_compressed if compress else np.savez)(tmp, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return json.loads(str(d["meta"]))
