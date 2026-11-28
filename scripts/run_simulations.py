#!/usr/bin/env python3
"""Run a list of FDM simulations with the Revision 1 solver (batched, sharded).

Several copies can run at once (e.g. one per tmux session, see launch_tmux.sh):
each copy processes the jobs with index % nshards == shard. Finished runs are
skipped on restart; outputs are written atomically.

Jobs file (JSON):
{
  "name": "convergence_G2",
  "solver_configs": {"fine": {<SolverConfig fields>}, ...},
  "jobs": [
    {"id": "vert_cl__fine", "solver": "fine",
     "path":  {"kind": "legacy", "type": "VerticalScanPath", "params": {...}},
     "power": {"csv": "legacy:results for the paper/timeseries_x.csv", "column": "power_W"},
     "n_steps": 320, "store_frames": false, "out": "vert_cl__fine.npz"}
  ]
}
power: {"values": [...]}, {"constant": P, "n": N}, {"npy": file}, {"csv": file, "column": c},
       {"piecewise": {"seed": s, "n": N, "hold_min": 5, "hold_max": 40, "p_min": 0, "p_max": 20}}
File names starting with "legacy:" are resolved in the legacy folder ("Python version").

Example:
  python scripts/run_simulations.py --jobs jobs/convergence_G2.json --device cuda --batch 8 \
         --shard 0 --nshards 4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmpc.solver import FVHeatSolver, SolverConfig, make_path          # noqa: E402
from lmpc.solver.io import code_hash, environment, job_hash, load_meta, save_run  # noqa: E402
from lmpc.solver.paths import legacy_dir                               # noqa: E402


BYTES_FACTOR = 48   # peak number of full-grid temporaries per run (conservative estimate)


def resolve(p: str, base: Path) -> Path:
    if p.startswith("legacy:"):
        return legacy_dir() / p[len("legacy:"):]
    q = Path(p)
    return q if q.is_absolute() else base / q


def piecewise_power(seed, n, hold_min=5, hold_max=40, p_min=0.0, p_max=20.0):
    """Seeded piecewise-constant excitation (levels U(p_min, p_max), random holds)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    k = 0
    while k < n:
        hold = int(rng.integers(hold_min, hold_max + 1))
        out[k:k + hold] = rng.uniform(p_min, p_max)
        k += hold
    return out


def load_power(spec: dict, base: Path) -> np.ndarray:
    if "values" in spec:
        return np.asarray(spec["values"], dtype=float)
    if "constant" in spec:
        return np.full(int(spec["n"]), float(spec["constant"]))
    if "npy" in spec:
        return np.load(resolve(spec["npy"], base)).astype(float).ravel()
    if "csv" in spec:
        data = np.genfromtxt(resolve(spec["csv"], base), delimiter=",", names=True)
        return np.asarray(data[spec.get("column", "power_W")], dtype=float)
    if "piecewise" in spec:
        return piecewise_power(**spec["piecewise"])
    raise ValueError(f"unknown power spec {spec}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output root (default: <jobs dir>/../runs/<jobs name>)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=8, help="max runs advanced together on one device")
    ap.add_argument("--mem-gb", type=float, default=20.0,
                    help="device-memory budget per process; caps the batch for large grids")
    ap.add_argument("--compile", action="store_true", help="torch.compile the right-hand side (GPU)")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    ap.add_argument("--no-compress", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="recompute even if a valid output exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    spec = json.loads(args.jobs.read_text())
    base = args.jobs.resolve().parent
    out_root = args.out_dir or (base.parent / "runs" / spec.get("name", args.jobs.stem))
    configs = {k: SolverConfig.from_dict(v) for k, v in spec["solver_configs"].items()}
    jobs = spec["jobs"]
    ids = [j["id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("job ids must be unique")
    mine = [j for i, j in enumerate(jobs) if i % args.nshards == args.shard]
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    todo, skipped = [], 0
    for j in mine:
        out = out_root / j.get("out", f"{j['id']}.npz")
        h = job_hash(dict(j, dtype=args.dtype), configs[j["solver"]].to_dict())
        if out.exists() and not args.overwrite:
            if load_meta(out).get("job_hash") == h:
                skipped += 1
                continue
            raise RuntimeError(f"{out} exists with a different job hash (stale?); use --overwrite")
        todo.append((j, out, h))
    print(f"[shard {args.shard}/{args.nshards}] {len(mine)} jobs, {skipped} done, {len(todo)} to run, "
          f"device {args.device}, dtype {args.dtype}, code {code_hash()}", flush=True)
    if args.dry_run or not todo:
        return 0

    groups = defaultdict(list)
    for j, out, h in todo:
        power = load_power(j["power"], base)
        n = int(j.get("n_steps", len(power)))
        if len(power) < n:
            raise ValueError(f"{j['id']}: power has {len(power)} values < n_steps {n}")
        groups[(j["solver"], n)].append((j, out, h, power[:n]))

    env = environment()
    n_fail = 0
    for (skey, n), items in groups.items():
        cfg = configs[skey]
        from lmpc.solver import make_grid
        per_run = make_grid(cfg).n_nodes * (8 if dtype == torch.float64 else 4) * BYTES_FACTOR
        bmax = max(1, min(args.batch, int(args.mem_gb * 1e9 // per_run)))
        for b0 in range(0, len(items), bmax):
            chunk = items[b0:b0 + bmax]
            t0, started = time.time(), dt.datetime.now(dt.timezone.utc).isoformat()
            try:
                s = FVHeatSolver(cfg, batch=len(chunk), device=args.device, dtype=dtype,
                                 compile_rhs=args.compile)
                s.set_paths([make_path(j["path"], cfg.dt_control, cfg.sigma) for j, *_ in chunk], n)
                store = any(j.get("store_frames", True) for j, *_ in chunk)
                res = s.run(np.stack([p for *_, p in chunk]), store_frames=store)
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                wall = time.time() - t0
                for b, (j, out, h, p) in enumerate(chunk):
                    meta = dict(job=j, job_hash=h, solver=s.describe(), code_hash=code_hash(),
                                compiled=args.compile,
                                environment=env, started_utc=started, wall_s_batch=wall,
                                batch_size=len(chunk), shard=[args.shard, args.nshards])
                    arrays = dict(tmax=res["tmax"][b], power=p, positions=res["positions"][b],
                                  x_pix=s.grid.x[::s.grid.pixel_stride], y_pix=s.grid.y[::s.grid.pixel_stride])
                    if j.get("store_frames", True):
                        arrays["frames"] = res["frames"][b]
                    save_run(out, meta, compress=not args.no_compress, **arrays)
                print(f"  [{skey}] {len(chunk)} runs x {n} steps: {wall:.1f} s "
                      f"({1e3 * wall / n:.1f} ms per step for the batch, m={s.m})", flush=True)
            except Exception as exc:                      # keep the other batches going
                n_fail += len(chunk)
                for j, out, *_ in chunk:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.with_suffix(".failed.json").write_text(json.dumps(
                        dict(job=j, error=repr(exc), trace=traceback.format_exc()), indent=1))
                print(f"  [{skey}] batch FAILED: {exc!r}", flush=True)
    print(f"[shard {args.shard}] finished, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
