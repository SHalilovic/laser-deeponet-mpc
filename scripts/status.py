#!/usr/bin/env python3
"""Progress of a jobs file: done / failed / pending (and stale outputs)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.solver import SolverConfig                       # noqa: E402
from lmpc.solver.io import job_hash, load_meta             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True, type=Path)
ap.add_argument("--out-dir", type=Path, default=None)
ap.add_argument("--dtype", default="float64")
a = ap.parse_args()
spec = json.loads(a.jobs.read_text())
out_root = a.out_dir or (a.jobs.resolve().parent.parent / "runs" / spec.get("name", a.jobs.stem))
cfgs = {k: SolverConfig.from_dict(v).to_dict() for k, v in spec["solver_configs"].items()}
done = failed = stale = pending = 0
for j in spec["jobs"]:
    out = out_root / j.get("out", f"{j['id']}.npz")
    if out.exists():
        ok = load_meta(out).get("job_hash") == job_hash(dict(j, dtype=a.dtype), cfgs[j["solver"]])
        done += ok
        stale += not ok
    elif out.with_suffix(".failed.json").exists():
        failed += 1
    else:
        pending += 1
print(f"{spec.get('name')}: {done} done, {pending} pending, {failed} failed, {stale} stale "
      f"(of {len(spec['jobs'])}) in {out_root}")
