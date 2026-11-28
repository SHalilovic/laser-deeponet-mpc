#!/usr/bin/env python3
"""Quick check of the machine setup (under a minute): software, legacy files,
exact replay of a published trajectory on the CPU, CPU vs GPU agreement, GPU speed."""
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

from lmpc.solver import FVHeatSolver, SolverConfig, make_path        # noqa: E402
from lmpc.solver.paths import legacy_dir                             # noqa: E402

ok = True


def report(name, passed, info=""):
    global ok
    ok &= bool(passed)
    print(f"[{'OK ' if passed else 'FAIL'}] {name} {info}")


print(f"python {platform.python_version()}, torch {torch.__version__}, numpy {np.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}"
      + (f", {torch.cuda.device_count()} GPU(s): {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}"
         if torch.cuda.is_available() else ""))
L = legacy_dir()
print(f"legacy folder: {L}")
needed = ["get_default_config.py", "material_properties.py", "get_laser_path_functions.py",
          "horizontal_scan_position.py", "vertical_scan_position.py", "diagonal_scan_position.py",
          "spiral_scan_position.py", "generate_zigzag_path_with_linespace.py",
          "generate_archimedean_spiral_path.py", "fd_stepper_3D.py"]
csvs = [f"results for the paper/timeseries_corneraug_{p}ScanPath_tight13.csv" for p in ("Vertical", "Diagonal", "Spiral")]
missing = [f for f in needed + csvs if not (L / f).exists()]
report("legacy files present", not missing, f"missing: {missing}" if missing else "")

PATH = {"kind": "legacy", "type": "VerticalScanPath",
        "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2, "x_center": 0.0, "y_center": 0.0}}
if not missing:
    data = np.genfromtxt(L / csvs[0], delimiter=",", names=True)
    s = FVHeatSolver(SolverConfig.legacy())
    s.set_paths([make_path(PATH, 1.25e-4)], 20)
    out = s.run(data["power_W"][None, :20], store_frames=False)
    err = float(np.max(np.abs(out["tmax"][0] - data["tmax_fdm_K"][:20])))
    report("legacy mode replays the published vertical run (20 steps)", err < 1e-6, f"max diff {err:.1e} K")

if torch.cuda.is_available():
    P = np.random.default_rng(0).uniform(0, 20, (1, 5))
    res = {}
    for dev in ("cpu", "cuda"):
        s = FVHeatSolver(SolverConfig.candidate(), device=dev)
        s.set_paths([make_path(PATH, 1.25e-4)], 5)
        res[dev] = s.run(P, store_frames=False)["tmax"]
    err = float(np.max(np.abs(res["cpu"] - res["cuda"])))
    report("candidate solver: CPU = GPU (5 steps)", err < 1e-10, f"max diff {err:.1e} K")
    s = FVHeatSolver(SolverConfig.candidate(), batch=8, device="cuda")
    s.set_paths([make_path(PATH, 1.25e-4)] * 8, 13)
    for _ in range(3):
        s.step(np.full(8, 15.0))
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        s.step(np.full(8, 15.0))
    torch.cuda.synchronize()
    ms = 100 * (time.time() - t0)
    print(f"       GPU speed (candidate grid, batch 8): {ms:.1f} ms per control step, "
          f"{0.4 * ms / 8:.1f} s per 400-step run")
else:
    report("CUDA available", False, "(GPU checks skipped)")

# packages of the pipeline (gates G3-G10)
try:
    import casadi as ca
    x = ca.MX.sym("x")
    sol = ca.nlpsol("s", "ipopt", {"x": x, "f": (x - 1) ** 2}, {"ipopt.print_level": 0, "print_time": 0})(x0=0)
    report("casadi + IPOPT", abs(float(sol["x"]) - 1) < 1e-6, f"casadi {ca.__version__}")
except Exception as exc:                        # noqa: BLE001
    report("casadi + IPOPT", False, f"({exc!r}); pip install casadi")
for mod, need in (("matplotlib", False), ("onnxruntime", False), ("onnx", False)):
    try:
        __import__(mod)
        print(f"[OK ] {mod} (optional)")
    except Exception:
        print(f"[-- ] {mod} not installed (optional: " +
              ("figures" if mod == "matplotlib" else "ONNX latency of the policy, gate G9") + ")")

print("\nSETUP OK" if ok else "\nSETUP HAS PROBLEMS (see FAIL lines)")
sys.exit(0 if ok else 1)
