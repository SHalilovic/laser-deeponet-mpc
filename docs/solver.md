# Reference model (finite volumes, PyTorch, GPU)

The reference model `lmpc/solver` is the plant of all closed-loop runs and generates the training data.
The legacy path code in `legacy/` (Revision 0) is imported read-only, and the scan paths are therefore those of the submitted manuscript.

## What it solves

    rho(T) cp(T) dT/dt = div( k(T) grad T )      on [-7.5, 7.5] x [-5, 5] x [0, 2] mm
    k dT/dz = q(x, y, t)    at z = Lz  (laser flux into the plate)
    dT/dn = 0               on the side faces
    T = T0 = 293.15 K       at z = 0 and at t = 0
    q = P / (2 pi sigma^2) exp(-|x - x_c(t)|^2 / (2 sigma^2)),  sigma = 100 um

- 304 stainless-steel correlations and clamps, copied from the legacy code.
- Vertex-centered finite volumes on a tensor grid:
  - uniform spacing in plane;
  - in depth, uniform or graded (finest at the top surface, geometric growth);
  - nested refinement in every direction.
- Explicit time integration with `m` sub-steps per control interval of 1.25e-4 s:
  - forward Euler or SSP-RK2;
  - zero-order hold of the power over each control interval;
  - the source moves continuously (its position is evaluated at the stage times).
- The measurement is `T_max`, the maximum over the 100 µm camera pixels. It is defined the same way whatever the solver grid.
- `form="alpha_lap"` with `SolverConfig.legacy()` reproduces the submitted solver exactly (test V2). That solver computes `rho cp dT/dt = k lap(T)`.

## Files

| File | Content |
|---|---|
| `lmpc/solver/config.py` | `SolverConfig` (all options; `legacy()`, `candidate()`) |
| `lmpc/solver/grid.py` | grid, graded depth cells, stability bound |
| `lmpc/solver/materials.py` | 304 properties (torch), dk/dT |
| `lmpc/solver/fv_solver.py` | `FVHeatSolver` (batched, CPU/GPU, float64) |
| `lmpc/solver/paths.py` | laser paths (legacy path functions, polylines) |
| `lmpc/solver/io.py` | provenance, cache keys, atomic `.npz` output |
| `tests/test_solver.py`, `tests/mms.py` | verification tests V0–V5 |
| `scripts/run_simulations.py` | sharded, resumable batch runner |
| `scripts/launch_tmux.sh`, `scripts/launch_bg.sh` | start N shards in tmux sessions or as background processes |
| `scripts/status.py` | progress of a jobs file |
| `scripts/make_jobs_convergence.py` | jobs for gate G2 (convergence study, physics checks) |
| `scripts/analyze_convergence.py` | differences, observed order, GCI, production rule, figures |
| `scripts/benchmark_solver.py` | time per control step vs grid and batch size |
| `configs/solver_legacy.json`, `configs/solver_candidate.json` | the two reference configurations |
| `legacy/` | unchanged copies of the legacy path code and the three published time series |
| `run/stage.sh G1`, `run/stage.sh G2`, `scripts/check_setup.py` | one-command wrappers (see `README.md`) |

## 1. Verification (gate G1)

    pytest -q tests                    # CPU, about 1.5 min
    pytest -q tests --device cuda      # same tests on the GPU, plus V5 (CPU = GPU) and V5c (compile)

| Test | Checks |
|---|---|
| V0 | torch properties equal the legacy NumPy correlations (rtol 1e-13); dk/dT |
| V1a | conservative and legacy forms agree for constant properties |
| V1b | legacy mode equals the Revision 0 NumPy stepper step by step (< 1e-9 K) |
| V1c | running runs together in a batch does not change any run |
| V2 | legacy mode reproduces the published closed-loop FDM trajectories (< 1e-6 K) |
| V3 | manufactured solution with k(T): spatial order about 2 (graded and uniform), temporal order 1 (Euler) and 2 (RK2) |
| V4 | discrete energy balance of the conservative form to round-off; V4b shows that the Revision 0 form does not conserve energy |
| V5 | CPU and GPU give the same result (< 1e-10 K); V5c compiled = eager |

## 2. Speed

    python scripts/benchmark_solver.py --device cuda --batches 1 8 32
    python scripts/benchmark_solver.py --device cuda --batches 1 8 32 --compile   # optional kernel fusion

The output shows ms per control step for the batch and per run. Use it to choose `--batch`
and the number of parallel processes. Batching fills the GPU, and several processes overlap
the Python overhead and the copies. Use `--compile` only if V5c passes on your machine.

## 3. Convergence study (gate G2)

    bash run/stage.sh G2                              # jobs, 4 + 2 processes on GPU 0, analysis -> results/convergence_G2/
    python scripts/status.py --jobs jobs/convergence_G2.json      # progress, from another terminal

- 65 runs:
  - depth: top cell 50, 25, 12.5, 6.25 µm;
  - in plane: 100, 50, 25 µm;
  - time: 1, 2, 4, 8 × the stability limit;
  - the Revision 0 form, harmonic face conductivity, the legacy scheme, and a fine reference.
- Each on 5 power signals: the three published closed-loop sequences, a seeded piecewise excitation and constant 15 W.
- The largest grids (25 µm in plane, 13.7 M nodes) need about 5 GB per run in float64. The runner caps the batch to `--mem-gb` (default 20 GB per process), so lower it when several sessions share one GPU.
- `results/convergence_G2/summary.json` contains the production choice under the pre-registered rule: the change to the next finer level is ≤ 2 K RMS and ≤ 5 K maximum over the settled steps for every signal.

## Running many simulations (data generation, later gates)

A jobs file lists runs (path, power, solver configuration, output name).

`bash scripts/launch_tmux.sh JOBS N GPUS BATCH` starts `N` sessions:
- Session `k` runs the jobs with index `k mod N`.
- Each session advances up to `BATCH` runs at once on its GPU.
- `GPUS` is a comma list (e.g. `0,1`); sessions are spread over the GPUs round-robin.

Restart behavior:
- Finished outputs are skipped on restart.
- An output whose cache key (job, solver configuration, solver code hash, dtype) no longer matches stops the runner instead of being reused silently.
- Failed batches leave a `.failed.json` next to the intended output and are retried on the next start.

Per-run output `.npz`:

| Array | Content |
|---|---|
| `tmax` | (N,) peak temperature at the camera pixels |
| `power` | (N,) applied power |
| `positions` | (N, 2) laser position at the end of each interval |
| `frames` | (N, 151, 101) float32 surface temperatures at the pixels, if stored |
| `x_pix`, `y_pix` | pixel coordinates |
| `meta` | JSON: job, cache key, solver description, code hash, environment, wall time |
