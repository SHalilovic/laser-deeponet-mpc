# Deep-learning-based MPC for laser thermal processing

Code of the paper

> S. Halilovic, Y. Zhang, D. M. Tartakovsky. *Model predictive control for laser thermal processing: operator
> learning, closed-loop validation, and out-of-distribution analysis.* Submitted to the Journal of Computational
> Physics.

A Gaussian laser moves along a prescribed scan path over a steel plate, and the controller sets the laser power
to keep the peak surface temperature inside a window of 760–800 K. The repository contains the GPU
finite-difference reference model, which also serves as the plant, the generation of the training data, the
multi-step DeepONet surrogates (MS-DeepONet and MSD-H) and the baselines (LSTM, TiDE, SS-AR), the MPC with the
surrogate embedded as a nonlinear program in CasADi/IPOPT, the closed-loop calibration of the constraint margins,
the learned real-time controller with its safety filter, and the scripts that produce the tables and figures of
the paper.

The training data, the trained models and the results of all computations, including the logs of every
closed-loop run, are archived on Zenodo (DOI [10.5281/zenodo.24638018](https://doi.org/10.5281/zenodo.24638018)).

## Contents

| Folder | Content |
|---|---|
| `lmpc/solver` | reference model: conservative finite volumes on a graded grid, SSP-RK2, moving Gaussian source, batched on the GPU ([docs/solver.md](docs/solver.md)) |
| `lmpc/data` | scan paths, excitation classes, data sets S1–S4, the geometry family, training windows |
| `lmpc/models` | MS-DeepONet, MSD-H (with past data), LSTM, TiDE, training protocol, model store |
| `lmpc/mpc` | CasADi export of the surrogates, MPC, plant, closed-loop runner, margin calibration, FDM-based MPC |
| `lmpc/policy` | learned controller (trained through the frozen surrogate with the MPC cost) and safety filter |
| `lmpc/eval` | offline and closed-loop metrics |
| `lmpc/options.py`, `lmpc/startup.py` | definitions of the stages O1–O8 (rules fixed before the runs) |
| `scripts/` | one script per step of the computation, stage drivers `gates.sh`, `opt_chain.sh`, `o5_chain.sh`, `o7_lane.sh`, `o8_lane.sh` |
| `run/stage.sh` | single entry point for all stages |
| `paper/` | scripts for the figures and the numbers of the tables ([paper/README.md](paper/README.md)) |
| `tests/` | verification of the solver (manufactured solutions, conservation, CPU = GPU) and of the pipeline |
| `legacy/` | code, two trained models and the closed-loop time series of the submitted manuscript (Revision 0), used by the tests |
| `configs/` | solver configurations (production, legacy, candidate) |

## Installation

Python 3.10 or newer. Install PyTorch for your CUDA version first, then the rest:

    pip install torch --index-url https://download.pytorch.org/whl/cu121     # example, see pytorch.org
    pip install -r requirements.txt

The results were computed with Python 3.12, PyTorch 2.7, NumPy 1.26, CasADi 3.8.2 and SciPy 1.15 on one NVIDIA RTX
6000 Ada GPU (48 GB) and an Intel Xeon Gold 6426Y. The figure and table scripts and the tests run on a CPU.

## Data, models and results

Download the three archives from the [Zenodo record](https://doi.org/10.5281/zenodo.24638018) and unpack them into
the repository root:

| Archive | Content | Unpacked into |
|---|---|---|
| `laser-deeponet-mpc_data.zip` | FDM simulations of the data sets S1–S4 (548 runs), their manifest, inputs of the stages O3–O5 | `data/`, `runs/data_G3/`, `data_o3/`, `data_o4/`, `data_o5/` |
| `laser-deeponet-mpc_models.zip` | trained surrogates of all stages (weights, normalization, metadata) and learned controllers | `models/`, `policies/` |
| `laser-deeponet-mpc_results.zip` | results of all stages: summaries, margins, manifests and the logs of every closed-loop run | `results/`, `runs/` |

Each archive contains a `SHA256SUMS_<archive>.txt`. The training windows (`data/windows/`) are not archived, since
`scripts/g3_build_windows.py` rebuilds them from the simulations.

## Reproducing the paper

**Figures and tables from the archived results** (CPU, a few minutes):

    bash paper/make_all.sh            # writes paper/output/*.pdf and the numbers of Tables 1-3 and B.4 as json

[paper/README.md](paper/README.md) lists the script and the input files of every figure and table.

**Rerunning the computations.** The work is split into stages. G1–G10 are the main pipeline, and O1–O8 are the
studies added in the revision. Each stage reads the outputs of the earlier ones and is restartable, since finished
simulations, trainings, calibration rounds and runs are skipped. To recompute a stage, remove its outputs
(`results/<gate>`, `runs/<gate>`) first, otherwise it only completes what is missing.

    bash run/stage.sh G1                       # setup check, solver tests on the GPU, benchmark
    bash run/stage.sh G2 G3 G4                 # convergence study, data, trainings
    bash run/stage.sh G5 G6 G7 G8 G10          # margins, closed loop, family, FDM-based MPC, timing
    bash run/stage.sh O2 O5 O6 O7 O8           # ensembles, learned controllers, baselines, past data, start-up margins

Settings are environment variables, e.g. `NCL=8 GPU=0 bash run/stage.sh G6` (see the header of `scripts/gates.sh`).
The run times below are those on the GPU named above.

| Stage | What it computes | Paper | Run time |
|---|---|---|---|
| G1 | setup check, verification tests on the GPU, solver benchmark | Sec. 2.2 | 10 min |
| G2 | convergence study (65 runs) and physics checks (13 runs) of the reference model | Sec. 2.2, App. A, Fig. A.19 | 30 min |
| G3 | data sets S1 (D_corner), S2 (D_base), S3 (calibration), S4 (offline test): 548 simulations, training windows | Sec. 3.3 | 2 h |
| G4 | 29 trainings: MS-DeepONet on D_base and D_corner (5 seeds each), activation selection, ablations, LSTM, SS-AR, offline evaluation on S4 | Sec. 3, 5.1, Table 1, Fig. 10, App. B | 70 min |
| G5 | CasADi export check, gradient fidelity, closed-loop calibration of the per-step margins on 8 calibration scans | Sec. 4.2 | 70 min |
| G6 | closed loop on the vertical, spiral and diagonal paths (5 seeds, with and without margins), horizon ablations, SS-AR, margin sweep, ReLU, exact Hessian | Sec. 5.2–5.4, Table 2, Figs. 11–15, Table B.4, Fig. B.21 | 20 min |
| G7 | family of 23 unseen geometries | Sec. 5.4, Table 3 | 10 min |
| G8 | MPC with the FDM as predictor | Sec. 5.7, Fig. 18 | 3.5 h |
| G9 | learned controller on single surrogates (preliminary, replaced by O5 and O7) | not reported | 3.5 h |
| G10 | timing of the surrogates, the FDM and the MPC solve | Sec. 5.8 | 5 min |
| O1 | offset-free MPC with an output-disturbance filter | response to the reviewers | 3.5 h |
| O2 | MPC with the ensemble of the five corner-augmented models | Sec. 5.5, Tables 2–3, Fig. 17 | 2.5 h |
| O3 | surrogates retrained with closed-loop data | response to the reviewers | 3.5 h |
| O4 | learned path-dependent margins | response to the reviewers | – |
| O5 | learned controller on the O2 ensemble, safety filter, decision latency | Sec. 4.3, 5.6, 5.8, Tables 2–3 | 3 h |
| O6 | LSTM in the closed-loop MPC, TiDE baseline offline | Sec. 5.1, 5.5, Tables 1–3 | 2 h |
| O7 | MSD-H and TiDE with past data: single and ensemble MPC, learned controllers, latency | Sec. 3.2, 5.1, 5.5, 5.6, 5.8, Tables 1–3 | 12.5 h |
| O8 | start-up margins for the steps with incomplete past data, calibrated in the closed loop | Sec. 4.2, 5.5, 5.6, Tables 2–3 | 2 h |

The rules of every stage (seeds, data, margins, stopping rules, evaluation) were fixed before its runs and are
documented in the docstrings of `lmpc/options.py`, `lmpc/startup.py`, `lmpc/mpc/calibrate.py` and the stage
scripts. Every result file carries its provenance (code hash, software versions, GPU), and each stage of O1–O8 ends
with a `results/<stage>S/manifest.json`.

## Tests

    python -m pytest -q tests                  # CPU, about 5 min
    python -m pytest -q tests --device cuda    # plus CPU = GPU and torch.compile checks

Some tests need the trained models (`models/main_corner_s*`) and are skipped without the model archive.

## Names used in the code

- *Revision 0* is the code of the submitted manuscript (in `legacy/`), *Revision 1* the revised version.
- `main_base_s*` and `main_corner_s*` are the MS-DeepONet trained on D_base and D_corner, `msdh_s*` the MSD-H,
  `tide_L10_s*` the TiDE with a look-back of 10 steps, `lstm_s*` and `ssar_s*` the baselines, `abl_*` the ablations.
- `ens` is the ensemble MPC of O2, `msdh_ens` and `tide_ens` those of O7/O8, `epol`, `hpol` and `tpol` the learned
  controllers on the O2, MSD-H and TiDE ensembles.
- `T2__*`, `F__*`, `CAL_*`, `PO__*` and `PF__*` are run logs on the Table 2 paths, the family, the calibration scans
  and of the learned controllers on both.

## License

The code is released under the MIT License ([LICENSE](LICENSE)). The data, models and results on Zenodo are released
under CC BY 4.0.

## Citation

See [CITATION.cff](CITATION.cff). Please cite the paper and the Zenodo record.
