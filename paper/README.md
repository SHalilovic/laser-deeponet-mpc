# Figures and tables of the paper

All scripts read the merged tree of the Zenodo archives (default: the repository root, `--root` to change it) and
write PDF figures and json files with the numbers to `paper/output` (`--out`). `bash paper/make_all.sh` runs all of
them on a CPU. The file names are those of the figures in the manuscript source. Figure numbers refer to the revised
manuscript.

| Paper | Script | Inputs |
|---|---|---|
| Figs. 1, 3, 4, 7, 8, 9 | schematics drawn in TikZ in the manuscript source | – |
| Fig. 2 (material properties) | `fig02_material_properties.py` | `legacy/material_properties.py` |
| Fig. 5 (scan paths) | `fig05_scan_paths.py` (script of the submitted manuscript; the random polyline is drawn anew on every run) | `legacy/` path code |
| Fig. 6 (excitation classes) | `fig06_power_profiles.py` (script of the submitted manuscript; random profiles) | – |
| Table 1 (offline accuracy) | `numbers_table1.py` | `results/G4/offline_table1.json`, `results/O7M/offline.json` |
| Fig. 10 (offline validation) | `fig10_offline.py` | `results/G4/offline_traces.npz`, `runs/data_G3/S4/` |
| Table 2, single surrogates | `numbers_table2_single.py` | `runs/G6/T2__<model>_s<seed>__<path>.npz` |
| Table 2, ensembles and LSTM | `numbers_table2_ensembles.py` | `runs/O2T/`, `runs/O6T/`, `runs/O8AT/`, `runs/O8BT/` |
| Table 2 and Table 3, learned controllers | `numbers_learned_controllers.py` | `runs/O5E/`, `runs/O8AE/`, `runs/O8BE/` |
| Figs. 11, 12, 13, 15 (closed loop, seed 0) | `fig11_15_closedloop.py` | `runs/G6/`, `results/G5/delta.json` |
| Fig. 14 (corner-augmented surrogate) | `fig14_corneraug.py` | `runs/G6/` |
| Table 3, single surrogates | `numbers_table3_single.py` | `results/G7/family.csv`, `results/O6S/family.csv` |
| Table 3, ensembles and LSTM | `numbers_table3_ensembles.py` | `results/O2S/`, `results/O6S/`, `results/O8S/family.csv` |
| Fig. 16 (family of unseen geometries) | `fig16_family_paths.py` | `runs/O6V/F__<geometry>__cornerdelta_s1.npz` |
| Fig. 17 (ensemble MPC) | `fig17_ensembles.py` | `runs/O2T/`, `runs/O8BT/` |
| Sec. 5.7 and Fig. 18 (MPC with the FDM as predictor) | `numbers_fdm_mpc.py`, `fig18_cost_time.py` | `runs/G8/`, `runs/G6/`, `runs/O2T/`, `runs/O8BT/`, `runs/O8BE/` |
| Sec. 5.8 (computational performance) | – | `results/G10/timing.json`, `results/O5P/latency.json`, `results/O7AP/latency.json`, `results/O7BP/latency.json`, solve times in `metrics.timing` of `results/<gate>/runs/*.json` |
| Fig. A.19 (convergence of the reference model) | `figA19_convergence.py` | `runs/convergence_G2/`, `results/convergence_G2/pairs.csv` |
| Fig. B.20 (offline ablations) | `figB20_ablation.py` | `results/G4/offline_ablation.json` |
| Table B.4 (closed-loop ablations, SS-AR) | `numbers_tableB4_ablation.py` | `results/G6/table3.csv`, `results/G6/table2.csv` |
| Fig. B.21 (SS-AR in the closed loop) | `figB21_ssar.py` | `runs/G6/T3__ssar_s0__Diagonal.npz` |

All statistics count the settled steps k ≥ 10, and standard deviations over seeds are sample standard deviations.
The stage summaries `results/<stage>S/` (e.g. `results/O8S/table2.csv`) contain the same rows next to further
metrics.
