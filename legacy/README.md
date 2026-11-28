# Revision 0 (submitted manuscript)

Files of the code of the submitted manuscript, used read-only by the revised code and its tests:

- the scan-path functions (`get_laser_path_functions.py` and the `*_scan_position.py` and path generators), which
  define the vertical, horizontal, spiral and diagonal paths of all data sets and experiments;
- the 304 stainless-steel correlations (`material_properties.py`) and the finite-difference stepper of the submitted
  manuscript (`fd_stepper_3D.py`, `get_default_config.py`), which `SolverConfig.legacy()` reproduces exactly;
- two trained MS-DeepONet models of the submitted manuscript (`models/`) and the closed-loop time series published
  with it (`results for the paper/`), against which the tests check the ported data generation, windows and MPC;
- the power sequences and paths of four runs of the corner-rich data of the submitted manuscript
  (`reference/rev0_corner_sims.npz`), which the port of the data generator must reproduce.
