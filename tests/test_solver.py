"""Verification tests V0-V5 for the Revision 1 solver.

Run on the GPU machine with   pytest -q tests            (CPU)
                              pytest -q tests --device cuda
V2 needs the published time series in legacy/results for the paper/.
"""
import contextlib
import io
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from lmpc.solver import FVHeatSolver, SolverConfig, UnstableConfigError, make_grid, make_path
from lmpc.solver import materials as M
from lmpc.solver.grid import fe_stable_dt, graded_cells_from_top
from lmpc.solver.paths import _legacy, legacy_dir

from mms import MMS

VERT = {"kind": "legacy", "type": "VerticalScanPath",
        "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2,
                   "x_center": 0.0, "y_center": 0.0}}
DIAG = dict(VERT, type="DiagonalScanPath")
PUBLISHED = legacy_dir() / "results for the paper"


def _have_legacy(module):
    return (legacy_dir() / f"{module}.py").exists()


# ---------------------------------------------------------------- V0 materials
@pytest.mark.skipif(not _have_legacy("material_properties"), reason="legacy code not found")
def test_V0_materials_match_legacy():
    mp = _legacy("material_properties")
    T = np.linspace(4.0, 2500.0, 50001)
    Tt = torch.as_tensor(T)
    ref_k = mp.k_304steel_vec(np.clip(T, 1.0, 887.0))
    ref_r = mp.rho_304steel_vec(np.clip(T, 4.0, 1700.0))
    ref_c = mp.C_304steel_vec(np.clip(T, 4.0, 1311.0))
    assert np.allclose(M.k_304(Tt).numpy(), ref_k, rtol=1e-13, atol=0)
    assert np.allclose(M.rho_304(Tt).numpy(), ref_r, rtol=1e-13, atol=0)
    assert np.allclose(M.cp_304(Tt).numpy(), ref_c, rtol=1e-13, atol=0)


def test_V0_dk_matches_finite_difference():
    T = torch.linspace(300.0, 880.0, 2000)
    eps = 1e-4
    fd = (M.k_304(T + eps) - M.k_304(T - eps)) / (2 * eps)
    assert torch.allclose(M.dk_304(T), fd, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------- grid
def test_grid_graded_and_nested():
    cells = graded_cells_from_top(2e-3, 25e-6, 1.15)
    assert abs(cells.sum() - 2e-3) < 1e-15
    assert abs(cells[0] - 25e-6) < 1e-12
    assert np.all(cells[1:] / cells[:-1] <= 1.15 + 1e-12)
    g1 = make_grid(SolverConfig.candidate())
    g2 = make_grid(SolverConfig.candidate(z_refine=2, xy_refine=2))
    assert np.allclose(g2.z[::2], g1.z, rtol=0, atol=1e-15)       # nested in z
    assert np.allclose(g2.x[::2], g1.x, rtol=0, atol=1e-15)       # nested in x
    assert g2.pixel_stride == 2 and np.allclose(g2.x[::2], np.linspace(-7.5e-3, 7.5e-3, 151))


def test_stability_bound_and_guard():
    cfg = SolverConfig.legacy(material="constant", k_const=20.0, rho_const=8000.0, cp_const=500.0)
    s = FVHeatSolver(cfg)
    alpha = 20.0 / (8000.0 * 500.0)
    assert math.isclose(s.dt_fe_max, (100e-6) ** 2 / (6 * alpha), rel_tol=1e-12)
    with pytest.raises(UnstableConfigError):
        FVHeatSolver(SolverConfig.candidate(substeps=1))


# ---------------------------------------------------------------- V1 continuity
def test_V1a_forms_agree_for_constant_properties(device):
    kw = dict(material="constant", z_mode="uniform", dz=100e-6, integrator="euler", substeps=2)
    a = FVHeatSolver(SolverConfig.candidate(form="conservative", **kw), batch=2, device=device)
    b = FVHeatSolver(SolverConfig.candidate(form="alpha_lap", **kw), batch=2, device=device)
    paths = [make_path({"kind": "linear", "start": [-3e-3, 0.0]}, 1.25e-4),
             make_path({"kind": "linear", "start": [0.0, -2e-3], "angle": 1.0}, 1.25e-4)]
    for s in (a, b):
        s.set_paths(paths, 40)
    P = np.random.default_rng(1).uniform(0, 20, (2, 40))
    ra, rb = a.run(P, store_frames=False), b.run(P, store_frames=False)
    assert np.max(np.abs(ra["tmax"] - rb["tmax"])) < 1e-9
    assert (a.T - b.T).abs().max().item() < 1e-9


@pytest.mark.skipif(not _have_legacy("fd_stepper_3D"), reason="legacy stepper not found")
def test_V1b_legacy_mode_equals_revision0_stepper():
    fds, glp = _legacy("fd_stepper_3D"), _legacy("get_laser_path_functions")
    cfg_old = _legacy("get_default_config").get_default_config()
    cfg_old.dt, cfg_old.sigma = 1.25e-4, 100e-6
    cfg_old.laser_path.type = "VerticalScanPath"
    for k, v in dict(VERT["params"], dt_path=1.25e-4).items():
        setattr(cfg_old.laser_path.params, k, v)
    with contextlib.redirect_stdout(io.StringIO()):
        old = fds.FDStepper(cfg_old, glp.get_laser_path_functions)
    new = FVHeatSolver(SolverConfig.legacy())
    new.set_paths([make_path(VERT, 1.25e-4)], 60)
    P = np.random.default_rng(0).uniform(0, 20, 60)
    for k in range(60):
        _, tm_old = old.step(P[k])
        new.step([P[k]])
        assert abs(new.tmax()[0].item() - tm_old) < 1e-9
    assert np.abs(new.T[0].cpu().numpy() - old.T).max() < 1e-9


# ---------------------------------------------------------------- V2 published replay
@pytest.mark.parametrize("name,spec", [("corneraug_VerticalScanPath_tight13", VERT),
                                       ("corneraug_DiagonalScanPath_tight13", DIAG)])
def test_V2_legacy_mode_reproduces_published_trajectories(name, spec, device):
    f = PUBLISHED / f"timeseries_{name}.csv"
    if not f.exists():
        pytest.skip(f"{f} not found")
    data = np.genfromtxt(f, delimiter=",", names=True)
    s = FVHeatSolver(SolverConfig.legacy(), device=device)
    s.set_paths([make_path(spec, 1.25e-4)], len(data))
    out = s.run(data["power_W"][None, :], store_frames=False)
    assert np.max(np.abs(out["tmax"][0] - data["tmax_fdm_K"])) < 1e-6


# ---------------------------------------------------------------- V3 manufactured solution
def _mms_cfg(**kw):
    base = dict(Lx=1.2e-3, Ly=0.8e-3, Lz=0.4e-3, h_xy=0.2e-3, pixel_h=0.2e-3,
                z_mode="graded", dz_top=50e-6, z_growth_max=1.3, form="conservative",
                material="ss304", T0=400.0)
    base.update(kw)
    return SolverConfig(**base)


@pytest.mark.parametrize("z_mode", ["graded", "uniform"])
def test_V3_spatial_order(z_mode, device):
    # dt is 8x below the stability limit so that the time error is negligible;
    # at the stability limit the RK2 time error is of the same size as the
    # spatial error on these coarse grids and masks the spatial order.
    errs = []
    for r in (1, 2, 4):
        s = FVHeatSolver(_mms_cfg(integrator="rk2", z_mode=z_mode, dz=50e-6,
                                  xy_refine=r, z_refine=r), device=device)
        mms = MMS(s)
        n0 = math.ceil(mms.t_end / (0.9 * s.dt_fe_max))
        errs.append(mms.solve(8 * n0)[0])
    p = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert p[1] > 1.9, (errs, p)


@pytest.mark.parametrize("integrator,order", [("euler", 1.0), ("rk2", 2.0)])
def test_V3_temporal_order(integrator, order, device):
    s = FVHeatSolver(_mms_cfg(integrator=integrator), device=device)
    mms = MMS(s)
    n0 = math.ceil(mms.t_end / (0.9 * s.dt_fe_max))
    sols = [mms.solve(n0 * f)[1][0] for f in (1, 2, 4)]
    d1, d2 = (sols[0] - sols[1]).abs().max().item(), (sols[1] - sols[2]).abs().max().item()
    p = math.log2(d1 / d2)
    assert abs(p - order) < 0.25, (d1, d2, p)


# ---------------------------------------------------------------- V4 energy balance
def test_V4_discrete_energy_balance(device):
    s = FVHeatSolver(SolverConfig.candidate(), batch=2, device=device)
    s.set_paths([make_path(VERT, 1.25e-4), make_path(DIAG, 1.25e-4)], 30)
    s.run(np.full((2, 30), 15.0), store_frames=False)
    q = s.laser_flux(torch.tensor([15.0, 12.0], device=s.device, dtype=s.dtype),
                     s._xc[:, 29, 0, 0], s._yc[:, 29, 0, 0])
    lhs, rhs = s.energy_balance(s.T, q)
    rel = ((lhs - rhs).abs() / rhs.abs()).max().item()
    assert rel < 1e-10, rel


# ---------------------------------------------------------------- V5 CPU vs GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_V5_cpu_equals_gpu():
    res = []
    for dev in ("cpu", "cuda"):
        s = FVHeatSolver(SolverConfig.candidate(), device=dev)
        s.set_paths([make_path(DIAG, 1.25e-4)], 40)
        res.append(s.run(np.random.default_rng(3).uniform(0, 20, (1, 40)), store_frames=False)["tmax"])
    assert np.max(np.abs(res[0] - res[1])) < 1e-10


def test_V4b_revision0_form_is_not_conservative(device):
    """Documents E16: the alpha*lap(T) form of Revision 0 does not conserve energy
    when k depends on T (the balance is evaluated with the conservative fluxes)."""
    cfg_c = SolverConfig.candidate()
    s_new = FVHeatSolver(cfg_c, device=device)
    s_old = FVHeatSolver(SolverConfig.candidate(form="alpha_lap"), device=device)
    s_old.set_paths([make_path(VERT, 1.25e-4)], 30)
    s_old.run(np.full((1, 30), 15.0), store_frames=False)
    q = s_old.laser_flux(torch.tensor([15.0], device=s_old.device, dtype=s_old.dtype),
                         s_old._xc[:, 29, 0, 0], s_old._yc[:, 29, 0, 0])
    k, C = s_old.mat.props(s_old.T)
    lhs = (C * s_old.rhs(s_old.T, q) * s_old.vol)[..., 1:].sum()
    _, rhs = s_new.energy_balance(s_old.T, q)
    assert abs(lhs.item() - rhs.item()) / abs(rhs.item()) > 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_V5c_compiled_rhs_equals_eager():
    res = []
    for comp in (False, True):
        s = FVHeatSolver(SolverConfig.candidate(), device="cuda", compile_rhs=comp)
        s.set_paths([make_path(VERT, 1.25e-4)], 20)
        res.append(s.run(np.full((1, 20), 15.0), store_frames=False)["tmax"])
    assert np.max(np.abs(res[0] - res[1])) < 1e-9


def test_V1c_batching_does_not_change_results(device):
    """Runs advanced together in one batch equal the same runs advanced alone."""
    cfg = SolverConfig.candidate()
    P = np.random.default_rng(5).uniform(0, 20, (2, 8))
    paths = [make_path(VERT, 1.25e-4), make_path(DIAG, 1.25e-4)]
    sb = FVHeatSolver(cfg, batch=2, device=device)
    sb.set_paths(paths, 8)
    both = sb.run(P, store_frames=False)["tmax"]
    for b in range(2):
        s1 = FVHeatSolver(cfg, batch=1, device=device)
        s1.set_paths([paths[b]], 8)
        one = s1.run(P[b:b + 1], store_frames=False)["tmax"][0]
        assert np.max(np.abs(one - both[b])) < 1e-10
