"""Tests of the Revision 1 pipeline (data, windows, models, CasADi export, MPC, policy, oracle).

P1  the S1 generator reproduces the Revision 0 D_corner power sequences and paths
P2  the window builder equals the Revision 0 prepare loop (random fields)
P3  paired S2: same power sequences, smooth paths 107/107/106
P4  CasADi export equals PyTorch (silu, gelu, tanh) to 1e-9 K, Jacobians to 1e-8
P5  new MPC + plant code with the Revision 0 model and scheme reproduces the published
    closed loop (vertical, delta = 13 K), first 40 steps
P6  training, saving and loading (MS-DeepONet, SS-AR, LSTM) on synthetic windows
P7  safety filter: filtered plans satisfy the bound whenever lambda = 0 does
P8  oracle: perfect-model one-step prediction on a small grid
P9  geometry family inside the training path area
P10 per-step margins in the MPC: a uniform list equals the scalar margin; each step meets its bound
P11 plan rollout in the closed loop: the trajectory is unchanged and the rollout of the
    applied step equals the plant step
P12 closed-loop calibration: conformal index, summary, calibration scans disjoint from the
    evaluation paths and continuous, margin specs
P13 safety filter with per-step bounds
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmpc.data.generators import DT, corner_rich_runs, paired_base_runs   # noqa: E402
from lmpc.data.windows import build_windows, stratified_run_split          # noqa: E402
from lmpc.solver import SolverConfig, make_path                            # noqa: E402

LEG = ROOT / "legacy"


def test_P1_generator_reproduces_revision0():
    ref = np.load(LEG / "reference" / "rev0_corner_sims.npz", allow_pickle=True)
    runs = corner_rich_runs(320, 12345)
    t = np.linspace(0, 400 * DT, 401)
    for sid in (1, 2, 4, 320):
        r = runs[sid - 1]
        assert str(ref[f"name_{sid}"]) == f"sim_{sid:04d}_{r['path_type']}_{r['profile']}.npz"
        assert np.array_equal(r["power_full"], ref[f"power_{sid}"])
        x, y = make_path(r["path"], DT)(t)
        assert np.abs(np.c_[x, y] - ref[f"path_{sid}"]).max() < 1e-15


def _legacy_prepare(p_series, path_series, surf, x_grid, y_grid, Nh=5, dt=1.25e-4):
    """Loop of Prepare_MSDeepONet_Dataset_LookAhead_Trunk_CornerRich.py (Revision 0)."""
    Nt = surf.shape[0]
    p_series, path_series = p_series[-Nt:], path_series[-Nt:]
    tmax = np.max(surf, axis=(1, 2))
    B, T, S = [], [], []
    for k in range(Nt - Nh):
        look = []
        for m in range(1, Nh + 1):
            tx, ty = path_series[k + m]
            look.append(surf[k][np.abs(x_grid - tx).argmin(), np.abs(y_grid - ty).argmin()])
        T.append(np.array([tmax[k]] + look))
        powers = p_series[k + 1:k + Nh + 1].reshape(-1, 1)
        cs, ce = path_series[k:k + Nh], path_series[k + 1:k + Nh + 1]
        B.append(np.hstack([powers, cs, (ce - cs) / dt]))
        S.append(tmax[k + 1:k + Nh + 1])
    return np.array(B), np.array(T), np.array(S)


def test_P2_windows_equal_revision0_loop():
    rng = np.random.default_rng(0)
    N = 60
    xg, yg = np.linspace(-7.5e-3, 7.5e-3, 151), np.linspace(-5e-3, 5e-3, 101)
    surf = rng.uniform(300, 900, size=(N, 151, 101))
    power = rng.uniform(0, 20, size=N + 1)
    path = np.column_stack([np.linspace(-3e-3, 3e-3, N + 1), 1e-3 * np.sin(np.linspace(0, 6, N + 1))])
    Bl, Tl, Sl = _legacy_prepare(power, path, surf, xg, yg)
    w = build_windows(power[1:], path[1:], surf, surf.reshape(N, -1).max(1), xg, yg, Nh=5)
    assert np.array_equal(w["U"], Bl) and np.array_equal(w["Y"], Tl) and np.array_equal(w["S"], Sl)


def test_P3_paired_base():
    s1 = corner_rich_runs(320, 12345)
    s2 = paired_base_runs(s1, 54321)
    from collections import Counter
    assert Counter(r["path_type"] for r in s2) == {"HorizontalScanPath": 107, "VerticalScanPath": 107,
                                                   "SpiralScanPath": 106}
    assert all(np.array_equal(a["power"], b["power"]) for a, b in zip(s1, s2))
    tr, va = stratified_run_split([(r["path_type"], r["profile"]) for r in s1], seed=0)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 320 and 60 <= len(va) <= 68


def _tiny_model(tmp, act, kind="msdeeponet", Nh=5):
    from lmpc.models.deeponet import build_model
    from lmpc.models.store import Surrogate, save_model
    torch.manual_seed(0)
    if kind == "msdeeponet":
        spec = dict(kind=kind, branch_dim=5 * Nh, trunk_dim=1 + Nh, p=16, horizon=Nh, width=32, activation=act,
                    trunk="temps")
    else:
        spec = dict(kind="ssar", branch_dim=5, trunk_dim=1, p=16, horizon=1, deploy_horizon=Nh, width=32,
                    activation=act, trunk="tmax")
    m = build_model(spec)
    bd, td, hd = (5 * Nh, 1 + Nh, Nh) if kind == "msdeeponet" else (5, 1, 1)
    norm = dict(u_mean=np.zeros(bd) + 1.0, u_std=np.ones(bd) * 2, y_mean=np.full(td, 700.0), y_std=np.full(td, 50.0),
                s_mean=np.full(hd, 700.0), s_std=np.full(hd, 50.0))
    save_model(tmp, m, spec, norm, dict(status="done"))
    return Surrogate(tmp)


@pytest.mark.parametrize("act", ["silu", "gelu", "tanh"])
def test_P4_casadi_export(tmp_path, act):
    from lmpc.mpc.casadi_export import export_check
    sur = _tiny_model(tmp_path / act, act)
    rng = np.random.default_rng(1)
    U = rng.normal(1.0, 2.0, size=(300, 5, 5))
    Y = rng.normal(700.0, 50.0, size=(300, 6))
    r = export_check(sur, U, Y, n_grad=30)
    assert r["max_abs_output_diff_K"] < 1e-9 and r["max_rel_jacobian_diff"] < 1e-8
    s2 = _tiny_model(tmp_path / (act + "_ssar"), act, kind="ssar")
    r2 = export_check(s2, U, Y, n_grad=30)
    assert r2["max_abs_output_diff_K"] < 1e-9 and r2["max_rel_jacobian_diff"] < 1e-8


def test_P5_mpc_port_reproduces_revision0():
    from lmpc.models.store import Surrogate
    from lmpc.mpc.closed_loop import mpc_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    sur = Surrogate.from_legacy(LEG / "models" / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                LEG / "models" / "normalization_params_lookahead_trunk_cornerrich.npz", activation="relu")
    spec = {"kind": "legacy", "type": "VerticalScanPath",
            "params": {"length_x": 0.006, "length_y": 0.003, "num_interval": 2, "x_center": 0.0, "y_center": 0.0}}
    cfg, N = SolverConfig.legacy(), 40
    out = run_closed_loop(mpc_controller(SurrogateMPC(sur, MPCConfig(delta=13.0))), Plant(cfg, spec, N),
                          path_coords(spec, N, 5, cfg.dt_control), N, 5, cfg.T0, cfg.dt_control)
    R = np.genfromtxt(LEG / "results for the paper" / "timeseries_corneraug_VerticalScanPath_tight13.csv",
                      delimiter=",", names=True)
    assert np.abs(out["P"] - R["power_W"][:N]).max() < 1e-8
    assert np.abs(out["truth"] - R["tmax_fdm_K"][:N]).max() < 1e-8
    assert np.abs(out["T_pred1"] - R["tmax_pred_K"][:N]).max() < 1e-8


@pytest.mark.parametrize("kind", ["msdeeponet", "ssar", "lstm"])
def test_P6_training_roundtrip(tmp_path, kind):
    from lmpc.models.store import Surrogate
    from lmpc.models.train import train_model
    rng = np.random.default_rng(0)
    n = 600
    W = dict(U=rng.normal(size=(n, 5, 5)), Y=rng.normal(700, 30, size=(n, 6)), S=rng.normal(700, 30, size=(n, 5)),
             run=np.repeat(np.arange(12), 50))
    spec = {"msdeeponet": dict(kind="msdeeponet", p=8, width=16, activation="silu", trunk="temps", horizon=5),
            "ssar": dict(kind="ssar", p=8, width=16, activation="silu", trunk="tmax", horizon=1, deploy_horizon=5),
            "lstm": dict(kind="lstm", hidden=8, layers=1, trunk="temps", horizon=5)}[kind]
    meta = train_model(W, list(range(9)), [9, 10, 11], spec, tmp_path / kind, seed=0, device="cpu",
                       train_cfg=dict(max_epochs=3, patience=0), log_every=0)
    assert meta["epochs_run"] == 3
    sur = Surrogate(tmp_path / kind)
    assert sur.predict(W["U"][:7], W["Y"][:7]).shape == (7, 5)


def test_P7_safety_filter():
    from lmpc.models.store import Surrogate
    from lmpc.policy.policy import safety_filter, surrogate_plan
    sur = Surrogate.from_legacy(LEG / "models" / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                LEG / "models" / "normalization_params_lookahead_trunk_cornerrich.npz")
    rng = np.random.default_rng(0)
    B = 64
    y = torch.as_tensor(rng.uniform(700, 820, size=(B, 6)), dtype=torch.float64)
    rows = torch.as_tensor(np.column_stack([rng.uniform(-3e-3, 3e-3, (B * 5, 2)),
                                            rng.choice([-0.3, 0.3], (B * 5, 1)), np.zeros((B * 5, 1))]
                                           ).reshape(B, 5, 4), dtype=torch.float64)
    P = torch.full((B, 5), 20.0, dtype=torch.float64)
    T_up = 787.0
    Pf, lam, Tf = safety_filter(sur, P, y, rows, T_up)
    T0 = surrogate_plan(sur, P * 0, y, rows)
    feasible0 = (T0 <= T_up).all(1)
    assert bool(((Tf <= T_up + 1e-9).all(1) | ~feasible0).all())
    assert bool(((lam >= 0) & (lam <= 1)).all())


def test_P8_oracle_perfect_model():
    from lmpc.mpc.closed_loop import run_closed_loop
    from lmpc.mpc.oracle import OracleMPC
    from lmpc.mpc.plant import Plant, path_coords
    cfg = SolverConfig.legacy(Lx=0.004, Ly=0.003, Lz=0.0005)
    spec = {"kind": "linear", "start": [-1e-3, 0.0], "angle": 0.0}
    N = 3
    plant = Plant(cfg, spec, N)
    orc = OracleMPC(cfg, spec, N, device="cpu")
    out = run_closed_loop(orc.controller(plant), plant, path_coords(spec, N, 5, cfg.dt_control), N, 5, cfg.T0,
                          cfg.dt_control)
    assert np.abs(out["T_pred1"] - out["truth"]).max() < 1e-9


def test_P9_family_inside_training_area():
    from lmpc.data.family import family_paths
    from lmpc.mpc.plant import path_coords
    fam = family_paths()
    assert len(fam) == 23
    for g in fam:
        c = path_coords(g["path"], g["n_sim"], 5, DT)
        assert np.abs(c[:, 0]).max() <= 3.0e-3 + 1e-12 and np.abs(c[:, 1]).max() <= 1.5e-3 + 1e-12


def _rev0_sur():
    from lmpc.models.store import Surrogate
    return Surrogate.from_legacy(LEG / "models" / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                 LEG / "models" / "normalization_params_lookahead_trunk_cornerrich.npz")


def _mpc_state(seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[rng.uniform(740, 800), rng.uniform(600, 780, 5)]
    rows = np.column_stack([np.linspace(-1e-3, -1e-3 + 4 * 37.5e-6, 5), np.full(5, -1e-3),
                            np.full(5, 0.3), np.zeros(5)])
    return y, rows.reshape(-1), float(rng.uniform(5, 15))


def test_P10_per_step_margins():
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    sur = _rev0_sur()
    for seed in range(4):
        y, pv, pp = _mpc_state(seed)
        a = SurrogateMPC(sur, MPCConfig(delta=13.0)).solve(y, pv, pp)
        b = SurrogateMPC(sur, MPCConfig(delta=[13.0] * 5)).solve(y, pv, pp)
        assert np.array_equal(a["P_plan"], b["P_plan"]) and np.array_equal(a["T_pred"], b["T_pred"])
        d = [25.0, 20.0, 15.0, 10.0, 5.0]
        m = SurrogateMPC(sur, MPCConfig(delta=d))
        assert m.ubg[0::2] == [800.0 - v for v in d]
        c = m.solve(y, pv, pp)
        if c["success"]:
            assert bool(np.all(c["T_pred"] <= 800.0 - np.asarray(d) + 1e-3))     # IPOPT tolerance
    with pytest.raises(ValueError):
        MPCConfig(delta=[1.0, 2.0]).upper(5)


def test_P11_plan_rollout():
    from lmpc.mpc.closed_loop import mpc_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    sur = _rev0_sur()
    cfg = SolverConfig.legacy(Lx=0.008, Ly=0.004, Lz=0.0008)
    spec = {"kind": "linear", "start": [-2e-3, 0.0], "angle": 0.0}
    N = 14
    outs = []
    for roll in (False, True):
        plant = Plant(cfg, spec, N + 12)
        outs.append(run_closed_loop(mpc_controller(SurrogateMPC(sur, MPCConfig(delta=[3.0, 4.0, 5.0, 6.0, 7.0]))),
                                    plant, path_coords(spec, N, 5, cfg.dt_control), N, 5, cfg.T0, cfg.dt_control,
                                    rollout=roll))
    a, b = outs
    assert np.array_equal(a["P"], b["P"]) and np.array_equal(a["truth"], b["truth"])
    assert b["T_roll"].shape == (N, 5)
    assert np.abs(b["T_roll"][:, 0] - b["truth"]).max() < 1e-9
    # the rollout follows the plan: re-simulate the plan of step 6 from scratch
    k = 6
    plant = Plant(cfg, spec, N + 12)
    for P in b["P"][:k]:
        plant.step(P)
    ref = [float(plant.step(P)[0]) for P in b["P_plan"][k]]
    assert np.abs(np.asarray(ref) - b["T_roll"][k]).max() < 1e-9


def test_P12_calibration_rule(tmp_path, monkeypatch):
    from lmpc import experiments as E
    from lmpc.mpc import calibrate as C
    from lmpc.mpc import margins as M
    from lmpc.mpc.plant import path_coords
    import json
    r = np.arange(1, 101, dtype=float)
    assert C.conformal_quantile(r) == 96.0            # ceil(101 * 0.95) = 96
    rng = np.random.default_rng(0)
    per = {f"p{i}": rng.normal(0, 5, size=(310, 5)) for i in range(8)}
    s = C.summarize_model(per, 0.0)
    U = np.concatenate(list(per.values()))
    assert np.allclose(s["delta_next_K"], [max(0.0, C.conformal_quantile(U[:, i])) for i in range(5)])
    assert all(np.mean(U[:, i] <= s["delta_next_K"][i]) >= 0.95 for i in range(5))
    assert s["change_K"] == max(abs(v) for v in s["delta_next_K"])
    s_neg = C.summarize_model({k: v - 50.0 for k, v in per.items()}, 0.0)     # over-predicting model
    assert s_neg["delta_next_K"] == [0.0] * 5 and max(s_neg["quantile_unclipped_K"]) < 0
    last = dict(round=2, converged=False, models={"m": dict(delta_used_K=[5.0, 1.0], delta_next_K=[3.0, 2.0])})
    assert C.deployed_margins(last, "m") == [5.0, 2.0]
    last["converged"] = True
    assert C.deployed_margins(last, "m") == [3.0, 2.0]
    ev = {json.dumps(j["path"], sort_keys=True) for j in E.g6_jobs() + E.g7_jobs() + E.g8_jobs()}
    for name, spec in C.CAL_PATHS.items():
        assert json.dumps(spec, sort_keys=True) not in ev, name
        c = path_coords(spec, C.N_SIM + 12, 5, DT)
        assert np.hypot(*np.diff(c, axis=0).T).max() <= 0.3 * DT * (1 + 1e-9), name     # no restart jump
        assert np.abs(c[:, 0]).max() <= 3.0e-3 + 1e-12
    assert len(C.cal_jobs(0)) == 40 and all(j["rollout"] and j["delta"] == 0.0 for j in C.cal_jobs(0))
    f = tmp_path / "delta.json"
    f.write_text(json.dumps({"models": {"main_corner_s0": {"delta_K": [10.0, 8.0, 6.0, 4.0, 2.0]},
                                        "main_corner_s1": {"delta_K": [1.0, 1.0, 1.0, 1.0, 1.0]}}}))
    g = tmp_path / "delta_ol.json"
    g.write_text(json.dumps({"models": {"main_corner_s0": {"delta_K": 39.7}}}))
    monkeypatch.setattr(M, "DELTA_FILE", f)
    monkeypatch.setattr(M, "DELTA_OL_FILE", g)
    assert M.resolve_delta("cal", "main_corner_s1") == [1.0] * 5
    assert M.resolve_delta("cal0", "x") == [10.0, 8.0, 6.0, 4.0, 2.0]
    assert M.resolve_delta("cal0x1.5", "x") == [15.0, 12.0, 9.0, 6.0, 3.0]
    assert M.resolve_delta("ol0", "x") == 39.7 and M.resolve_delta(5, "x") == 5.0


def test_P13_safety_filter_per_step():
    from lmpc.policy.policy import safety_filter, surrogate_plan
    sur = _rev0_sur()
    rng = np.random.default_rng(1)
    B = 64
    y = torch.as_tensor(rng.uniform(700, 820, size=(B, 6)), dtype=torch.float64)
    rows = torch.as_tensor(np.column_stack([rng.uniform(-3e-3, 3e-3, (B * 5, 2)),
                                            rng.choice([-0.3, 0.3], (B * 5, 1)), np.zeros((B * 5, 1))]
                                           ).reshape(B, 5, 4), dtype=torch.float64)
    P = torch.full((B, 5), 20.0, dtype=torch.float64)
    a = safety_filter(sur, P, y, rows, 787.0)
    b = safety_filter(sur, P, y, rows, np.full(5, 787.0))
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    T_up = 800.0 - np.array([20.0, 16.0, 12.0, 8.0, 4.0])
    Pf, lam, Tf = safety_filter(sur, P, y, rows, T_up)
    ub = torch.as_tensor(T_up)
    feasible0 = (surrogate_plan(sur, P * 0, y, rows) <= ub).all(1)
    assert bool(((Tf <= ub + 1e-9).all(1) | ~feasible0).all())
