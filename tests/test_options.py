"""Tests of the v4 options (O1 offset-free MPC, O2 ensemble, O3 closed-loop data).

P14 defaults: shift 0, bias gain 0 and a one-member "ensemble" give the v3 NLP (identical plans);
    an ensemble of two identical members gives the single-model plan and zero spread
P15 output shift: solving with shift d = solving with all bounds moved by -d; returned T_pred =
    T_pred_raw + d meets the shifted constraints (IPOPT tolerance)
P16 bias estimator in the closed loop: logged bias follows d_k = (1-a) d_{k-1} + a (T_max(t_k) -
    T_hat_raw(k|k-1)) exactly; with gain 0 the bias is 0 (the v3 published loop is P5, which now
    runs through the new controller wrapper)
P17 ensemble: CasADi mean and spread equal the PyTorch members' mean and sample SD
P18 normalized margins: the solution meets T_mean + c sqrt(s^2 + floor^2) <= T_upper and the
    logged margin equals c sqrt(s^2 + floor^2)
P19 closed-loop windows: windows_from_log equals build_windows on the frames recorded in the
    same closed loop (exploration controller)
P20 O3 data paths: disjoint from every evaluation, family and calibration path, continuous,
    inside the path area; noise deterministic; option job lists consistent
P21 calibration of the options: constant mode = v3 rule; normalized mode = conformal quantile of
    u / sqrt(s^2 + floor^2); deployed margins and convergence measure
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.data.generators import DT                   # noqa: E402
from lmpc.solver import SolverConfig                   # noqa: E402

LEG = ROOT / "legacy"


def _rev0_sur():
    from lmpc.models.store import Surrogate
    return Surrogate.from_legacy(LEG / "models" / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                 LEG / "models" / "normalization_params_lookahead_trunk_cornerrich.npz")


def _tiny(tmp, seed, act="silu"):
    from lmpc.models.deeponet import build_model
    from lmpc.models.store import Surrogate, save_model
    torch.manual_seed(seed)
    spec = dict(kind="msdeeponet", branch_dim=25, trunk_dim=6, p=16, horizon=5, width=32, activation=act, trunk="temps")
    m = build_model(spec)
    norm = dict(u_mean=np.r_[[10.0, 0.0, 0.0, 0.0, 0.0] * 5], u_std=np.r_[[5.0, 1e-3, 1e-3, 0.3, 0.3] * 5],
                y_mean=np.full(6, 770.0), y_std=np.full(6, 40.0), s_mean=np.full(5, 780.0), s_std=np.full(5, 30.0))
    save_model(tmp, m, spec, norm, dict(status="done"))
    return Surrogate(tmp)


def _state(seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[rng.uniform(750, 795), rng.uniform(650, 780, 5)]
    rows = np.column_stack([np.linspace(-1e-3, -1e-3 + 4 * 37.5e-6, 5), np.full(5, -1e-3), np.full(5, 0.3), np.zeros(5)])
    return y, rows.reshape(-1), float(rng.uniform(8, 14))


def test_P14_defaults_equal_v3(tmp_path):
    from lmpc.models.ensemble import EnsembleSurrogate
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    sur = _rev0_sur()
    for s in range(3):
        y, pv, pp = _state(s)
        a = SurrogateMPC(sur, MPCConfig(delta=[13.0] * 5)).solve(y, pv, pp)
        b = SurrogateMPC(sur, MPCConfig(delta=[13.0] * 5, bias_gain=0.0)).solve(y, pv, pp, shift=0.0)
        assert np.array_equal(a["P_plan"], b["P_plan"]) and np.array_equal(a["T_pred"], b["T_pred"])
        assert np.array_equal(a["T_pred"], a["T_pred_raw"]) and np.all(a["T_sd"] == 0)
    t = _tiny(tmp_path / "t0", 0)
    e = EnsembleSurrogate([t, _tiny(tmp_path / "t0b", 0)])
    for s in range(3):
        y, pv, pp = _state(s)
        a = SurrogateMPC(t, MPCConfig(delta=5.0)).solve(y, pv, pp)
        b = SurrogateMPC(e, MPCConfig(delta=5.0)).solve(y, pv, pp)
        assert np.allclose(a["P_plan"], b["P_plan"], atol=1e-7) and np.allclose(a["T_pred"], b["T_pred"], atol=1e-6)
        assert np.abs(b["T_sd"]).max() < 1e-9


def test_P15_output_shift():
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    sur = _rev0_sur()
    d = [12.0, 10.0, 8.0, 6.0, 4.0]
    for s in range(4):
        y, pv, pp = _state(s)
        for shift in (-9.0, 7.5):
            m1 = SurrogateMPC(sur, MPCConfig(delta=d))
            x0 = m1.initial_guess(float(y[0]), pp)
            a = m1.solve(y, pv, pp, x0=x0, shift=shift)
            m2 = SurrogateMPC(sur, MPCConfig(delta=[v + shift for v in d], T_lower=760.0 - shift))
            b = m2.solve(y, pv, pp, x0=x0)
            assert np.allclose(a["P_plan"], b["P_plan"], atol=1e-9) and np.allclose(a["T_pred_raw"], b["T_pred"], atol=1e-9)
            assert np.allclose(a["T_pred"], a["T_pred_raw"] + shift) and a["shift"] == shift
            if a["success"]:
                assert bool(np.all(a["T_pred"] <= 800.0 - np.asarray(d) + 1e-3))
                assert bool(np.all(a["T_pred"] + a["slack"] >= 760.0 - 1e-3))


def test_P16_bias_estimator_closed_loop():
    from lmpc.mpc.closed_loop import mpc_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    sur = _rev0_sur()
    cfg = SolverConfig.legacy(Lx=0.008, Ly=0.004, Lz=0.0008)
    spec = {"kind": "linear", "start": [-2e-3, 0.0], "angle": 0.0}
    N = 14
    runs = {}
    for a in (0.0, 0.3):
        plant = Plant(cfg, spec, N + 12)
        runs[a] = run_closed_loop(mpc_controller(SurrogateMPC(sur, MPCConfig(delta=[3.0] * 5)), bias_gain=a), plant,
                                  path_coords(spec, N, 5, cfg.dt_control), N, 5, cfg.T0, cfg.dt_control)
    r0, r = runs[0.0], runs[0.3]
    assert np.all(r0["bias"] == 0) and np.array_equal(r0["T_pred1"], r0["T_pred_raw"][:, 0])
    d = 0.0
    for k in range(N):
        if k > 0:
            d = 0.7 * d + 0.3 * (r["tmax_k"][k] - r["T_pred_raw"][k - 1, 0])
        assert abs(r["bias"][k] - d) < 1e-12
        assert np.allclose(r["T_pred"][k], r["T_pred_raw"][k] + d)
    assert np.allclose(r["tmax_k"][1:], r["truth"][:-1])


def test_P17_ensemble_casadi(tmp_path):
    import casadi as ca
    from lmpc.models.ensemble import EnsembleSurrogate
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    e = EnsembleSurrogate([_tiny(tmp_path / f"m{s}", s) for s in range(3)])
    m = SurrogateMPC(e, MPCConfig(sd_scale=[1.0] * 5))
    rng = np.random.default_rng(3)
    for _ in range(5):
        y, pv, pp = _state(int(rng.integers(100)))
        P = rng.uniform(5, 15, 5)
        T, sd, h = m._pred(P / 20.0, y, pv)
        U = np.concatenate([P[:, None], pv.reshape(5, 4)], axis=1)[None]
        pm = e.predict_members(U, y[None])[:, 0]
        assert np.abs(np.asarray(T).ravel() - pm.mean(0)).max() < 1e-9
        assert np.abs(np.asarray(sd).ravel() - pm.std(0, ddof=1)).max() < 1e-9
        assert np.abs(np.asarray(h).ravel() - (pm.mean(0) + np.sqrt(pm.var(0, ddof=1) + 1.0))).max() < 1e-9


def test_P18_normalized_margins(tmp_path):
    from lmpc.models.ensemble import EnsembleSurrogate
    from lmpc.mpc.closed_loop import mpc_controller
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    e = EnsembleSurrogate([_tiny(tmp_path / f"m{s}", s) for s in range(3)])
    c = [2.0, 1.5, 1.5, 1.0, 1.0]
    m = SurrogateMPC(e, MPCConfig(sd_scale=c, delta=0.0))
    ctrl = mpc_controller(m)
    n_ok = 0
    for s in range(6):
        y, pv, pp = _state(s)
        r = m.solve(y, pv, pp)
        mg = m.margin_profile(r["T_sd"])
        assert np.allclose(mg, np.asarray(c) * np.sqrt(r["T_sd"] ** 2 + 1.0))
        if r["success"]:
            n_ok += 1
            assert bool(np.all(r["T_pred"] + mg <= 800.0 + 1e-3))
        dec = ctrl(0, y, pv.reshape(5, 4), pp)
        assert np.allclose(dec["margin"], m.margin_profile(dec["T_sd"]))
    assert n_ok >= 3
    with pytest.raises(ValueError):
        SurrogateMPC(_tiny(tmp_path / "single", 0), MPCConfig(sd_scale=c))


def test_P19_closed_loop_windows():
    from lmpc.data.cl_data import windows_from_log
    from lmpc.data.windows import build_windows
    from lmpc.mpc.closed_loop import explore_controller, exploration_noise, mpc_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    sur = _rev0_sur()
    cfg = SolverConfig.legacy(Lx=0.008, Ly=0.004, Lz=0.0008)
    spec = {"kind": "polyline", "x": [-2e-3, -1.2e-3, -1.5e-3], "y": [0.0, 0.2e-3, 0.6e-3], "x_center": 0.0, "y_center": 0.0}
    N, Nh = 16, 5
    plant = Plant(cfg, spec, N + 12)
    frames = []

    class Rec:                                   # records the pixel field after every plant step
        def __init__(self, p):
            self.p = p
            self.x_pix, self.y_pix, self.solver = p.x_pix, p.y_pix, p.solver

        def field(self):
            return self.p.field()

        def step(self, P):
            out = self.p.step(P)
            frames.append(self.p.field())
            return out

    noise = exploration_noise(N + 1, seed=5, sigma=2.0)
    assert np.array_equal(noise, exploration_noise(N + 1, seed=5, sigma=2.0))
    ctrl = explore_controller(mpc_controller(SurrogateMPC(sur, MPCConfig(delta=3.0))), noise)
    coords = path_coords(spec, N, Nh, cfg.dt_control)
    log = run_closed_loop(ctrl, Rec(plant), coords, N, Nh, cfg.T0, cfg.dt_control)
    assert np.allclose(log["P"], np.clip(log["P_mpc"] + noise[:N], 0, 20))
    w = windows_from_log(log, Nh)
    fr = np.asarray(frames)
    ref = build_windows(log["P"], coords[1:N + 1], fr, fr.reshape(N, -1).max(1), plant.x_pix, plant.y_pix, Nh=Nh,
                        trunk="temps", anchors=np.arange(0, N - Nh))
    for k in ("U", "Y", "S", "p_prev"):
        assert np.allclose(w[k], ref[k], rtol=0, atol=1e-9), k


def test_P20_cl_paths_and_jobs():
    from lmpc import experiments as E
    from lmpc import options as O
    from lmpc.data.cl_data import N_SIM, cl_runs, data_jobs
    from lmpc.data.family import family_paths
    from lmpc.mpc import calibrate as C
    from lmpc.mpc.plant import path_coords
    key = lambda s: json.dumps(s, sort_keys=True)
    banned = {key(j["path"]) for j in E.g6_jobs() + E.g7_jobs() + E.g8_jobs()} | {key(s) for s in C.CAL_PATHS.values()} \
        | {key(g["path"]) for g in family_paths()}
    runs = cl_runs()
    assert len(runs) == 100 and sum(r["path_type"] == "CornerRichPath" for r in runs) == 46
    for r in runs:
        assert key(r["path"]) not in banned, r["path_name"]
        c = path_coords(r["path"], N_SIM + 12, 5, DT)
        assert np.hypot(*np.diff(c, axis=0).T).max() <= 0.3 * DT * (1 + 1e-9), r["path_name"]
        assert np.abs(c[:, 0]).max() <= 3.0e-3 + 1e-12 and np.abs(c[:, 1]).max() <= 1.5e-3 + 1e-12
    jobs = data_jobs()
    assert len({j["id"] for j in jobs}) == 100 and all(j["explore"]["seed"] != jobs[0]["explore"]["seed"] for j in jobs[1:])
    assert [j["model"] for j in jobs[:5]] == [f"main_corner_s{s}" for s in range(5)]
    counts = {"O1": (30, 46), "O2": (9, 69), "O3": (30, 46)}
    for opt, (n2, nf) in counts.items():
        t2, fa = O.table2_jobs(opt), O.family_jobs(opt)
        assert len(t2) == n2 and len(fa) == nf and len({j["id"] for j in t2 + fa}) == n2 + nf
        assert all(j["rollout"] for j in t2 + fa if "__margin" in j["id"])
        assert all(j["option"] == opt for j in t2 + fa)
    assert all(j["mpc"]["bias_gain"] == O.BIAS_GAIN for j in O.table2_jobs("O1"))
    assert all(j["ensemble"] == O.CORNER for j in O.table2_jobs("O2"))


def test_P21_option_calibration(tmp_path, monkeypatch):
    from lmpc import options as O
    from lmpc.mpc import calib_opt as CO
    from lmpc.mpc import calibrate as C
    from lmpc.common import write_json
    monkeypatch.setattr(CO, "ROOT", tmp_path)
    monkeypatch.setattr(O, "ROOT", tmp_path)
    rng = np.random.default_rng(0)
    gate = "O2C"
    for r in (0, 1):
        for name in ("ens", "ensnorm"):
            if r == 0 and name == "ensnorm":
                continue
            for p in C.CAL_PATHS:
                jid = CO.job_id(r, name, p)
                n = 40
                T_pred = rng.normal(780, 5, (n, 5)); sd = rng.uniform(1, 6, (n, 5))
                T_roll = T_pred + sd * rng.normal(0, 2, (n, 5))
                truth = T_roll[:, 0].copy()
                (tmp_path / "runs" / gate).mkdir(parents=True, exist_ok=True)
                np.savez(tmp_path / "runs" / gate / f"{jid}.npz", T_pred=T_pred, T_roll=T_roll, T_sd=sd, truth=truth)
                m = CO.margins_for_round("O2", r) if r == 0 else None
                write_json(tmp_path / "results" / gate / "runs" / f"{jid}.json",
                           dict(delta_K=0.0, sd_scale=None, metrics=dict(constraint=dict(max_tmax_K=0, n_steps_over_upper=0,
                                pct_under_lower=0), control_effort=dict(mean_power_W=0), timing={})))
        if r == 0:
            outs = {nm: CO.summarize("O2", 0, nm, settle=2) for nm in ("ens", "ensnorm")}
            write_json(CO.round_file("O2", 0), dict(round=0, models=outs, converged=False, final=False))
    s0 = CO.summarize("O2", 0, "ens", settle=2)
    per_u, per_s, _, _ = CO.load("O2", 0, "ens", settle=2)
    U = np.concatenate(list(per_u.values()))
    assert np.allclose(s0["delta_next_K"], [max(0.0, C.conformal_quantile(U[:, i])) for i in range(5)])
    z = CO.summarize("O2", 0, "ensnorm", settle=2)                    # round 0 reads the 'ens' runs
    S = np.concatenate(list(per_s.values()))
    assert np.allclose(z["c_next"], [max(0.0, C.conformal_quantile((U / S)[:, i])) for i in range(5)])
    assert z["c_used"] == [0.0] * 5 and np.isclose(z["change_K"], np.max(np.asarray(z["c_next"]) * np.median(S, 0)))
    m1 = CO.margins_for_round("O2", 1)
    assert m1["ensnorm"]["sd_scale"] == [float(v) for v in z["c_next"]] and m1["ensnorm"]["delta"] == 0.0
    assert m1["ens"]["delta"] == [float(v) for v in s0["delta_next_K"]] and m1["ens"]["sd_scale"] is None
    jobs = CO.cal_jobs("O2", 1)
    assert len(jobs) == 16 and all(j["rollout"] for j in jobs)
    assert all(j.get("sd_scale") == m1["ensnorm"]["sd_scale"] for j in jobs if j["controller"] == "ensnorm")
    assert len(CO.cal_jobs("O2", 0)) == 8 and len(CO.cal_jobs("O1", 0)) == 40
    last = dict(round=2, converged=False, models=dict(a=dict(mode="normalized", c_used=[2.0, 1.0], c_next=[1.0, 3.0]),
                                                      b=dict(mode="constant", delta_used_K=[5.0], delta_next_K=[4.0])))
    assert CO.deployed(last, "a") == dict(delta_K=[0.0, 0.0], sd_scale=[2.0, 3.0])
    assert CO.deployed(last, "b") == dict(delta_K=[5.0])
