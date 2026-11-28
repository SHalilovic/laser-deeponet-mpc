"""Tests of option O7 (history-aware surrogates in the whole pipeline; lmpc/models/history.py).

P34 history: the extended trunk built in the closed loop (HistoryBuffer) equals the windows built afterwards from
    the logged run (hist_windows = the TiDE inputs of O6), including the padded start; no frame after the window
    start enters; split_trunk / tide_from_trunk invert make_trunk
P35 TiDE as f(U, yh): TiDEHist = TiDESurrogate(XLB, COV); CasADi exports (TiDE with exact ReLU, MSD-H) = PyTorch
    (outputs and Jacobians), for random models and, if present, the O6 TiDE models; the MPC solves with both
P36 lock-step batch runner: every logged array equals the batch-1 closed loop (MS-DeepONet with rollout, TiDE with
    history and rollout, MSD-H without rollout); the batches partition the jobs deterministically
P37 BatchedTiDE: = mean of the TiDEHist members; scaled-plan evaluation = direct evaluation; grid, two-stage and
    bisection filters give feasible plans and grid >= bisection; the deployed controller and the policy features
    work on the extended trunk; the aggregation rollouts carry the history
P38 job lists and protocol: O7A/O7B calibration, Table 2 and family lists; earlier options unchanged; the policy
    evaluation list and the policy protocol equal O5; MSD-H specification and the training list
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
from lmpc.models import history as H                     # noqa: E402
from lmpc.models import tide as T                        # noqa: E402

T0 = 293.15


def _rand_tide(d, seed=0, L=10):
    torch.manual_seed(seed)
    m = T.TiDE(L, 5, **T.TIDE_SPEC).double().eval()
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), d / "model.pth")
    rng = np.random.default_rng(seed)
    np.savez(d / "norm.npz", t_mean=np.array(780.0), t_std=np.array(60.0), c_mean=rng.normal(0, 1, 6) * [5, 1e-3, 1e-3, 0.1, 0.1, 50] + [10, 0, 0, 0, 0, 600],
             c_std=rng.uniform(0.5, 2, 6) * [5, 1e-3, 1e-3, 0.2, 0.2, 100])
    np.savez(d / T.HIST_NORM, u_mean=np.zeros(25), u_std=np.ones(25), y_mean=np.full(H.hist_dim(L), 600.0),
             y_std=np.full(H.hist_dim(L), 100.0), s_mean=np.full(5, 780.0), s_std=np.full(5, 60.0))
    (d / "meta.json").write_text(json.dumps(dict(status="done", kind="tide", spec=dict(L=L, Nh=5, fut_cols=list(T.FUT_COLS), **T.TIDE_SPEC))))
    return d


def _rand_msdh(d, seed=0):
    from lmpc.models.deeponet import build_model
    from lmpc.models.store import save_model
    torch.manual_seed(seed)
    spec = dict(kind="msdeeponet", p=100, width=128, activation="silu", trunk=H.TRUNK, horizon=5, branch_dim=25,
                trunk_dim=H.hist_dim(), L=H.HIST_L)
    rng = np.random.default_rng(seed)
    norm = dict(u_mean=rng.normal(0, 1, 25), u_std=rng.uniform(0.5, 2, 25), y_mean=rng.normal(600, 50, H.hist_dim()),
                y_std=rng.uniform(20, 80, H.hist_dim()), s_mean=rng.normal(780, 10, 5), s_std=rng.uniform(20, 60, 5))
    save_model(d, build_model(spec), spec, norm, dict(status="done"))
    return Path(d)


def _run(N=60, nx=40, ny=30, seed=0):
    rng = np.random.default_rng(seed)
    x_pix, y_pix = np.linspace(-2e-3, 2e-3, nx), np.linspace(-1.5e-3, 1.5e-3, ny)
    t = np.arange(N)
    pos = np.column_stack([-1.5e-3 + 2.5e-5 * t, 0.4e-3 * np.sin(t / 9.0)])
    frames = T0 + rng.uniform(0, 600, (N, nx, ny))
    return dict(power=rng.uniform(0, 20, N), positions=pos, frames=frames, tmax=frames.reshape(N, -1).max(1),
                x_pix=x_pix, y_pix=y_pix)


def _legacy_plant_cfg():
    from lmpc.solver import SolverConfig
    return SolverConfig.legacy(Lx=0.008, Ly=0.004, Lz=0.0008)


def test_P34_history_closed_loop_equals_windows():
    from lmpc.experiments import EVAL_PATHS
    from lmpc.mpc.closed_loop import run_closed_loop
    from lmpc.mpc.plant import Plant, path_coords
    cfg = _legacy_plant_cfg()
    N, Nh = 30, 5
    Pseq = np.random.default_rng(3).uniform(0, 20, N)

    class Rec(Plant):
        def step(self, P):
            tm = super().step(P)
            self.frames.append(self.field())
            return tm
    for spec in (EVAL_PATHS["Diagonal"], EVAL_PATHS["Spiral"]):
        pl = Rec(cfg, spec, N + 12)
        pl.frames = []
        coords = path_coords(spec, N, Nh, cfg.dt_control, cfg.sigma)
        base = lambda k, yh, rows, p_prev: dict(P=Pseq[k], T_pred1=0.0, P_plan=np.full(Nh, Pseq[k]))
        log = run_closed_loop(H.history_wrap(base, T0=cfg.T0), pl, coords, N, Nh, cfg.T0, cfg.dt_control)
        run = dict(power=log["P"], positions=coords[1:N + 1], frames=np.array(pl.frames), tmax=log["truth"],
                   x_pix=pl.x_pix, y_pix=pl.y_pix)
        W = H.hist_windows(run, cfg.T0)                     # anchor j <-> closed-loop step k = j + 1
        assert W["anchor"][0] == 0 and len(W["anchor"]) == N - Nh
        assert np.array_equal(log["yh"][W["anchor"] + 1], W["Y"])            # bitwise, padded start included
        assert np.array_equal(log["yh"][:, :6], log["y"])
    # no future frame enters; layout of the extended trunk
    r = _run()
    W = H.hist_windows(r, T0)
    for j in (0, 4, 9, 25, 50):
        r2 = dict(r, frames=r["frames"].copy())
        r2["frames"][j + 1:] += 1000.0
        r2["tmax"] = r2["frames"].reshape(len(r2["tmax"]), -1).max(1)
        W2 = H.hist_windows(r2, T0, anchors=[j])
        assert np.array_equal(W2["Y"], W["Y"][j:j + 1]) and np.array_equal(W2["U"], W["U"][j:j + 1])
    X, C, S = T.tide_inputs(r, W["anchor"], H.HIST_L, 5, T0)
    y, XLB, cov = H.split_trunk(W["Y"])
    assert np.array_equal(XLB, X) and np.array_equal(cov, C[:, :H.HIST_L]) and np.array_equal(y[:, 0], X[:, -1])
    X2, C2 = H.tide_from_trunk(W["U"], W["Y"])
    assert np.array_equal(X2, X) and np.array_equal(C2, C)
    Xt, Ct = H.tide_from_trunk(torch.as_tensor(W["U"]), torch.as_tensor(W["Y"]))
    assert np.array_equal(Xt.numpy(), X) and np.array_equal(Ct.numpy(), C)
    assert W["Y"].shape[1] == H.hist_dim() == 75


def test_P35_tide_as_surrogate_and_exports():
    from lmpc.models.loader import load_surrogate
    from lmpc.mpc.casadi_export import export_check
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    r = _run(N=80)
    W = H.hist_windows(r, T0)
    with tempfile.TemporaryDirectory() as d:
        folders = [_rand_tide(Path(d) / "tide_rand"), _rand_msdh(Path(d) / "msdh_rand")]
        for s in range(3):
            f = ROOT / "models" / f"tide_L10_s{s}"
            if (f / "model.pth").exists():
                folders.append(f)
        for f in folders:
            sur = load_surrogate(f)
            if sur.kind == "tide":
                X, C, _ = T.tide_inputs(r, W["anchor"], sur.L, 5, T0)
                assert np.abs(sur.predict(W["U"], W["Y"]) - T.TiDESurrogate(f).predict(X, C)).max() < 1e-9
            e = export_check(sur, W["U"], W["Y"], n_grad=10)
            assert e["max_abs_output_diff_K"] < 1e-8 and e["max_rel_jacobian_diff"] < 1e-8, (f, e)
        for f in folders[:2]:
            mpc = SurrogateMPC(load_surrogate(f), MPCConfig(delta=[10.0] * 5))
            res = mpc.solve(W["Y"][20], W["U"][20][:, 1:].reshape(-1), float(W["p_prev"][20]))
            assert np.all(np.isfinite(res["P_plan"])) and res["T_pred"].shape == (5,)


def test_P36_lock_step_runner_equals_batch1():
    from lmpc.experiments import EVAL_PATHS
    from lmpc.models.loader import load_surrogate
    from lmpc.models.store import Surrogate
    from lmpc.mpc.batch_runner import make_batches, run_closed_loop_batch
    from lmpc.mpc.closed_loop import mpc_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    cfg = _legacy_plant_cfg()
    N, Nh = 16, 5
    leg = ROOT / "legacy" / "models"
    with tempfile.TemporaryDirectory() as d:
        ft, fh = _rand_tide(Path(d) / "t"), _rand_msdh(Path(d) / "h")
        mk = [lambda: mpc_controller(SurrogateMPC(Surrogate.from_legacy(leg / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                                                        leg / "normalization_params_lookahead_trunk_cornerrich.npz"),
                                                  MPCConfig(delta=[12.0] * 5))),
              lambda: H.history_wrap(mpc_controller(SurrogateMPC(load_surrogate(ft), MPCConfig(delta=[8.0] * 5))), T0=cfg.T0),
              lambda: H.history_wrap(mpc_controller(SurrogateMPC(load_surrogate(fh), MPCConfig(delta=0.0))), T0=cfg.T0)]
        specs = [EVAL_PATHS["Vertical"], EVAL_PATHS["Spiral"], EVAL_PATHS["Diagonal"]]
        roll = [True, True, False]
        coords = [path_coords(p, N, Nh, cfg.dt_control, cfg.sigma) for p in specs]
        single = [run_closed_loop(mk[i](), Plant(cfg, specs[i], N + 12), coords[i], N, Nh, cfg.T0, cfg.dt_control, rollout=roll[i])
                  for i in range(3)]
        batch = run_closed_loop_batch([m() for m in mk], Plant(cfg, specs, N + 12), coords, N, Nh, cfg.T0, cfg.dt_control,
                                      [12.0] * 3, roll)
    for a, b in zip(single, batch):
        assert set(a) == set(b)
        for k in set(a) - {"wall_s", "ctrl_s", "plant_s", "rollout_s", "solve_s"}:
            va, vb = np.asarray(a[k]), np.asarray(b[k])
            assert va.shape == vb.shape and (np.array_equal(va, vb) if va.dtype != object else True), k
    jobs = [dict(id=f"j{i}", n_sim=n, controller=c) for i, (n, c) in enumerate([(160, "a"), (160, "b"), (115, "a"), (160, "a"),
                                                                                 (160, "b"), (160, "c"), (115, "b")])]
    bs = make_batches(jobs, 3)
    assert sorted(j["id"] for b in bs for j in b) == sorted(j["id"] for j in jobs)
    assert all(len({j["n_sim"] for j in b}) == 1 for b in bs) and bs == make_batches(jobs, 3)
    assert [j["controller"] for j in bs[0]] == ["a", "b", "c"]


def test_P37_batched_tide_filters_and_policy():
    from lmpc.models.ensemble import EnsembleSurrogate
    from lmpc.models.loader import load_surrogate
    from lmpc.policy.ensemble_policy import FILTERS, DeployedController, grid_filter
    from lmpc.policy.policy import Features, PolicyNet
    from lmpc.policy.tide_ensemble import BatchedTiDE
    r = _run(N=90)
    W = H.hist_windows(r, T0)
    with tempfile.TemporaryDirectory() as d:
        mem = [load_surrogate(_rand_tide(Path(d) / f"t{s}", seed=s)) for s in range(3)]
        ens, es = BatchedTiDE(mem), EnsembleSurrogate(mem)
        assert np.abs(ens.predict(W["U"], W["Y"]) - es.predict(W["U"], W["Y"])).max() < 1e-9
        t = lambda a: torch.as_tensor(a, dtype=torch.float64)
        y, rows = t(W["Y"]), t(W["U"][:, :, 1:])
        P = t(np.random.default_rng(0).uniform(0, 20, (len(y), 5)))
        lam = torch.arange(17, dtype=torch.float64) / 16
        Ts = ens.eval_scaled(ens.prepare(y, rows), ens.plan_AP(P), lam)
        direct = torch.stack([ens.forward_t(torch.cat([(P * l).unsqueeze(-1), rows], -1), y) for l in lam], 1)
        assert float((Ts - direct).abs().max()) < 1e-9
        ub = torch.as_tensor(np.quantile(direct[:, 8].numpy(), 0.5, axis=0))
        lams = {}
        for k, f in FILTERS.items():
            Pf, lk, Tf = f(ens, P, y, rows, ub)
            feas0 = (direct[:, 0] <= ub).all(1)
            assert bool(((Tf <= ub + 1e-9).all(1) | ~feas0 | (lk == 0)).all()), k
            lams[k] = lk
        assert bool((lams["grid"] >= lams["bisect"]).all())
        feats = Features(ens)
        assert feats.dim == H.hist_dim() + 4 * 5 + 1
        net = PolicyNet(feats.dim, 5).double()
        dc = DeployedController(feats, net, ens, ub, "grid").eval()
        with torch.no_grad():
            P0, plan, lm = dc(y[:1], rows[:1], t([12.0]))
            _, lg, _ = grid_filter(ens, net(feats(y[:1], rows[:1], t([12.0]))), y[:1], rows[:1], ub)
        assert float(lm[0]) == float(lg[0]) and plan.shape == (1, 5)
    # aggregation rollouts carry the history (lmpc/policy/dpc.py rollout_batch)
    from lmpc.experiments import EVAL_PATHS
    from lmpc.mpc.plant import Plant
    from lmpc.policy.dpc import rollout_batch
    cfg = _legacy_plant_cfg()
    with tempfile.TemporaryDirectory() as d:
        mem = [load_surrogate(_rand_tide(Path(d) / f"t{s}", seed=s)) for s in range(2)]
        ens = BatchedTiDE(mem)
        feats = Features(ens)
        net = PolicyNet(feats.dim, 5).double()
        specs = [EVAL_PATHS["Vertical"], EVAL_PATHS["Diagonal"], EVAL_PATHS["Spiral"], EVAL_PATHS["Vertical"]]
        st, tr = rollout_batch(ens, feats, net, Plant(cfg, specs, 12), specs, 10, 5.0, "cpu")
        assert st["y"].shape == (40, H.hist_dim()) and tr["truth"].shape == (4, 10)
        from lmpc.policy.o7 import path_major
        a = path_major(st, 10, 4)
        parts = [path_major(rollout_batch(ens, feats, net, Plant(cfg, specs[i:i + 2], 12), specs[i:i + 2], 10, 5.0, "cpu")[0], 10, 2)
                 for i in (0, 2)]
        for k in a:                                         # the training states do not depend on the rollout grouping
            assert np.array_equal(a[k], np.concatenate([q[k] for q in parts])), k


def test_P38_o7_jobs_and_protocol():
    import importlib.util
    from lmpc import options as O
    from lmpc.mpc import calib_opt as CO
    from lmpc.policy import o5 as O5
    from lmpc.policy import o7 as O7
    for opt, pre, mem in (("O7A", "tide", O.TIDE), ("O7B", "msdh", O.MSDH)):
        c = O.OPTIONS[opt]["controllers"]
        assert set(c) == {f"{pre}_s0", f"{pre}_s1", f"{pre}_s2", f"{pre}_ens"}
        assert c[f"{pre}_ens"]["ensemble"] == mem and len(mem) == 5 and all(v["mode"] == "constant" for v in c.values())
        assert len(CO.cal_jobs(opt, 0)) == 4 * 8 and len(O.table2_jobs(opt)) == 4 * 3 * 2
        assert len(O.family_jobs(opt)) == 23 * 4 + 23 * 2                   # no margin: s0 and the ensemble
    assert O.TIDE == [f"tide_L10_s{s}" for s in range(5)] and O.MSDH == [f"msdh_s{s}" for s in range(5)]
    for opt, n2, nf in (("O1", 30, 46), ("O2", 9, 69), ("O3", 30, 46), ("O4", 6, 46), ("O6", 18, 92)):
        assert (len(O.table2_jobs(opt)), len(O.family_jobs(opt))) == (n2, nf), opt
    for v in ("tide", "msdh"):
        jobs = O7.eval_jobs(v)
        assert len(jobs) == len(O5.all_eval_jobs()) == 87 and len({j["id"] for j in jobs}) == 87
        assert all(j["kind"] == "o7_policy" and j["delta"] == "o7ens" and j["variant"] == v for j in jobs)
    assert (O7.SEEDS, O7.W_H_CANDIDATES, O7.VIOL_TARGET, O7.TRAIN, O7.FILTER, O7.LATENCY_BUDGET_US, O7.S5_SEED, O7.S5_RATIOS) == \
        (O5.SEEDS, O5.W_H_CANDIDATES, O5.VIOL_TARGET, O5.TRAIN, O5.FILTER, O5.LATENCY_BUDGET_US, O5.S5_SEED, O5.S5_RATIOS)
    spec = importlib.util.spec_from_file_location("o7m", ROOT / "scripts" / "o7_models.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.TRAIN_ITEMS == [("msdh", s) for s in range(5)] + [("tide", 3), ("tide", 4)]
    assert m.MSDH == O.MSDH and m.TIDE == O.TIDE and H.HIST_L == 10 and H.TRUNK == "temps_hist"
