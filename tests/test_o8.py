"""Tests of option O8 (calibrated start-up margins; lmpc/startup.py).

P39 rule: start-up margin = max(settled margin, conformal 95 % quantile of the start-up residuals); the 96 start-up
    paths are new corner-rich polylines with varied start points, none an evaluation, family or calibration path;
    rounds, convergence and the non-convergence rule; resolution of the margin specs of a job
P40 MPC: at k < 10 the start-up controller solves exactly the NLP with the start-up bounds, at k >= 10 the O7 NLP
    (bitwise); with start-up margins equal to the settled ones the closed loop equals the O7 closed loop (bitwise)
P41 policy: the start-up policy controller = the O7 controller with the start-up margins at k < 10 and with the
    settled margins at k >= 10 (bitwise, history included); without start-up margins it is the O7 controller
P42 job lists, lock-step runner = batch-1 runner for both start-up controllers, start-up metrics
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
from lmpc import startup as S                            # noqa: E402
from lmpc.models import history as H                     # noqa: E402

from test_o7 import _legacy_plant_cfg, _rand_msdh       # noqa: E402

DELTA = [9.0, 12.0, 15.0, 15.5, 15.5]


@pytest.fixture
def o8root(monkeypatch, tmp_path):
    """A folder with mock O7 margins (ref_o7) for the margin resolution and the round files."""
    for v, V in S.VARIANTS.items():
        f = tmp_path / "ref_o7" / "results" / f"{V['o7']}C" / "delta.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps(dict(option=V["o7"], models={V["ens"]: dict(delta_K=DELTA)})))
    monkeypatch.setattr(S, "ROOT", tmp_path)
    monkeypatch.setattr(S, "REF_O7", tmp_path / "ref_o7")
    return tmp_path


def _write_su_runs(root, v, ctrl, r, rng, scale):
    g = S.gates(v)["su"]
    for name in S.run_names(v, ctrl):
        for p in S.su_paths():
            jid = S.su_job_id(r, name, p)
            T_pred = 780 + rng.normal(0, 5, (S.K_SU, 5))
            u = rng.normal(0, scale, (S.K_SU, 5))
            truth = T_pred[:, 0] + u[:, 0]
            f = root / "runs" / g / f"{jid}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, T_pred=T_pred, T_roll=T_pred + u, truth=truth, P=np.full(S.K_SU, 12.0))
            j = root / "results" / g / "runs" / f"{jid}.json"
            j.parent.mkdir(parents=True, exist_ok=True)
            j.write_text("{}")


def test_P39_startup_rule_paths_rounds(o8root):
    rng = np.random.default_rng(0)
    U = rng.normal(0, 10, (960, 5))
    U[:, 2] -= 40                                     # quantile below the settled margin -> settled margin
    su, q = S.su_margins(U, DELTA)
    for i in range(5):
        assert q[i] == S.conformal_quantile(U[:, i]) == np.sort(U[:, i])[int(np.ceil(961 * 0.95)) - 1]
        assert su[i] == max(DELTA[i], q[i]) and su[i] >= DELTA[i]
    assert su[2] == DELTA[2]
    # start-up paths: new corner-rich polylines, varied starts, deterministic, none of the evaluated or calibration paths
    from lmpc.data.family import family_paths
    from lmpc.experiments import EVAL_PATHS
    from lmpc.mpc.calibrate import CAL_PATHS
    P = S.su_paths()
    assert len(P) == S.N_SU == 96 and P == S.su_paths()
    assert all(p["kind"] == "polyline" for p in P.values())
    starts = np.array([[p["x"][0], p["y"][0]] for p in P.values()])
    assert len({tuple(s) for s in starts}) == 96 and starts[:, 0].std() > 1e-3 and starts[:, 1].std() > 5e-4
    assert np.abs(starts[:, 0]).max() <= 3e-3 + 1e-12 and np.abs(starts[:, 1]).max() <= 1.5e-3 + 1e-12
    others = [json.dumps(s, sort_keys=True) for s in list(EVAL_PATHS.values()) + list(CAL_PATHS.values())
              + [g["path"] for g in family_paths()]]
    assert not set(json.dumps(p, sort_keys=True) for p in P.values()) & set(others)
    # rounds: round 0 without start-up margin, round 1 converged (same residual distribution) -> deployed = next
    v, c = "msdh", "msdh_ens"
    assert S.next_round(v, c) == 0 and S.used_in_round(v, c, 0) is None
    _write_su_runs(o8root, v, c, 0, np.random.default_rng(1), 12.0)
    s0 = S.summarize_round(v, c, 0)
    assert s0["n"] == 960 and s0["n_runs"] == 96 and not s0["final"] and s0["change_K"] is None
    S.su_round_file(v, c, 0).parent.mkdir(parents=True, exist_ok=True)
    S.su_round_file(v, c, 0).write_text(json.dumps(s0))
    assert S.next_round(v, c) == 1 and S.used_in_round(v, c, 1) == s0["delta_su_next_K"]
    _write_su_runs(o8root, v, c, 1, np.random.default_rng(1), 12.0)
    s1 = S.summarize_round(v, c, 1)
    assert s1["converged"] and s1["final"] and s1["change_K"] == 0.0
    S.su_round_file(v, c, 1).write_text(json.dumps(s1))
    assert S.next_round(v, c) == "done"
    d = S.deployed_from([s0, s1])
    assert d["delta_su_K"] == s1["delta_su_next_K"] and d["converged"] and d["rounds_run"] == 2
    # not converged after the last round -> elementwise maximum of used and computed
    s2 = dict(s1, round=2, converged=False, final=True, delta_su_used_K=[30.0, 1, 1, 1, 1],
              delta_su_next_K=[20.0, 40, 1, 1, 1])
    assert S.deployed_from([s0, s1, s2])["delta_su_K"] == [30.0, 40.0, 1.0, 1.0, 1.0]
    # policy controller: 3 seeds x 96 runs pooled
    _write_su_runs(o8root, v, "hpol", 0, np.random.default_rng(2), 12.0)
    assert S.summarize_round(v, "hpol", 0)["n_runs"] == 288
    # resolution of the job specs
    S.su_file(v, c).write_text(json.dumps(dict(d, provenance={})))
    job = dict(variant=v, kind="mpc", delta="o7cal", startup="o8cal")
    assert S.resolve(job) == (DELTA, d["delta_su_K"])
    assert S.resolve(dict(job, startup=None)) == (DELTA, None)
    with pytest.raises(ValueError):
        S.resolve(dict(job, startup=[1.0] * 5))                  # smaller than the settled margin
    with pytest.raises(FileNotFoundError):
        S.resolve(dict(job, kind="o8_policy"))                   # the policy has its own (not yet written) margins


def _states(n=14, seed=0, Nh=5):
    rng = np.random.default_rng(seed)
    from lmpc.experiments import EVAL_PATHS
    from lmpc.mpc.plant import path_coords, path_rows
    cfg = _legacy_plant_cfg()
    c = path_coords(EVAL_PATHS["Spiral"], n + 12, Nh, cfg.dt_control, cfg.sigma)
    ys = [np.concatenate([[700 + 6 * k], 650 + rng.uniform(0, 100, Nh)]) for k in range(n)]
    return [(k, ys[k], path_rows(c, k, Nh, cfg.dt_control), 10.0 + rng.uniform(-2, 2)) for k in range(n)]


def test_P40_startup_mpc_controller():
    from lmpc.models.store import Surrogate
    from lmpc.mpc.closed_loop import mpc_controller, startup_mpc_controller
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    leg = ROOT / "legacy" / "models"
    sur = Surrogate.from_legacy(leg / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                leg / "normalization_params_lookahead_trunk_cornerrich.npz")
    su = [25.0, 30.0, 35.0, 30.0, 20.0]
    A = startup_mpc_controller(SurrogateMPC(sur, MPCConfig(delta=DELTA)), su, S.K_SU)
    ref_su = SurrogateMPC(sur, MPCConfig(delta=su))
    ref = SurrogateMPC(sur, MPCConfig(delta=DELTA))
    n_differ = 0
    for k, y, rows, pp in _states():
        a = A(k, y, rows, pp)
        b = mpc_controller(ref_su if k < S.K_SU else ref)(k, y, rows, pp)
        assert np.array_equal(a["margin"], su if k < S.K_SU else DELTA) and a["startup"] == (k < S.K_SU)
        if k < S.K_SU:
            assert np.abs(a["P_plan"] - b["P_plan"]).max() < 1e-6        # bounds equal up to rounding of 800 - d - (s - d)
            assert (a["T_pred"] + np.asarray(su) <= 800.0 + 1e-5).all() or not a["success"]
            n_differ += int(np.abs(a["P_plan"] - mpc_controller(ref)(k, y, rows, pp)["P_plan"]).max() > 1e-3)
        else:
            for key in ("P_plan", "T_pred", "J_terms"):
                assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
    assert n_differ > 0                                       # the start-up margin is active in this test
    # start-up margins equal to the settled margins: the closed loop of O7, bitwise (history and rollout included)
    from lmpc.experiments import EVAL_PATHS
    from lmpc.models.loader import load_surrogate
    from lmpc.mpc.closed_loop import run_closed_loop
    from lmpc.mpc.plant import Plant, path_coords
    cfg = _legacy_plant_cfg()
    N, Nh = 13, 5
    with tempfile.TemporaryDirectory() as d:
        sh = load_surrogate(_rand_msdh(Path(d) / "h"))
        coords = path_coords(EVAL_PATHS["Diagonal"], N, Nh, cfg.dt_control, cfg.sigma)
        runs = [run_closed_loop(H.history_wrap(mk(SurrogateMPC(sh, MPCConfig(delta=0.0))), T0=cfg.T0),
                                Plant(cfg, EVAL_PATHS["Diagonal"], N + 12), coords, N, Nh, cfg.T0, cfg.dt_control, rollout=True)
                for mk in (mpc_controller, lambda m: startup_mpc_controller(m, [0.0] * 5, S.K_SU))]
    for k in set(runs[0]) - {"wall_s", "ctrl_s", "plant_s", "rollout_s", "solve_s", "startup"}:
        assert np.array_equal(np.asarray(runs[0][k]), np.asarray(runs[1][k])), k
    with pytest.raises(ValueError):
        startup_mpc_controller(SurrogateMPC(sur, MPCConfig(delta=DELTA)), [1.0] * 5, S.K_SU)


def _policy(d, n=2):
    from lmpc.models.loader import load_surrogate
    from lmpc.policy.ensemble_policy import BatchedEnsemble
    from lmpc.policy.policy import Features, PolicyNet
    ens = BatchedEnsemble([load_surrogate(_rand_msdh(Path(d) / f"h{s}", seed=s)) for s in range(n)])
    feats = Features(ens)
    torch.manual_seed(3)
    net = PolicyNet(feats.dim, ens.Nh).double().eval()
    return dict(sur=ens, feats=feats, net=net, meta=dict(variant="msdh", delta_K=DELTA, members=["a", "b"]))


def test_P41_startup_policy_controller():
    from lmpc.policy import o7 as O7
    from lmpc.policy.o8 import startup_policy_controller
    cfg = _legacy_plant_cfg()
    with tempfile.TemporaryDirectory() as d:
        pol = _policy(d)
        y_dim = H.hist_dim()
        # start-up bound 0 K (the filter cuts every plan to zero power), settled bound 10^4 K (no cut)
        seq = _states(n=14, seed=5)
        su, de = [1e4] * 5, [0.0] * 5
        Tup = 1e4
        A = startup_policy_controller(pol, de, su, S.K_SU, T_upper=Tup, T0=cfg.T0)
        B = O7.policy_controller(pol, su, T_upper=Tup, T0=cfg.T0)
        C = O7.policy_controller(pol, de, T_upper=Tup, T0=cfg.T0)
        for k, y, rows, pp in seq:
            a, b, c = A(k, y, rows, pp), B(k, y, rows, pp), C(k, y, rows, pp)
            ref = b if k < S.K_SU else c
            for key in ("P", "P_plan", "P_raw", "lam", "T_pred", "yh"):
                assert np.array_equal(np.asarray(a[key]), np.asarray(ref[key])), (k, key)
            assert a["yh"].shape == (y_dim,) and np.array_equal(a["margin"], su if k < S.K_SU else de)
            assert a["lam"] == (0.0 if k < S.K_SU else 1.0)
        assert startup_policy_controller(pol, de, None, S.K_SU).__name__ == O7.policy_controller(pol, de).__name__
        with pytest.raises(ValueError):
            startup_policy_controller(pol, su, de, S.K_SU)


def test_P42_jobs_runner_metrics(o8root):
    from lmpc.mpc.jobs import startup_metrics
    for v in S.VARIANTS:
        V, g = S.VARIANTS[v], S.gates(v)
        assert set(g.values()) == {f"{V['option']}{x}" for x in "UKTFE"}
        m = S.su_jobs(v, V["ens"], 0, None)
        p = S.su_jobs(v, V["prefix"], 1, [20.0] * 5)
        assert len(m) == 96 and len(p) == 288 and all(j["n_sim"] == S.K_SU and j["rollout"] for j in m + p)
        assert all(j["kind"] == "mpc" and j["option"] == V["option"] and j["ensemble"] and j["startup"] is None for j in m)
        assert all(j["kind"] == "o8_policy" and j["filter"] and j["startup"] == [20.0] * 5 for j in p)
        ck, t2, fam, ev = S.check_jobs(v), S.table2_jobs(v), S.family_jobs(v), S.eval_jobs(v)
        assert (len(ck), len(t2), len(fam), len(ev)) == (8, 3, 23, 78)
        assert all(j["startup"] == "o8cal" and j["delta"] == "o7cal" for j in ck + t2 + fam + ev)
        assert all(j["rollout"] for j in ck + t2 + fam) and not any(j.get("rollout") for j in ev)
        ids = [j["id"] for j in m + p + ck + t2 + fam + ev]
        assert len(ids) == len(set(ids))
    # the O7 runs with filter have the same ids as the O8 policy runs
    from lmpc.policy import o7 as O7
    o7ids = {j["id"] for j in O7.eval_jobs("msdh") if j["filter"]}
    assert o7ids == {j["id"] for j in S.eval_jobs("msdh")}
    # start-up metrics
    t = np.array([700, 805, 790, 799, 801, 760, 759, 780, 780, 780, 810, 780], float)
    sm = startup_metrics(t, t - 1.0, np.full(12, 10.0), 10)
    assert sm["startup"]["n_steps_over_upper"] == 2 and sm["all"]["n_steps_over_upper"] == 3
    assert sm["startup"]["max_tmax_K"] == 805 and sm["all"]["max_tmax_K"] == 810 and sm["startup"]["pct_under_lower"] == 20.0
    assert sm["startup"]["rms_err1_K"] == 1.0
    # lock-step runner = batch-1 runner for the start-up MPC (history, rollout) and the start-up policy
    from lmpc.experiments import EVAL_PATHS
    from lmpc.models.loader import load_surrogate
    from lmpc.mpc.batch_runner import run_closed_loop_batch
    from lmpc.mpc.closed_loop import run_closed_loop, startup_mpc_controller
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    from lmpc.policy.o8 import startup_policy_controller
    cfg = _legacy_plant_cfg()
    N, Nh = 13, 5
    with tempfile.TemporaryDirectory() as d:
        pol = _policy(d)
        sh = load_surrogate(_rand_msdh(Path(d) / "m"))
        mk = [lambda: H.history_wrap(startup_mpc_controller(SurrogateMPC(sh, MPCConfig(delta=[5.0] * 5)), [30.0] * 5, S.K_SU),
                                     T0=cfg.T0),
              lambda: startup_policy_controller(pol, [5.0] * 5, [30.0] * 5, S.K_SU, T0=cfg.T0)]
        specs = [EVAL_PATHS["Vertical"], EVAL_PATHS["Diagonal"]]
        roll = [True, True]
        coords = [path_coords(p, N, Nh, cfg.dt_control, cfg.sigma) for p in specs]
        single = [run_closed_loop(mk[i](), Plant(cfg, specs[i], N + 12), coords[i], N, Nh, cfg.T0, cfg.dt_control,
                                  rollout=roll[i]) for i in range(2)]
        batch = run_closed_loop_batch([m() for m in mk], Plant(cfg, specs, N + 12), coords, N, Nh, cfg.T0, cfg.dt_control,
                                      [12.0] * 2, roll)
    for a, b in zip(single, batch):
        assert set(a) == set(b)
        for k in set(a) - {"wall_s", "ctrl_s", "plant_s", "rollout_s", "solve_s", "decide_s"}:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
        assert list(a["startup"]) == [True] * S.K_SU + [False] * (N - S.K_SU)
