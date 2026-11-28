"""Tests of option O4 (learned, path-dependent margins; lmpc/mpc/learned_margin.py).

P22 margin rule: numpy networks equal torch networks with the same weights; m = max(floor, max(0, q + c));
    re-entry distance on hand-checked paths; shipped networks: training data contain calibration scans
    only, training and conformal scans are disjoint, c0 and the conformal-scan check reproduce from the
    stored data; floor = deployed O2 'ens' margins
P23 per-solve margin vector: solve(margin=m) gives the plan of an NLP built with delta = m (same start
    point), and the solution meets T_hat_i <= T_upper - m_i
P24 closed loop with the learned-margin controller (variants A and B): logged margin = max(floor,
    max(0, qhat + c)), qhat and the re-entry distance recomputed from the logged rows, y and coords,
    hard bound met at every solved step, metrics and coverage use the per-step margins
P25 O4 jobs and calibration: 6 calibration runs per round (2 controllers x 3 conformal scans) with c0 in
    round 0, 6 Table 2 and 46 family runs with margins only; learned-mode calibration = conformal 95 %
    quantile of u - qhat on the conformal scans; deployed rule; option lists of O1-O3 unchanged
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.mpc import learned_margin as LM          # noqa: E402
from lmpc.solver import SolverConfig               # noqa: E402

LEG = ROOT / "legacy"
HAVE_NETS = all((LM.margin_folder(ROOT, v) / "meta.json").exists() for v in "AB")


def _rev0_sur():
    from lmpc.models.store import Surrogate
    return Surrogate.from_legacy(LEG / "models" / "ms_deeponet_laser_lookahead_trunk_cornerrich.pth",
                                 LEG / "models" / "normalization_params_lookahead_trunk_cornerrich.npz")


def _state(seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[rng.uniform(750, 795), rng.uniform(650, 780, 5)]
    rows = np.column_stack([np.linspace(-1e-3, -1e-3 + 4 * 37.5e-6, 5), np.full(5, -1e-3), np.full(5, 0.3), np.zeros(5)])
    return y, rows.reshape(-1), float(rng.uniform(8, 14))


@pytest.mark.skipif(not HAVE_NETS, reason="margin networks not in this folder")
def test_P22_margin_rule_and_networks():
    from lmpc.mpc.calibrate import CAL_PATHS, conformal_quantile
    for v in "AB":
        f = LM.margin_folder(ROOT, v)
        meta = json.loads((f / "meta.json").read_text())
        lm = LM.LearnedMargin(f, c=meta["c0"])
        rng = np.random.default_rng(1)
        X = lm.x_mean + lm.x_std * rng.normal(size=(50, meta["input_dim"]))
        for s, net in zip(meta["seeds"], lm.nets):
            w = np.load(f / f"net_s{s}.npz")
            tn = torch.nn.Sequential(torch.nn.Linear(meta["input_dim"], meta["width"]), torch.nn.SiLU(),
                                     torch.nn.Linear(meta["width"], meta["width"]), torch.nn.SiLU(),
                                     torch.nn.Linear(meta["width"], 5)).double()
            lin = [m for m in tn if isinstance(m, torch.nn.Linear)]
            with torch.no_grad():
                for i, l in enumerate(lin):
                    l.weight.copy_(torch.tensor(w[f"W{i}"].T)); l.bias.copy_(torch.tensor(w[f"b{i}"]))
                ref = tn(torch.tensor((X - lm.x_mean) / lm.x_std)).numpy()
            assert np.abs(net(X) - ref).max() < 1e-10
        q = lm.qhat(X)
        assert np.array_equal(lm.margin_from_q(q), np.maximum(lm.floor, np.maximum(0.0, q + np.asarray(meta["c0"]))))
        # shipped data and c0
        d = dict(np.load(ROOT / "data_o4" / "margin_data.npz"))
        assert set(d["scan"].tolist()) <= set(CAL_PATHS) and not set(LM.TRAIN_SCANS) & set(LM.CONF_SCANS)
        assert set(LM.TRAIN_SCANS) | set(LM.CONF_SCANS) == set(CAL_PATHS)
        cf = np.isin(d["scan"], LM.CONF_SCANS)
        Xd = LM.features_batch(d["rows"], d["y"], v, d["reentry"])
        qd = lm.qhat(Xd[cf])
        c0 = [conformal_quantile(d["u"][cf, i] - qd[:, i]) for i in range(5)]
        assert np.allclose(c0, meta["c0"], atol=1e-9)
        assert meta["n_train"] == int(np.isin(d["scan"], LM.TRAIN_SCANS).sum()) and meta["n_conformal"] == int(cf.sum())
        o2 = json.loads((ROOT / "data_o4" / "O2C_delta.json").read_text())["models"]["ens"]["delta_K"]
        assert np.allclose(meta["floor_K"], o2, atol=0)
    # re-entry distance
    t = np.arange(60) * 37.5e-6
    straight = np.column_stack([t - 1e-3, np.zeros_like(t)])
    rows = np.column_stack([straight[30:35], np.full((5, 2), 0.0)])
    assert LM.reentry_mm(rows, straight, 30) == pytest.approx(9 * 37.5e-3)        # nearest past point: k - 9
    assert LM.reentry_mm(rows, straight, 5) == LM.REENTRY_CAP_MM
    back = np.vstack([straight[:30], straight[29::-1] + [0.0, 0.1e-3]])          # retrace 0.1 mm beside
    rows_b = np.column_stack([back[40:45], np.zeros((5, 2))])
    assert LM.reentry_mm(rows_b, back, 40) == pytest.approx(0.1, abs=1e-9)
    with pytest.raises(ValueError):
        LM.features(rows, np.zeros(6), "B")


def test_P23_per_solve_margin():
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    sur = _rev0_sur()
    rng = np.random.default_rng(7)
    n_ok = 0
    for s in range(5):
        y, pv, pp = _state(s)
        m = rng.uniform(5, 30, 5)
        a_m = SurrogateMPC(sur, MPCConfig(delta=0.0))
        x0 = a_m.initial_guess(float(y[0]), pp)
        a = a_m.solve(y, pv, pp, x0=x0, margin=m)
        b = SurrogateMPC(sur, MPCConfig(delta=list(m))).solve(y, pv, pp, x0=x0)
        assert np.allclose(a["P_plan"], b["P_plan"], atol=1e-9) and np.allclose(a["T_pred"], b["T_pred"], atol=1e-9)
        if a["success"]:
            n_ok += 1
            assert bool(np.all(a["T_pred"] <= 800.0 - m + 1e-4))
        lbg, ubg = a_m.bounds(0.0, m)
        assert np.allclose(ubg[0::2], 800.0 - m) and ubg[1::2] == a_m.ubg[1::2] and lbg == a_m.lbg
    assert n_ok >= 3
    with pytest.raises(ValueError):
        SurrogateMPC(sur, MPCConfig()).bounds(0.0, [1.0, 2.0])


@pytest.mark.skipif(not HAVE_NETS, reason="margin networks not in this folder")
def test_P24_learned_controller_closed_loop():
    from lmpc.eval.cl_metrics import closed_loop_metrics, horizon_coverage
    from lmpc.mpc.closed_loop import learned_margin_controller, run_closed_loop
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    from lmpc.mpc.plant import Plant, path_coords
    sur = _rev0_sur()
    cfg = SolverConfig.legacy(Lx=0.008, Ly=0.004, Lz=0.0008)
    spec = {"kind": "polyline", "x": [-2e-3, -1.4e-3, -1.4e-3, -2.2e-3], "y": [0.0, 0.0, 0.1e-3, 0.1e-3]}   # hairpin
    N = 40
    for v in "AB":
        f = LM.margin_folder(ROOT, v)
        c = [1.0, -0.5, 0.0, 0.5, 2.0]
        lm = LM.LearnedMargin(f, c=c)
        coords = path_coords(spec, N, 5, cfg.dt_control)
        plant = Plant(cfg, spec, N + 12)
        mpc = SurrogateMPC(sur, MPCConfig(delta=0.0))
        log = run_closed_loop(learned_margin_controller(mpc, lm, coords), plant, coords, N, 5, cfg.T0, cfg.dt_control,
                              rollout=True)
        re = np.array([LM.reentry_mm(log["rows"][k], coords, k) for k in range(N)])
        assert np.array_equal(re, log["reentry_mm"])
        X = LM.features_batch(log["rows"], log["y"], v, re)
        q = lm.qhat(X)
        assert np.abs(q - log["qhat"]).max() < 1e-12
        assert np.abs(log["margin"] - np.maximum(lm.floor, np.maximum(0.0, q + np.asarray(c)))).max() < 1e-12
        ok = log["success"].astype(bool)
        assert ok.sum() >= N // 2
        assert np.all(log["T_pred"][ok] + log["margin"][ok] <= 800.0 + 1e-4)
        if v == "B":
            assert re.min() < 0.2 and re.max() == LM.REENTRY_CAP_MM            # the hairpin comes back 0.1 mm beside
        m = closed_loop_metrics(log["truth"], log["T_pred1"], log["P"], settle=10, margin1=log["margin"][:, 0])
        u1 = (log["truth"] - log["T_pred1"])[10:]
        assert m["residual"]["coverage_violation_frac"] == pytest.approx(np.mean(u1 > log["margin"][10:, 0]))
        h = horizon_coverage(log["T_roll"], log["T_pred"], log["margin"], settle=10)
        uu = (log["T_roll"] - log["T_pred"])[10:]
        assert np.allclose(h["violation_frac_per_step"], (uu > log["margin"][10:]).mean(0))


def test_P25_o4_jobs_and_calibration(tmp_path, monkeypatch):
    from lmpc import options as O
    from lmpc.common import write_json
    from lmpc.mpc import calib_opt as CO
    from lmpc.mpc import calibrate as C
    counts = {"O1": (30, 46), "O2": (9, 69), "O3": (30, 46), "O4": (6, 46)}
    for opt, (n2, nf) in counts.items():
        t2, fa = O.table2_jobs(opt), O.family_jobs(opt)
        assert len(t2) == n2 and len(fa) == nf and len({j["id"] for j in t2 + fa}) == n2 + nf
    for j in O.table2_jobs("O4") + O.family_jobs("O4"):
        assert j["learned"] == "optcal" and j["rollout"] and j["ensemble"] == O.CORNER and j["delta"] == 0.0
        assert "__margin" in j["id"]
    # calibration in a temporary workspace with synthetic logs and synthetic networks
    monkeypatch.setattr(CO, "ROOT", tmp_path)
    monkeypatch.setattr(O, "ROOT", tmp_path)
    floor = [10.0, 11.0, 12.0, 11.0, 10.0]
    for v, c0 in (("A", [0.5] * 5), ("B", [-0.5] * 5)):
        f = LM.margin_folder(tmp_path, v)
        f.mkdir(parents=True)
        (f / "meta.json").write_text(json.dumps(dict(variant=v, c0=c0, floor_K=floor)))
    jobs0 = CO.cal_jobs("O4", 0)
    assert len(jobs0) == 6 and {j["path_name"] for j in jobs0} == set(LM.CONF_SCANS)
    assert all(j["learned"] == ([0.5] * 5 if j["controller"] == "ensL" else [-0.5] * 5) for j in jobs0)
    rng = np.random.default_rng(0)
    gate = "O4C"
    for name in ("ensL", "ensLR"):
        for p in LM.CONF_SCANS:
            jid = CO.job_id(0, name, p)
            n = 50
            T_pred = rng.normal(780, 5, (n, 5)); qh = rng.uniform(5, 25, (n, 5))
            T_roll = T_pred + qh * rng.normal(0, 0.6, (n, 5))
            mg = np.maximum(np.asarray(floor), np.maximum(0, qh + 0.5))
            (tmp_path / "runs" / gate).mkdir(parents=True, exist_ok=True)
            np.savez(tmp_path / "runs" / gate / f"{jid}.npz", T_pred=T_pred, T_roll=T_roll, truth=T_roll[:, 0].copy(), qhat=qh,
                     margin=mg)
            write_json(tmp_path / "results" / gate / "runs" / f"{jid}.json",
                       dict(delta_K=0.0, sd_scale=None, learned=dict(c=jobs0[0]["learned"]),
                            metrics=dict(constraint=dict(max_tmax_K=0, n_steps_over_upper=0, pct_under_lower=0),
                                         control_effort=dict(mean_power_W=0), timing={})))
    s = CO.summarize("O4", 0, "ensL", settle=2)
    per_u, per_s, _, _ = CO.load("O4", 0, "ensL", settle=2)
    assert set(per_u) == set(LM.CONF_SCANS)
    U = np.concatenate([per_u[p] for p in LM.CONF_SCANS]); Q = np.concatenate([per_s[p] for p in LM.CONF_SCANS])
    assert np.allclose(s["c_next"], [C.conformal_quantile((U - Q)[:, i]) for i in range(5)])
    Mn = np.maximum(np.asarray(floor), np.maximum(0, Q + np.asarray(s["c_next"])))
    assert np.isclose(s["joint_coverage_of_c_next"], np.mean((U <= Mn).all(1)))
    assert s["c_used"] == [0.5] * 5 and np.isclose(s["change_K"], np.max(np.abs(np.asarray(s["c_next"]) - 0.5)))
    write_json(CO.round_file("O4", 0), dict(round=0, models={"ensL": dict(s, mode="learned"),
                                                            "ensLR": dict(CO.summarize("O4", 0, "ensLR", settle=2), mode="learned")},
                                            converged=False, final=False))
    m1 = CO.margins_for_round("O4", 1)
    assert m1["ensL"]["learned"] == [float(v) for v in s["c_next"]] and m1["ensL"]["delta"] == 0.0
    assert all(j["learned"] == m1[j["controller"]]["learned"] for j in CO.cal_jobs("O4", 1))
    last = dict(round=2, converged=False, models=dict(a=dict(mode="learned", c_used=[2.0, -1.0], c_next=[1.0, 0.5],
                                                             floor_K=[3.0, 3.0], variant="A")))
    assert CO.deployed(last, "a") == dict(delta_K=[0.0, 0.0], c=[2.0, 0.5], floor_K=[3.0, 3.0], variant="A")
    last["converged"] = True
    assert CO.deployed(last, "a")["c"] == [1.0, 0.5]
