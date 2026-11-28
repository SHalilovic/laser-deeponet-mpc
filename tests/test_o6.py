"""Tests of option O6 (R2.1 baselines: LSTM in the closed-loop MPC, information-matched TiDE offline).

P30 TiDE module: shapes and parameter count of the Revision 0 configuration, no coupling between samples,
    dropout only in training; training and reloading reproduce the predictions (the equality with darts'
    _TideModule is checked in verification/V6_O6_cpu_2026-11-20/check_tide_vs_darts.py)
P31 TiDE inputs: the horizon rows equal the MS-DeepONet inputs (branch rows U, look-ahead trunk Y[1:]) and the
    last look-back value equals Y[0]; no frame after the window start enters (changing frames[j+1:] changes
    nothing); pre-start padding with T0, zero power and the laser at rest
P32 LSTM in the NLP: CasADi function = PyTorch (outputs and Jacobians) for a random LSTM and, if present, the
    G4 LSTMs; the MPC solves with the LSTM
P33 O6 job lists: 3 LSTM controllers x 8 calibration scans per round, 18 Table 2 and 92 family runs, the 46 v3
    family runs (seeds 1-2) equal gate G7's cornerdelta jobs; TiDE grid and training protocol as pre-registered
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.data.windows import DT, build_windows      # noqa: E402
from lmpc.models import tide as T                    # noqa: E402

T0 = 293.15


def _run(N=60, nx=40, ny=30, seed=0):
    rng = np.random.default_rng(seed)
    x_pix, y_pix = np.linspace(-2e-3, 2e-3, nx), np.linspace(-1.5e-3, 1.5e-3, ny)
    t = np.arange(N)
    pos = np.column_stack([-1.5e-3 + 2.5e-5 * t, 0.4e-3 * np.sin(t / 9.0)])
    frames = T0 + rng.uniform(0, 600, (N, nx, ny))
    return dict(power=rng.uniform(0, 20, N), positions=pos, frames=frames, tmax=frames.reshape(N, -1).max(1),
                x_pix=x_pix, y_pix=y_pix)


def test_P30_tide_module():
    torch.manual_seed(0)
    xs, cs = torch.randn(64, 15, dtype=torch.float64), torch.randn(64, 20, 6, dtype=torch.float64)
    c2 = cs + torch.randn_like(cs)
    rev0 = T.TiDE(15, 5, **dict(T.TIDE_SPEC, use_layer_norm=True)).double().eval()
    with torch.no_grad():                         # Revision 0 configuration: the covariates have no effect
        assert torch.equal(rev0(xs, cs), rev0(xs, c2))
        lin = rev0(xs, cs) - rev0.lookback_skip(xs[:, None, :])[:, 0, :]
        assert float((lin - lin[0]).abs().max()) < 1e-12               # constant + linear look-back
    m = T.TiDE(15, 5, **T.TIDE_SPEC).double()
    assert T.TIDE_SPEC["use_layer_norm"] is False
    assert sum(p.numel() for p in m.parameters()) == 180262            # = darts _TideModule, L = 15, no layer norm
    with torch.no_grad():
        assert float((m.eval()(xs, cs) - m(xs, c2)).abs().max()) > 1e-3   # the covariates enter
    x, c = torch.randn(7, 15, dtype=torch.float64), torch.randn(7, 20, 6, dtype=torch.float64)
    m.eval()
    with torch.no_grad():
        y = m(x, c)
        assert y.shape == (7, 5)
        assert torch.allclose(m(x[2:3], c[2:3]), y[2:3], atol=1e-12)      # samples are independent
        assert torch.equal(m(x, c), y)                                     # no dropout in eval
    m.train()
    with torch.no_grad():
        assert not torch.equal(m(x, c), y)                                 # dropout in training
    # training and reloading (tiny synthetic data, 2 epochs)
    rng = np.random.default_rng(0)
    n = 300
    data = dict(XLB=rng.normal(800, 30, (n, 20)), COV=rng.normal(0, 1, (n, 25, 6)), S=rng.normal(800, 30, (n, 5)),
                run=np.repeat(np.arange(10), 30))
    with tempfile.TemporaryDirectory() as d:
        meta = T.train_tide(data, list(range(8)), [8, 9], 10, d, seed=0, device="cpu",
                            train_cfg=dict(max_epochs=2), log_every=0)
        assert meta["spec"]["L"] == 10 and meta["epochs_run"] == 2
        sur = T.TiDESurrogate(d)
        p = sur.predict(data["XLB"][:, -10:], data["COV"][:, -15:])
        val = data["run"] >= 8
        rmse = float(np.sqrt(np.mean((p[val] - data["S"][val]) ** 2)))
        assert abs(rmse - meta["metrics"]["val"]["rmse_horizon_K"]) < 1e-3


def test_P31_tide_inputs_no_leak():
    r = _run()
    N, Nh, L = len(r["tmax"]), 5, 15
    anchors = np.arange(0, N - Nh)
    X, C, S = T.tide_inputs(r, anchors, L, Nh, T0)
    W = build_windows(r["power"], r["positions"], r["frames"], r["tmax"], r["x_pix"], r["y_pix"], Nh=Nh, trunk="temps")
    assert np.array_equal(W["anchor"], anchors)
    assert np.abs(C[:, L:, :5] - W["U"]).max() == 0.0
    assert np.abs(C[:, L:, 5] - W["Y"][:, 1:]).max() == 0.0
    assert np.abs(X[:, -1] - W["Y"][:, 0]).max() == 0.0 and np.abs(S - W["S"]).max() == 0.0
    for j in (0, 3, 14, 30, N - Nh - 1):                                   # frames after j do not enter window j
        r2 = dict(r, frames=r["frames"].copy())
        r2["frames"][j + 1:] += 1000.0
        X2, C2, _ = T.tide_inputs(r2, [j], L, Nh, T0)
        assert np.array_equal(X2, X[j:j + 1]) and np.array_equal(C2, C[j:j + 1])
    # look-back rows n <= j: power, start point, velocity, past-frame preheat
    j = 30
    n = np.arange(j - L + 1, j + 1)
    assert np.array_equal(C[j, :L, 0], r["power"][n])
    assert np.allclose(C[j, :L, 1:3], r["positions"][n - 1]) and np.allclose(C[j, :L, 3:5], (r["positions"][n] - r["positions"][n - 1]) / DT)
    # padding before the start
    j = 3
    pad = L - (j + 1)
    assert np.all(X[j, :pad] == T0) and np.all(C[j, :pad, 0] == 0.0) and np.all(C[j, :pad, 5] == T0)
    assert np.all(C[j, :pad, 3:5] == 0.0) and np.allclose(C[j, :pad, 1:3], r["positions"][0] - (r["positions"][1] - r["positions"][0]))
    assert C[j, pad, 5] == T0                                               # n = 0: the initial field


def _lstm_surrogates():
    from lmpc.models.deeponet import build_model
    from lmpc.models.store import Surrogate, save_model
    torch.manual_seed(0)
    spec = dict(kind="lstm", hidden=32, layers=2, trunk="temps", horizon=5, branch_dim=5, trunk_dim=6)
    model = build_model(spec)
    rng = np.random.default_rng(1)
    norm = dict(u_mean=rng.normal(0, 1, 5), u_std=rng.uniform(0.5, 2, 5), y_mean=rng.normal(700, 50, 6),
                y_std=rng.uniform(20, 80, 6), s_mean=rng.normal(780, 10, 5), s_std=rng.uniform(20, 60, 5))
    d = Path(tempfile.mkdtemp()) / "lstm_rand"
    save_model(d, model, spec, norm, dict(status="done"))
    out = [Surrogate(d)]
    for s in range(3):
        if (ROOT / "models" / f"lstm_s{s}" / "model.pth").exists():
            out.append(Surrogate(ROOT / "models" / f"lstm_s{s}"))
    return out


def test_P32_lstm_in_the_nlp():
    from lmpc.mpc.casadi_export import export_check
    from lmpc.mpc.controller import MPCConfig, SurrogateMPC
    rng = np.random.default_rng(2)
    n = 200
    U = np.concatenate([rng.uniform(0, 20, (n, 5, 1)), rng.uniform(-2e-3, 2e-3, (n, 5, 2)), rng.uniform(-0.3, 0.3, (n, 5, 2))], -1)
    Y = rng.uniform(500, 900, (n, 6))
    surs = _lstm_surrogates()
    for sur in surs:
        r = export_check(sur, U, Y, n_grad=20)
        assert r["max_abs_output_diff_K"] < 1e-9 and r["max_rel_jacobian_diff"] < 1e-9, (sur.folder, r)
    wf = ROOT / "data" / "windows" / "S1_Nh5_temps.npz"
    if len(surs) == 1 or not wf.exists():
        pytest.skip("G4 LSTMs or S1 windows not present (model and data archives, see README): MPC solve part skipped")
    with np.load(wf) as z:                                               # real states, the G4 LSTM of seed 0
        W = {k: z[k][::997][:10] for k in ("U", "Y", "p_prev")}
    mpc = SurrogateMPC(surs[1], MPCConfig(delta=[16.0] * 5))
    ok = sum(bool(mpc.solve(W["Y"][i], W["U"][i][:, 1:].reshape(-1), float(W["p_prev"][i]))["success"]) for i in range(10))
    assert ok >= 9


def test_P33_o6_jobs_and_protocol():
    from lmpc import options as O
    from lmpc.experiments import g7_jobs
    from lmpc.models.train import TRAIN_DEFAULTS
    from lmpc.mpc import calib_opt as CO
    assert O.OPTIONS["O6"]["controllers"] == {f"lstm_s{s}": dict(model=f"lstm_s{s}", mode="constant") for s in range(3)}
    assert len(CO.cal_jobs("O6", 0)) == 3 * 8
    t2, fam, v3f = O.table2_jobs("O6"), O.family_jobs("O6"), O.v3fam_jobs()
    assert len(t2) == 3 * 3 * 2 and len(fam) == 23 * 3 + 23 and len(v3f) == 23 * 2       # no margin: seed 0 only
    ref = [j for j in g7_jobs(seeds=(1, 2)) if "__cornerdelta_s" in j["id"]]
    assert v3f == ref and all(j["delta"] == "cal" and j["model"] in ("main_corner_s1", "main_corner_s2") for j in v3f)
    assert len({j["id"] for j in t2 + fam}) == len(t2) + len(fam)
    for opt, n2, nf in (("O1", 30, 46), ("O2", 9, 69), ("O3", 30, 46), ("O4", 6, 46)):   # earlier options unchanged
        assert (len(O.table2_jobs(opt)), len(O.family_jobs(opt))) == (n2, nf), opt
    assert T.L_GRID == (10, 15, 20) and T.SEEDS == (0, 1, 2)
    assert T.TIDE_SPEC == dict(num_encoder_layers=2, num_decoder_layers=2, decoder_output_dim=16, hidden_size=128,
                               temporal_width_future=4, temporal_decoder_hidden=64, use_layer_norm=False, dropout=0.1)
    assert TRAIN_DEFAULTS == dict(lr=1e-3, weight_decay=1e-5, batch=1024, plateau_factor=0.5, plateau_patience=100,
                                  max_epochs=5000, patience=300, min_delta=1e-7)
