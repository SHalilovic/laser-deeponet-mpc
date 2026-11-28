"""Tests of option O5 (learned policy on the O2 ensemble; lmpc/policy/ensemble_policy.py, lmpc/policy/o5.py).

P26 batched ensemble: member predictions equal Surrogate.predict, the mean equals EnsembleSurrogate (O2),
    the folded evaluation of scaled plans (first layer affine in P, trunk folded into the last branch
    layer) equals the plain forward pass, and gradients w.r.t. the plan equal the mean member gradients
P27 filters: grid = two_stage = bisect = the v3 filter code on the ensemble (lambda), chunked = unchunked
    (memory fix of 19 Nov), lambda = 1 iff the plan
    meets the bound, filtered plans meet the bound when lambda > 0; the deployed module equals the filter
    functions in eager, TorchScript and ONNX Runtime (float32)
P28 controller in closed loop (coarse Rev0 solver, hairpin): applied power = deployed float64 decision
    recomputed from the logged states, P_plan = lambda P_raw, T_pred = ensemble prediction of the applied plan,
    bound met when lambda > 0; no-filter runs apply the raw plan; DPC training and the state-aggregation
    rollout run with the ensemble and the grid filter
P29 protocol: the evaluation list is the v3 G9 list (87 runs, kind ens_policy, O2 margins); the training
    constants equal scripts/g9_policy.py; the O2 margins come from the converged O2 calibration file
"""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.policy import o5 as C                                        # noqa: E402
from lmpc.policy.ensemble_policy import (FILTERS, BatchedEnsemble,     # noqa: E402
                                         DeployedController, grid_filter)

if not C.MARGIN_FILE.exists():
    pytest.skip("data_o5/O2C_delta.json missing (data archive, see README)", allow_module_level=True)
HAVE_CORNER = all((ROOT / "models" / m / "model.pth").exists() for m in C.MEMBERS)
need_corner = pytest.mark.skipif(not HAVE_CORNER, reason="models/main_corner_s0..s4 missing (model archive, see README)")
UB = np.asarray(C.o2_margins())


def _members():
    from lmpc.models.store import Surrogate
    return [Surrogate(ROOT / "models" / m) for m in C.MEMBERS]


def _states(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = np.column_stack([rng.uniform(650, 950, n)] + [rng.uniform(350, 950, n) for _ in range(5)])
    rows = np.stack([np.column_stack([rng.uniform(-3e-3, 3e-3, 5), rng.uniform(-1.5e-3, 1.5e-3, 5),
                                      rng.uniform(-.3, .3, 5), rng.uniform(-.3, .3, 5)]) for _ in range(n)])
    P = rng.uniform(0, 20, (n, 5))
    return y, rows, P


def _t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float64)


@need_corner
def test_P26_batched_ensemble_exact():
    from lmpc.models.ensemble import EnsembleSurrogate
    mem = _members()
    ens = BatchedEnsemble(mem)
    y, rows, P = _states()
    U = np.concatenate([P[:, :, None], rows], -1)
    with torch.no_grad():
        Mt = ens.members_t(_t(U), _t(y)).numpy()
    for m, s in zip(mem, Mt):
        assert np.abs(s - m.predict(U, y)).max() < 1e-9
    assert np.abs(ens.predict(U, y) - EnsembleSurrogate(mem).predict(U, y)).max() < 1e-9
    lam = torch.tensor([0.0, 0.0625, 0.37, 0.9375, 1.0], dtype=torch.float64)
    with torch.no_grad():
        Tf = ens.eval_scaled(ens.prepare(_t(y), _t(rows)), ens.plan_AP(_t(P)), lam).numpy()
        Tg = ens.eval_scaled(ens.prepare(_t(y), _t(rows)), ens.plan_AP(_t(P)), _t(np.tile([0.5], (len(y), 1)))).numpy()
    for k, l in enumerate(lam.tolist()):
        Ul = np.concatenate([(l * P)[:, :, None], rows], -1)
        assert np.abs(Tf[:, k] - ens.predict(Ul, y)).max() < 1e-9
    assert np.abs(Tg[:, 0] - ens.predict(np.concatenate([(0.5 * P)[:, :, None], rows], -1), y)).max() < 1e-9
    Pt = _t(P[:20]).requires_grad_(True)
    g, = torch.autograd.grad(ens.forward_t(torch.cat([Pt.unsqueeze(-1), _t(rows[:20])], -1), _t(y[:20])).sum(), Pt)
    gm = 0
    for m in mem:
        Pm = _t(P[:20]).requires_grad_(True)
        gm = gm + torch.autograd.grad(m.forward_t(torch.cat([Pm.unsqueeze(-1), _t(rows[:20])], -1), _t(y[:20])).sum(), Pm)[0]
    assert (g - gm / len(mem)).abs().max() < 1e-9


@need_corner
def test_P27_filters_and_deployed_module():
    from lmpc.mpc.margins import upper_bounds
    from lmpc.policy.policy import Features, PolicyNet, safety_filter
    ens = BatchedEnsemble(_members())
    y, rows, P = _states(400, seed=1)
    ub = _t(upper_bounds(800.0, list(UB), 5))
    y, rows, P = _t(y), _t(rows), _t(P)
    with torch.no_grad():
        out = {k: f(ens, P, y, rows, ub) for k, f in FILTERS.items()}
        Pv, lv, Tv = safety_filter(ens, P, y, rows, ub)
        T1 = ens.forward_t(torch.cat([P.unsqueeze(-1), rows], -1), y)
    lg = out["grid"][1]
    assert len(torch.unique(lg)) > 8                                     # the states exercise the filter
    assert torch.equal(out["bisect"][1], lv)                             # same algorithm as the v3 code
    lam_all = torch.arange(17, dtype=torch.float64) / 16
    with torch.no_grad():
        feas = (ens.eval_scaled(ens.prepare(y, rows), ens.plan_AP(P), lam_all) <= ub).all(-1)[:, 1:]   # j = 1..16
    nfeas = feas.sum(1)
    prefix = torch.tensor([torch.equal(feas[i], torch.arange(16) < nfeas[i]) for i in range(len(y))])
    assert prefix.float().mean() > 0.95                                  # monotone in lambda for almost all states
    for k in ("two_stage", "bisect"):                                    # equal wherever feasibility is monotone
        assert torch.equal(lg[prefix], out[k][1][prefix]), k
    j = (lg * 16).round().long()
    assert bool(((j == 0) | feas[torch.arange(len(y)), (j - 1).clamp(min=0)]).all())   # grid lambda checked feasible
    assert bool((lg >= out["bisect"][1]).all())
    j2 = (out["two_stage"][1] * 16).round().long()
    assert bool(((j2 == 0) | feas[torch.arange(len(y)), (j2 - 1).clamp(min=0)]).all())
    assert torch.equal(lg == 1.0, (T1 <= ub).all(1))
    for k, (Pf, lam, Tf) in out.items():
        assert torch.allclose(Pf, P * lam[:, None], atol=0, rtol=0)
        pos = lam > 0
        assert bool((Tf[pos] <= ub + 1e-9).all())
        Tc = ens.forward_t(torch.cat([Pf.unsqueeze(-1), rows], -1), y)
        assert (Tc - Tf).abs().max() < 1e-9
    import lmpc.policy.ensemble_policy as EP                         # chunking (fix 19 Nov): same result
    keep = EP.FILTER_CHUNK
    try:
        EP.FILTER_CHUNK = 64
        with torch.no_grad():
            for k, f in FILTERS.items():
                a, b = f(ens, P, y, rows, ub), f.unchunked(ens, P, y, rows, ub)
                assert all(torch.equal(u, v) for u, v in zip(a, b)), k
    finally:
        EP.FILTER_CHUNK = keep
    torch.manual_seed(0)
    feats = Features(ens)
    net = PolicyNet(feats.dim, 5).double()
    pp = _t(np.full(len(y), 12.0))
    with torch.no_grad():
        Praw = net(feats(y, rows, pp))
        for filt in ("grid", "two_stage", "bisect", "none"):
            m = DeployedController(feats, net, ens, ub.numpy(), filt).eval()
            P0, Pl, lam = m(y, rows, pp)
            if filt == "none":
                assert torch.equal(Pl, Praw)
            else:
                ref = FILTERS[filt](ens, Praw, y, rows, ub)
                assert torch.equal(Pl, ref[0]) and torch.equal(lam, ref[1])
            assert torch.equal(P0, Pl[:, 0])
    # float32 deployment: eager, TorchScript and ONNX Runtime give the same applied power (batch 1)
    import copy
    e32 = copy.deepcopy(ens).float()
    m32 = DeployedController(copy.deepcopy(feats).float(), copy.deepcopy(net).float(), e32, ub.numpy(), "grid").eval()
    X = [(y[i:i + 1].float(), rows[i:i + 1].float(), pp[i:i + 1].float()) for i in range(40)]
    with torch.no_grad():
        ts = torch.jit.trace(m32, X[0], check_trace=False)
        ref = [float(m32(*x)[0][0]) for x in X]
        assert max(abs(float(ts(*x)[0][0]) - r) for x, r in zip(X, ref)) < 1e-5
        P64 = grid_filter(ens, Praw, y, rows, ub)[0][:, 0]                 # float64 decision of the same policy
        assert max(abs(r - float(P64[i])) for i, r in enumerate(ref)) < 1e-2
    try:
        import onnxruntime as ort
    except ImportError:
        pytest.skip("onnxruntime not installed (ONNX part)")
    import tempfile
    f = Path(tempfile.mkdtemp()) / "grid.onnx"
    torch.onnx.export(m32, X[0], f, input_names=["y", "rows", "p_prev"], dynamo=False, opset_version=17)
    s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    on = [float(s.run(None, {"y": x[0].numpy(), "rows": x[1].numpy(), "p_prev": x[2].numpy()})[0][0]) for x in X]
    assert max(abs(a - b) for a, b in zip(on, ref)) < 1e-3


@need_corner
def test_P28_closed_loop_controller_and_training():
    from lmpc.mpc.closed_loop import run_closed_loop
    from lmpc.mpc.margins import upper_bounds
    from lmpc.mpc.plant import Plant, path_coords
    from lmpc.policy.dpc import rollout_batch, train_dpc
    from lmpc.policy.policy import Features, PolicyNet
    from lmpc.solver import SolverConfig
    ens = BatchedEnsemble(_members())
    torch.manual_seed(3)
    feats = Features(ens)
    net = PolicyNet(feats.dim, 5).double()
    with torch.no_grad():                                            # a policy that asks for high power: filter active
        net.net[-1].bias.fill_(2.0)
    delta = list(UB)
    ub = upper_bounds(800.0, delta, 5)
    pol = dict(sur=ens, feats=feats, net=net, meta=dict(members=C.MEMBERS, width=128, depth=3, delta_K=delta))
    cfg = SolverConfig.legacy(Lx=0.008, Ly=0.004, Lz=0.0008)
    spec = {"kind": "polyline", "x": [-2e-3, -1.4e-3, -1.4e-3, -2.2e-3], "y": [0.0, 0.0, 0.1e-3, 0.1e-3]}
    N = 30
    coords = path_coords(spec, N, 5, cfg.dt_control)
    for use_filter in (True, False):
        plant = Plant(cfg, spec, N + 12)
        log = run_closed_loop(C.ens_policy_controller(pol, delta, use_filter=use_filter), plant, coords, N, 5, cfg.T0,
                              cfg.dt_control)
        pp = np.concatenate([[12.0], log["P"][:-1]])
        if use_filter:
            m = DeployedController(feats, net, ens, ub, "grid").eval()
            with torch.no_grad():
                P0, Pl, lam = m(_t(log["y"]), _t(log["rows"]), _t(pp))
            assert np.abs(P0.numpy() - log["P"]).max() < 1e-12
            assert np.abs(Pl.numpy() - log["P_plan"]).max() < 1e-12
            assert np.abs(lam.numpy() - log["lam"]).max() == 0.0
            assert (log["lam"] < 1).any()
            pos = log["lam"] > 0
            assert np.all(log["T_pred"][pos] <= ub + 1e-9)
        else:
            assert np.array_equal(log["P_plan"], log["P_raw"]) and np.all(log["lam"] == 1.0)
        assert np.allclose(log["P_plan"], log["P_raw"] * log["lam"][:, None], atol=1e-12, rtol=0)
        T = ens.predict(np.concatenate([log["P_plan"][:, :, None], log["rows"]], -1), log["y"])
        assert np.abs(T - log["T_pred"]).max() < 1e-9 and np.abs(T[:, 0] - log["T_pred1"]).max() < 1e-9
    # DPC training and the aggregation rollout with the ensemble and the grid filter
    y, rows, P = _states(256, seed=2)
    S = dict(y=y, rows=rows, p_prev=P[:, 0])
    f2, n2, info = train_dpc(ens, S, S, delta, 1e5, seed=0, device="cpu", cfg=dict(epochs=2, batch=128), log_every=0)
    assert np.isfinite(info["wall_s"])
    plant = Plant(cfg, [spec, spec], 8 + 12)
    st, tr = rollout_batch(ens, f2, n2, plant, [spec, spec], 8, delta, "cpu", filter_fn=grid_filter)
    assert st["y"].shape == (16, 6) and st["rows"].shape == (16, 5, 4) and tr["truth"].shape == (2, 8)


def test_P29_protocol_and_jobs():
    from lmpc.experiments import g9_eval_jobs
    jobs = C.all_eval_jobs()
    assert len(jobs) == 3 * (6 + 23) == 87 and len({j["id"] for j in jobs}) == 87
    assert all(j["kind"] == "ens_policy" and j["delta"] == "o2ens" for j in jobs)
    v3 = g9_eval_jobs([f"pol_s{s}" for s in range(3)])
    key = lambda j: (j["id"].replace("epol_", "pol_"), j["path_name"], j["n_sim"], j["filter"], str(j["path"]))
    assert sorted(map(key, jobs)) == sorted(map(key, v3))
    spec = importlib.util.spec_from_file_location("g9", ROOT / "scripts" / "g9_policy.py")
    src = (ROOT / "scripts" / "g9_policy.py").read_text()
    g9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g9)
    assert g9.W_H_CANDIDATES == C.W_H_CANDIDATES and g9.VIOL_TARGET == C.VIOL_TARGET
    assert g9.S5_SEED == C.S5_SEED and g9.S5_RATIOS == C.S5_RATIOS
    for k, flag in (("rounds", "--rounds"), ("paths", "--paths"), ("batch", "--batch"), ("n_sim", "--n-sim"),
                    ("epochs0", "--epochs0"), ("epochs_round", "--epochs-round")):
        m = re.search(rf'"{flag}", type=int, default=(\d+)', src)
        assert m and int(m.group(1)) == C.TRAIN[k], k
    import json
    d = json.loads(C.MARGIN_FILE.read_text())
    assert d["option"] == "O2" and d["converged"] and C.o2_margins() == d["models"]["ens"]["delta_K"]
    assert len(C.o2_margins()) == 5 and all(10 < v < 25 for v in C.o2_margins())
    from lmpc import options as O
    assert O.OPTIONS["O5"]["table2"] == [] and {"O1", "O2", "O3", "O4", "O5"} <= set(O.OPTIONS)
