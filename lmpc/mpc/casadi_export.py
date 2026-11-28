"""Trained surrogate -> CasADi function (embedding in the NLP, Sec. 4.1).

Activations:
  silu : x * sigmoid(x), with sigmoid(x) = (1 + tanh(x / 2)) / 2 (finite for all x, and so
         are its derivatives, unlike 1 / (1 + exp(-x)) for large negative x)
  gelu : x (1 + erf(x / sqrt 2)) / 2 (exact form, as torch.nn.GELU())
  tanh : tanh(x)
  relu : the smooth algebraic ReLU of Revision 0, (z + sqrt(z^2 + eps)) / 2 with eps = 1e-6,
         kept only for the ReLU comparison model (R2.5)
The graph is built with MX and dense matrix products, as in Revision 0.
TiDE (option O7): the trained network with its exact ReLU, max(z, 0) (ca.fmax): the NLP uses the same
function as the offline evaluation; IPOPT then works with a piecewise smooth constraint (solve
success rates are reported).
"""
from __future__ import annotations

import casadi as ca
import numpy as np

SMOOTH_RELU_EPS = 1e-6


def activation(z, act: str):
    if act == "silu":
        return z * (0.5 * (1.0 + ca.tanh(0.5 * z)))
    if act == "gelu":
        return 0.5 * z * (1.0 + ca.erf(z / np.sqrt(2.0)))
    if act == "tanh":
        return ca.tanh(z)
    if act == "relu":
        return 0.5 * (z + ca.sqrt(z ** 2 + SMOOTH_RELU_EPS))
    raise ValueError(act)


def _mlp(x, sd, prefix, act, n_layers):
    out = x
    for i in range(n_layers):
        w = sd[f"{prefix}.{2 * i}.weight"].detach().cpu().numpy().astype(float)
        b = sd[f"{prefix}.{2 * i}.bias"].detach().cpu().numpy().astype(float)
        z = ca.mtimes(ca.MX(w), out) + ca.MX(b).reshape((-1, 1))
        if i < n_layers - 1:
            out = activation(z, act)
        else:
            out = z
    return out


def _col(v):
    return ca.MX(np.asarray(v, dtype=float)).reshape((-1, 1))


def _sigmoid(z):
    return 0.5 * (1.0 + ca.tanh(0.5 * z))            # = 1 / (1 + exp(-z)), finite for all z


def _lstm_predictor(sur) -> ca.Function:
    """The LSTM baseline (lmpc/models/deeponet.py LSTMBaseline) unrolled over the horizon (v4 option O6):
    y -> (h0, c0) of every layer by the linear encoders; per step i the standardized row u_i passes the
    stacked LSTM cells (torch gate order i, f, g, o; c = f c + i g, h = o tanh(c)); the head
    Linear-tanh-Linear maps the top-layer h to s_i; T_i = s_i s_std_i + s_mean_i."""
    sd = {k: v.detach().cpu().numpy().astype(float) for k, v in sur.model.state_dict().items()}
    nm = sur.norm
    H, L, Nh = int(sur.model.hidden), int(sur.model.layers), sur.Nh
    u = ca.MX.sym("u", Nh * 5)
    y = ca.MX.sym("y", int(sur.spec["trunk_dim"]))
    yn = (y - _col(nm["y_mean"])) / _col(nm["y_std"])
    h0 = ca.mtimes(ca.MX(sd["enc_h.weight"]), yn) + _col(sd["enc_h.bias"])
    c0 = ca.mtimes(ca.MX(sd["enc_c.weight"]), yn) + _col(sd["enc_c.bias"])
    h = [h0[l * H:(l + 1) * H] for l in range(L)]
    c = [c0[l * H:(l + 1) * H] for l in range(L)]
    W1, b1, W2, b2 = (ca.MX(sd["head.0.weight"]), _col(sd["head.0.bias"]), ca.MX(sd["head.2.weight"]),
                      _col(sd["head.2.bias"]))
    um, us = _col(np.asarray(nm["u_mean"]).reshape(-1)), _col(np.asarray(nm["u_std"]).reshape(-1))
    outs = []
    for i in range(Nh):
        x = (u[5 * i:5 * i + 5] - um) / us
        for l in range(L):
            g = (ca.mtimes(ca.MX(sd[f"lstm.weight_ih_l{l}"]), x) + _col(sd[f"lstm.bias_ih_l{l}"])
                 + ca.mtimes(ca.MX(sd[f"lstm.weight_hh_l{l}"]), h[l]) + _col(sd[f"lstm.bias_hh_l{l}"]))
            gi, gf, gg, go = _sigmoid(g[0:H]), _sigmoid(g[H:2 * H]), ca.tanh(g[2 * H:3 * H]), _sigmoid(g[3 * H:4 * H])
            c[l] = gf * c[l] + gi * gg
            h[l] = go * ca.tanh(c[l])
            x = h[l]
        outs.append(ca.mtimes(W2, ca.tanh(ca.mtimes(W1, x) + b1)) + b2)
    s = ca.vertcat(*outs)
    return ca.Function("surrogate", [u, y], [s * _col(np.asarray(nm["s_std"]).reshape(-1))
                                             + _col(np.asarray(nm["s_mean"]).reshape(-1))])


def _tide_predictor(sur) -> ca.Function:
    """TiDE (lmpc/models/tide.py, darts _TideModule without layer norm) as f(u, yh) (option O7): the TiDE
    inputs are rebuilt from (u, yh) as lmpc/models/history.py tide_from_trunk; residual block
    = Linear-ReLU-Linear + linear skip (dropout is inactive at inference); exact ReLU."""
    sd = {k: v.detach().cpu().numpy().astype(float) for k, v in sur.model.state_dict().items()}
    L, Nh = int(sur.L), int(sur.Nh)
    nm = {k: np.asarray(v, dtype=float) for k, v in sur.tnorm.items()}
    tm, ts = float(nm["t_mean"]), float(nm["t_std"])
    cm, cs = _col(nm["c_mean"].reshape(-1)), _col(nm["c_std"].reshape(-1))
    u = ca.MX.sym("u", Nh * 5)
    y = ca.MX.sym("y", int(sur.spec["trunk_dim"]))

    def lin(x, name):
        return ca.mtimes(ca.MX(sd[f"{name}.weight"]), x) + _col(sd[f"{name}.bias"])

    def rb(x, pre):
        h = ca.fmax(lin(x, f"{pre}.dense.0"), 0)
        return lin(h, f"{pre}.dense.2") + lin(x, f"{pre}.skip")

    xlb = ca.vertcat(y[6:6 + L - 1], y[0])
    x = (xlb - tm) / ts
    rows = []
    for i in range(L):
        rows.append(y[6 + L - 1 + 6 * i: 6 + L - 1 + 6 * i + 6])
    for i in range(Nh):
        rows.append(ca.vertcat(u[5 * i:5 * i + 5], y[1 + i]))
    fc = [rb((r - cm) / cs, "future_cov_projection") for r in rows]
    e = ca.vertcat(x, *fc)
    n_enc = len({k.split(".")[1] for k in sd if k.startswith("encoders.")})
    n_dec = len({k.split(".")[1] for k in sd if k.startswith("decoders.")})
    for i in range(n_enc):
        e = rb(e, f"encoders.{i}")
    for i in range(n_dec):
        e = rb(e, f"decoders.{i}")
    dd = e.shape[0] // Nh
    skip = lin(x, "lookback_skip")
    outs = []
    for i in range(Nh):
        td = rb(ca.vertcat(e[i * dd:(i + 1) * dd], fc[L + i]), "temporal_decoder")
        outs.append(td + skip[i])
    return ca.Function("surrogate", [u, y], [ca.vertcat(*outs) * ts + tm])


def casadi_predictor(sur) -> ca.Function:
    """f(u, y) -> T_hat (Nh,), u = flattened branch rows (Nh * 5), y = trunk (d).
    For SS-AR models, f is the Nh-fold autoregressive unrolling (scalar trunk T_max); for the LSTM
    baseline (option O6), the LSTM unrolled over the horizon (_lstm_predictor)."""
    if sur.kind == "lstm":
        return _lstm_predictor(sur)
    if sur.kind == "tide":
        return _tide_predictor(sur)
    sd = sur.model.state_dict()
    act = sur.spec.get("activation", "relu")
    n_layers = len([k for k in sd if k.startswith("branch_net.") and k.endswith(".weight")])
    nm = sur.norm
    p = int(sur.spec.get("p", 100))
    if sur.kind == "msdeeponet":
        Nh = sur.Nh
        u = ca.MX.sym("u", Nh * 5)
        y = ca.MX.sym("y", int(sur.spec["trunk_dim"]))
        un = (u - _col(nm["u_mean"])) / _col(nm["u_std"])
        yn = (y - _col(nm["y_mean"])) / _col(nm["y_std"])
        B = ca.reshape(_mlp(un, sd, "branch_net", act, n_layers), p, Nh)
        T = _mlp(yn, sd, "trunk_net", act, n_layers)
        out = ca.mtimes(B.T, T) + _col(sd["bias"].detach().cpu().numpy())
        return ca.Function("surrogate", [u, y], [out * _col(nm["s_std"]) + _col(nm["s_mean"])])
    if sur.kind == "ssar":
        us = ca.MX.sym("u_step", 5)
        ys = ca.MX.sym("y_step", 1)
        un = (us - _col(nm["u_mean"])) / _col(nm["u_std"])
        yn = (ys - _col(nm["y_mean"])) / _col(nm["y_std"])
        B = ca.reshape(_mlp(un, sd, "branch_net", act, n_layers), p, 1)
        T = _mlp(yn, sd, "trunk_net", act, n_layers)
        step = ca.Function("ss_step", [us, ys], [(ca.mtimes(B.T, T) + _col(sd["bias"].detach().cpu().numpy()))
                                                 * _col(nm["s_std"]) + _col(nm["s_mean"])])
        Nh = sur.Nh
        u = ca.MX.sym("u", Nh * 5)
        y = ca.MX.sym("y", 1)
        state, outs = y, []
        for i in range(Nh):
            state = step(u[5 * i:5 * i + 5], state)
            outs.append(state)
        return ca.Function("surrogate", [u, y], [ca.vertcat(*outs)])
    raise ValueError(sur.kind)


def export_check(sur, U: np.ndarray, Y: np.ndarray, n_grad: int = 200, seed: int = 0) -> dict:
    """Compare the CasADi function with the PyTorch model (float64) on given inputs:
    output difference in K, and the relative difference of d T_hat / d u (all entries)."""
    import torch
    f = casadi_predictor(sur)
    Uf = U.reshape(len(U), -1)
    Yin = Y[:, :1] if sur.kind == "ssar" else Y
    ca_out = np.array(f.map(len(U))(Uf.T, Yin.T)).T
    pt_out = sur.predict(U, Y)
    out_diff = np.abs(ca_out - pt_out)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(U), size=min(n_grad, len(U)), replace=False)
    u_sym = ca.MX.sym("u", Uf.shape[1])
    y_sym = ca.MX.sym("y", Yin.shape[1])
    J = ca.Function("J", [u_sym, y_sym], [ca.jacobian(f(u_sym, y_sym), u_sym)])
    rel = []
    for i in idx:
        jc = np.array(J(Uf[i], Yin[i]))
        ut = torch.as_tensor(U[i:i + 1], dtype=torch.float64).requires_grad_(True)
        yt = torch.as_tensor(Yin[i:i + 1], dtype=torch.float64)
        jt = torch.autograd.functional.jacobian(lambda uu: sur.forward_t(uu, yt)[0], ut)
        jt = jt.reshape(jc.shape).numpy()
        rel.append(np.abs(jc - jt).max() / max(np.abs(jt).max(), 1e-12))
    return dict(max_abs_output_diff_K=float(out_diff.max()), mean_abs_output_diff_K=float(out_diff.mean()),
                max_rel_jacobian_diff=float(np.max(rel)), n_outputs=int(len(U)), n_jacobians=int(len(idx)))
