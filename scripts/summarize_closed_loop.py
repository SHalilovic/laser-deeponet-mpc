#!/usr/bin/env python3
"""Summaries of the closed-loop gates (tables and figure data from the per-run results).

    python scripts/summarize_closed_loop.py --gate G6|G7|G8|G9

G6 -> results/G6/{table2,table3,delta_sweep,relu,coverage}.csv, summary.json, cost_time_vertical.csv
G7 -> results/G7/family.csv, summary.json (support labels vs S1 and S2 windows)
G8 -> results/G8/oracle_comparison.json
G9 -> results/G9/policy_vs_mpc.csv, summary.json
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import provenance, write_json          # noqa: E402

PATHS = ["Vertical", "Spiral", "Diagonal"]


def load_runs(gate):
    out = {}
    for f in sorted((ROOT / "results" / gate / "runs").glob("*.json")):
        if f.name.endswith(".failed.json"):
            continue
        out[f.stem] = json.loads(f.read_text())
    return out


def flat(m):
    c, r, e, t, rc = (m["metrics"][k] for k in ("constraint", "residual", "control_effort", "timing", "realized_cost"))
    return dict(max_T=c["max_tmax_K"], overshoot=c["overshoot_above_upper_K"], n_over=c["n_steps_over_upper"],
                dur_over_ms=c["duration_over_ms"], pct_under=c["pct_under_lower"], pct_inside=c["pct_inside_window"],
                min_T=c["min_tmax_K"], rms=r["rmse_K"], max_abs_e=r["max_abs_err_K"], mean_e=r["mean_signed_err_K"],
                max_under=r["max_underprediction_K"], cov_viol=r["coverage_violation_frac"],
                mean_P=e["mean_power_W"], mean_dP=e["mean_abs_dP_W"], solve_ms=t["mean_solve_ms"],
                solve_p95_ms=t["p95_solve_ms"], iters=t.get("mean_iters", 0.0), n_fail=t.get("n_not_converged", 0),
                cost=rc["total"], cost_power=rc["power"], cost_smooth=rc["smooth"], cost_slack=rc["slack"],
                delta1=float(np.atleast_1d(m["delta_K"])[0]), delta_max=float(np.max(m["delta_K"])))


def coverage_row(r):
    """Per-step coverage of the margins (jobs with rollout=True)."""
    h = r["metrics"].get("horizon")
    if h is None:
        return None
    d = np.atleast_1d(np.asarray(r["delta_K"], dtype=float))
    out = dict(viol_any_step=h["violation_frac_any_step"], rollout_check_K=h["rollout_step1_vs_plant_max_abs_K"])
    for i, v in enumerate(h["violation_frac_per_step"]):
        out[f"delta{i + 1}"] = float(d[i] if d.size > 1 else d[0])
        out[f"viol{i + 1}"] = v
        out[f"q95_u{i + 1}"] = h["q95_underprediction_per_step_K"][i]
    return out


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def g6():
    R = load_runs("G6")
    rows, summ = [], {}
    for grp in ("base", "corner", "cornerdelta"):
        for p in PATHS:
            per = [flat(R[k]) for s in range(5) if (k := f"T2__{grp}_s{s}__{p}") in R]
            if not per:
                continue
            row = dict(model=grp, path=p, n_seeds=len(per))
            for key in per[0]:
                v = np.array([x[key] for x in per], dtype=float)
                row[key + "_mean"], row[key + "_sd"], row[key + "_s0"] = float(v.mean()), float(v.std()), float(v[0])
            row["n_over_total"] = int(sum(x["n_over"] for x in per))
            row["seeds_with_violation"] = int(sum(x["n_over"] > 0 for x in per))
            rows.append(row)
    if rows:
        write_rows(ROOT / "results" / "G6" / "table2.csv", rows)
    t3 = []
    for Nh, key in ((3, "T3__Nh3__{}"), (5, "T2__corner_s0__{}"), (7, "T3__Nh7__{}"), (10, "T3__Nh10__{}")):
        for p in ("Vertical", "Diagonal"):
            k = key.format(p)
            if k in R:
                t3.append(dict(setting=f"Nh={Nh}", path=p, **flat(R[k])))
    for p in PATHS:
        k = f"T3__ssar_s0__{p}"
        if k in R:
            t3.append(dict(setting="SS-AR", path=p, **flat(R[k])))
    if t3:
        write_rows(ROOT / "results" / "G6" / "table3.csv", t3)
    ds = []
    for tag, key in (("0", "T2__corner_s0__{}"), ("5K", "DS__corner_s0__5K__{}"), ("10K", "DS__corner_s0__10K__{}"),
                     ("delta*", "T2__cornerdelta_s0__{}"), ("1.5delta*", "DS__corner_s0__1.5x__{}"),
                     ("2delta*", "DS__corner_s0__2x__{}"), ("open-loop S3", "DS__corner_s0__OL__{}")):
        for p in PATHS:
            if key.format(p) in R:
                ds.append(dict(delta_setting=tag, path=p, **flat(R[key.format(p)])))
    if ds:
        write_rows(ROOT / "results" / "G6" / "delta_sweep.csv", ds)
    cov = []
    for s_ in range(5):
        for p in PATHS:
            k = f"T2__cornerdelta_s{s_}__{p}"
            if k in R and coverage_row(R[k]) is not None:
                cov.append(dict(model=f"corner_s{s_}", path=p, **coverage_row(R[k])))
    if cov:
        write_rows(ROOT / "results" / "G6" / "coverage.csv", cov)
    rl = [dict(model=m, path=p, **flat(R[k])) for p in ("Vertical", "Diagonal")
          for m, k in (("relu_smooth", f"R25__relu_s0__{p}"), ("selected", f"T2__corner_s0__{p}")) if k in R]
    if rl:
        write_rows(ROOT / "results" / "G6" / "relu.csv", rl)
    # cost vs time (R1.5): deployed controller with margin on the vertical path
    f = ROOT / "runs" / "G6" / "T2__cornerdelta_s0__Vertical.npz"
    if f.exists():
        d = np.load(f)
        P, T = d["P"], d["truth"]
        pn, prev = P / 20.0, np.concatenate([[12.0 / 20.0], P[:-1] / 20.0])
        with open(ROOT / "results" / "G6" / "cost_time_vertical.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["k", "time_ms", "power_W", "tmax_K", "cost_power", "cost_smooth", "cost_slack_true",
                        "J_star", "J_star_power", "J_star_smooth", "J_star_slack"])
            for k in range(len(P)):
                Jt = d["J_terms"][k] if "J_terms" in d.files else [np.nan] * 3
                w.writerow([k, (k + 1) * 0.125, P[k], T[k], pn[k] ** 2, 10 * (pn[k] - prev[k]) ** 2,
                            1e6 * max(0.0, 760 - T[k]) / 500, d["J"][k] if "J" in d.files else np.nan, *Jt])
    summ.update(n_runs=len(R), failed=[f.stem for f in (ROOT / "results" / "G6" / "runs").glob("*.failed.json")])
    write_json(ROOT / "results" / "G6" / "summary.json", dict(summ, provenance=provenance()))
    print(f"G6: {len(R)} runs summarized")


def support_features(rows, y):
    """turn (deg) and pre-heat (K) per step from logged path rows and trunks."""
    v = rows[:, :, 2:4]
    h = np.arctan2(v[..., 1], v[..., 0])
    d = (np.diff(h, axis=1) + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(np.abs(d).max(axis=1)), y[:, 1:].max(axis=1) - y[:, 0]


def g7():
    R = load_runs("G7")
    tr = {}
    for s in ("S1", "S2"):
        with np.load(ROOT / "data" / "windows" / f"{s}_Nh5_temps.npz") as w:
            X = np.column_stack([w["turn_max_deg"], w["preheat_max"]])
        mu, cov = X.mean(0), np.cov(X, rowvar=False) + 1e-9 * np.eye(2)
        inv = np.linalg.inv(cov)
        dtr = np.sqrt(np.einsum("ij,jk,ik->i", X - mu, inv, X - mu))
        tr[s] = (mu, inv, float(np.percentile(dtr, 99)))
    rows = []
    for k, r in R.items():
        j = r["job"]
        d = np.load(ROOT / "runs" / "G7" / f"{k}.npz")
        resid = d["T_pred1"] - d["truth"]
        cs = [c for c in j["corner_steps"] if 10 <= c < len(resid)]
        loc = [resid[max(0, c - 10):c + 11] for c in cs]
        local = float(max(np.abs(x).max() for x in loc)) if loc else float("nan")
        local_under = float(max((-x).max() for x in loc)) if loc else float("nan")
        turn, pre = support_features(d["rows"], d["y"])
        X = np.column_stack([turn, pre])[10:]
        sup = {}
        for s, (mu, inv, p99) in tr.items():
            dd = np.sqrt(np.einsum("ij,jk,ik->i", X - mu, inv, X - mu))
            sup[f"out_of_support_share_{s}"] = float(np.mean(dd > p99))
            sup[f"max_support_distance_{s}"] = float(dd.max() / p99)
        name, tag = k.split("__")[1], k.split("__")[2]
        cv = coverage_row(r) or {}
        rows.append(dict(geometry=name, family=j["family"], param=j["param"], model=tag, **flat(r),
                         local_max_abs_resid=local, local_max_underpred=local_under, **sup,
                         viol_any_step=cv.get("viol_any_step", float("nan")),
                         viol1=cv.get("viol1", float("nan"))))
    rows.sort(key=lambda x: (x["family"], x["geometry"], x["model"]))
    if rows:
        write_rows(ROOT / "results" / "G7" / "family.csv", rows)
    from lmpc.solver.materials import Material
    import torch
    m = Material("ss304", 293.15)
    k_, C_ = m.props(torch.tensor([760.0], dtype=torch.float64))
    alpha = float(k_ / C_)
    write_json(ROOT / "results" / "G7" / "summary.json", dict(n_runs=len(R), alpha_760K_m2_s=alpha,
               diffusion_length_note="L_d = sqrt(alpha * l / v) at the return time of a hairpin of leg l",
               provenance=provenance()))
    print(f"G7: {len(R)} runs summarized (alpha(760 K) = {alpha:.3e} m^2/s)")


def g8():
    R = load_runs("G8")
    R6 = load_runs("G6")
    out = {}
    for p in PATHS:
        k = f"OR__{p}"
        if k not in R:
            continue
        o = flat(R[k])
        d_or = np.load(ROOT / "runs" / "G8" / f"{k}.npz")
        cmp = {}
        for tag in ("corner_s0", "cornerdelta_s0"):
            kk = f"T2__{tag}__{p}"
            if kk in R6:
                s_ = flat(R6[kk])
                d_s = np.load(ROOT / "runs" / "G6" / f"{kk}.npz")
                cmp[tag] = dict(cost_ratio_surr_over_oracle=s_["cost"] / o["cost"] if o["cost"] > 0 else float("nan"),
                                rms_power_diff_W=float(np.sqrt(np.mean((d_s["P"][10:] - d_or["P"][10:]) ** 2))),
                                surrogate=s_)
        out[p] = dict(oracle=o, comparison=cmp, mean_rollouts_per_step=float(np.mean(d_or["n_rollouts"])),
                      mean_oracle_step_s=float(np.mean(d_or["solve_s"])))
    write_json(ROOT / "results" / "G8" / "oracle_comparison.json", dict(paths=out, provenance=provenance()))
    print(f"G8: {len(out)} paths summarized")


def g9():
    R = load_runs("G9")
    R6 = load_runs("G6")
    rows = []
    for k, r in sorted(R.items()):
        j = r["job"]
        d = np.load(ROOT / "runs" / "G9" / f"{k}.npz")
        lam = d["lam"] if "lam" in d.files else np.ones(1)
        rows.append(dict(run=k, policy=j.get("policy"), filter=j.get("filter"), path=j["path_name"], **flat(r),
                         filter_active_share=float(np.mean(lam[10:] < 1.0)) if len(lam) > 10 else float("nan")))
    for p in PATHS:
        for tag in ("cornerdelta_s0", "corner_s0"):
            kk = f"T2__{tag}__{p}"
            if kk in R6:
                rows.append(dict(run=kk, policy=f"MPC_{tag}", filter=None, path=p, **flat(R6[kk]),
                                 filter_active_share=float("nan")))
    if rows:
        write_rows(ROOT / "results" / "G9" / "policy_vs_mpc.csv", rows)
    print(f"G9: {len(R)} policy runs summarized")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, choices=["G6", "G7", "G8", "G9"])
    a = ap.parse_args()
    {"G6": g6, "G7": g7, "G8": g8, "G9": g9}[a.gate]()
