#!/usr/bin/env python3
"""Summary of option O7 (history-aware surrogates in the whole pipeline) next to every reference.

    python scripts/o7_summarize.py

Writes results/O7S/:
  offline.csv         S4 blind test per model group (results/O7M/offline.json): seen / unseen horizon RMSE,
                      1-step RMSE, RMSE and q95 of |error| for targets in 740-820 K; mean and SD over seeds
  table2.csv          per group and path: mean, sample SD (ddof = 1) and per-seed values over the seeds
  family.csv          every family run of O7 and of the references
  family_summary.csv  per group and family F1/F2/F3: steps > 800 K summed over geometries and seeds, per-seed totals,
                      max T, mean % < 760 K, mean power, mean solve time
  summary.json        all of the above with the calibrated margins, the checks, the policy diagnostics, latency verdicts
Groups (seeds): TiDE s0-s2 / ens / policy s0-s2 (O7A*), MSD-H s0-s2 / ens / policy s0-s2 (O7B*); references:
  'MS-DeepONet v3 s0-s2' and 's0-s4' (ref_v3 G6; family: G7 seed 0 and O6V seeds 1-2 from ref_o6),
  'O2 ens' (ref_o2), 'O5 policy' (ref_o5), 'LSTM s0-s2' (ref_o6).
"""
import csv
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import ref_dir                                    # noqa: E402
from lmpc.common import provenance, read_json, write_json   # noqa: E402

spec = importlib.util.spec_from_file_location("sumcl", ROOT / "scripts" / "summarize_closed_loop.py")
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)
OUT = ROOT / "results" / "O7S"
PATHS = ["Vertical", "Spiral", "Diagonal"]
KEYS = ["max_T", "n_over", "dur_over_ms", "pct_under", "pct_inside", "min_T", "rms", "mean_e", "max_under", "mean_P",
        "mean_dP", "solve_ms", "n_fail", "cost_power", "cost_smooth", "delta1"]
REFS = dict(v3=ref_dir("v3"), o2=ref_dir("o2"), o5=ref_dir("o5"), o6=ref_dir("o6"))


def runs_of(folder: Path):
    if not folder.exists():
        return {}
    return {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json")) if not f.name.endswith(".failed.json")}


def flat(r):
    x = SC.flat(r)
    p = r["metrics"].get("policy")
    if p:
        x["filter_active"] = p["filter_active_share"]
    return x


def agg(rows):
    out = {}
    for k in KEYS:
        v = np.array([float(r[k]) for r in rows], dtype=float)
        out[k + "_mean"] = float(v.mean())
        out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        out[k + "_per_seed"] = " ".join(f"{x:.3f}" for x in v)
    out["n_over_total"] = int(sum(int(float(r["n_over"])) for r in rows))
    return out


# ------------------------------------------------------------------------------------------ group definitions
def t2_groups():
    """(source, label, folder, id(path, seed), seeds)"""
    G = []
    for v, lab, opt in (("tide", "TiDE", "O7A"), ("msdh", "MSD-H", "O7B")):
        f = ROOT / "results" / f"{opt}T" / "runs"
        for tag in ("margin", "nomargin"):
            G.append((opt, f"{lab} s0-s2 {tag}", f, lambda p, s, v=v, t=tag: f"T2__{v}_s{s}__{t}__{p}", range(3)))
            G.append((opt, f"{lab} ens {tag}", f, lambda p, s, v=v, t=tag: f"T2__{v}_ens__{t}__{p}", [0]))
        pre = "tpol" if v == "tide" else "hpol"
        for tag in ("filter", "nofilter"):
            G.append((opt, f"{lab} policy {tag}", ROOT / "results" / f"{opt}E" / "runs",
                      lambda p, s, pre=pre, t=tag: f"PO__{pre}_s{s}__{t}__{p}", range(3)))
    g6 = REFS["v3"] / "results" / "G6" / "runs"
    for tag, grp in (("margin", "cornerdelta"), ("nomargin", "corner")):
        G.append(("v3", f"MS-DeepONet v3 s0-s2 {tag}", g6, lambda p, s, g=grp: f"T2__{g}_s{s}__{p}", range(3)))
        G.append(("v3", f"MS-DeepONet v3 s0-s4 {tag}", g6, lambda p, s, g=grp: f"T2__{g}_s{s}__{p}", range(5)))
        G.append(("O2", f"O2 ens {tag}", REFS["o2"] / "results" / "O2T" / "runs", lambda p, s, t=tag: f"T2__ens__{t}__{p}", [0]))
        G.append(("O6", f"LSTM s0-s2 {tag}", REFS["o6"] / "results" / "O6T" / "runs", lambda p, s, t=tag: f"T2__lstm_s{s}__{t}__{p}", range(3)))
    for tag in ("filter", "nofilter"):
        G.append(("O5", f"O5 policy {tag}", REFS["o5"] / "results" / "O5E" / "runs", lambda p, s, t=tag: f"PO__epol_s{s}__{t}__{p}", range(3)))
    return G


def fam_groups():
    """(source, label, [(folder, id(geometry, seed))], seeds)"""
    G = []
    for v, lab, opt in (("tide", "TiDE", "O7A"), ("msdh", "MSD-H", "O7B")):
        f = ROOT / "results" / f"{opt}F" / "runs"
        G.append((opt, f"{lab} s0-s2 margin", [(f, lambda g, s, v=v: f"F__{g}__{v}_s{s}__margin")], range(3)))
        G.append((opt, f"{lab} s0 nomargin", [(f, lambda g, s, v=v: f"F__{g}__{v}_s{s}__nomargin")], [0]))
        G.append((opt, f"{lab} ens margin", [(f, lambda g, s, v=v: f"F__{g}__{v}_ens__margin")], [0]))
        G.append((opt, f"{lab} ens nomargin", [(f, lambda g, s, v=v: f"F__{g}__{v}_ens__nomargin")], [0]))
        pre = "tpol" if v == "tide" else "hpol"
        G.append((opt, f"{lab} policy filter", [(ROOT / "results" / f"{opt}E" / "runs", lambda g, s, pre=pre: f"PF__{pre}_s{s}__filter__{g}")],
                  range(3)))
    g7, o6v = REFS["v3"] / "results" / "G7" / "runs", REFS["o6"] / "results" / "O6V" / "runs"
    G.append(("v3", "MS-DeepONet v3 s0-s2 margin", [(g7, lambda g, s: f"F__{g}__cornerdelta_s{s}"),
                                                     (o6v, lambda g, s: f"F__{g}__cornerdelta_s{s}")], range(3)))
    G.append(("v3", "MS-DeepONet v3 s0 nomargin", [(g7, lambda g, s: f"F__{g}__corner_s{s}")], [0]))
    for tag in ("margin", "nomargin"):
        G.append(("O2", f"O2 ens {tag}", [(REFS["o2"] / "results" / "O2F" / "runs", lambda g, s, t=tag: f"F__{g}__ens__{t}")], [0]))
    G.append(("O5", "O5 policy filter", [(REFS["o5"] / "results" / "O5E" / "runs", lambda g, s: f"PF__epol_s{s}__filter__{g}")], range(3)))
    G.append(("O6", "LSTM s0-s2 margin", [(REFS["o6"] / "results" / "O6F" / "runs", lambda g, s: f"F__{g}__lstm_s{s}__margin")], range(3)))
    G.append(("O6", "LSTM s0 nomargin", [(REFS["o6"] / "results" / "O6F" / "runs", lambda g, s: f"F__{g}__lstm_s{s}__nomargin")], [0]))
    return G


def main():
    from lmpc.data.family import family_paths
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}

    def runs(folder):
        if folder not in cache:
            cache[folder] = runs_of(folder)
        return cache[folder]

    # ---------------------------------------------------------------- offline
    off_rows, off = [], {}
    f_off = ROOT / "results" / "O7M" / "offline.json"
    if f_off.exists():
        off = read_json(f_off)
        for g, names in off["groups"].items():
            r = dict(group=g, n_seeds=len(names))
            for kind in ("seen", "unseen"):
                for m in ("rmse_horizon_K", "rmse_1step_K", "band_740_820_rmse_K", "band_740_820_q95_abs_K"):
                    v = np.array([off["models"][n][kind][m] for n in names])
                    r[f"{kind}_{m}_mean"] = float(v.mean())
                    r[f"{kind}_{m}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            off_rows.append(r)
        SC.write_rows(OUT / "offline.csv", off_rows)
    # ---------------------------------------------------------------- Table 2
    rows, missing = [], []
    for src, lab, folder, idf, seeds in t2_groups():
        R = runs(folder)
        for p in PATHS:
            per = [flat(R[k]) for s in seeds if (k := idf(p, s)) in R]
            if len(per) == len(list(seeds)):
                rows.append(dict(source=src, group=lab, path=p, n_seeds=len(per), **agg(per)))
            elif per or src.startswith("O7"):
                missing.append(f"{lab} {p}: {len(per)} of {len(list(seeds))} runs")
    if rows:
        SC.write_rows(OUT / "table2.csv", rows)
    # ---------------------------------------------------------------- family
    geoms = family_paths()
    fam, fsum = [], []
    for src, lab, parts, seeds in fam_groups():
        per_fam = defaultdict(list)
        n_found = 0
        for g in geoms:
            for s in seeds:
                r = None
                for folder, idf in parts:
                    r = runs(folder).get(idf(g["name"], s))
                    if r is not None:
                        break
                if r is None:
                    continue
                n_found += 1
                x = flat(r)
                fam.append(dict(source=src, group=lab, seed=s, family=g["family"], geometry=g["name"], **{k: x[k] for k in KEYS}))
                per_fam[g["family"]].append((s, g["name"], x))
        if n_found < len(geoms) * len(list(seeds)):
            if n_found or src.startswith("O7"):
                missing.append(f"family {lab}: {n_found} of {len(geoms) * len(list(seeds))} runs")
            if not n_found:
                continue
        for F in sorted(per_fam):
            xs = [(s_, x) for s_, _, x in per_fam[F]]
            per_seed = {s: sum(int(x["n_over"]) for ss, x in xs if ss == s) for s in seeds}
            fsum.append(dict(source=src, group=lab, family=F, n_geometries=len({gn for _, gn, _ in per_fam[F]}),
                             n_runs=len(xs), n_over_total=int(sum(int(x["n_over"]) for _, x in xs)),
                             n_over_per_seed=" ".join(str(per_seed[s]) for s in seeds),
                             max_T=float(max(x["max_T"] for _, x in xs)), mean_pct_under=float(np.mean([x["pct_under"] for _, x in xs])),
                             mean_pct_inside=float(np.mean([x["pct_inside"] for _, x in xs])),
                             mean_P=float(np.mean([x["mean_P"] for _, x in xs])),
                             mean_solve_ms=float(np.mean([x["solve_ms"] for _, x in xs]))))
    if fam:
        SC.write_rows(OUT / "family.csv", fam)
        SC.write_rows(OUT / "family_summary.csv", fsum)
    # ---------------------------------------------------------------- checks, margins, policies
    get = lambda p: read_json(ROOT / p) if (ROOT / p).exists() else None
    margins = {opt: get(f"results/{opt}C/delta.json") for opt in ("O7A", "O7B")}
    pol = {}
    for v, opt in (("tide", "O7A"), ("msdh", "O7B")):
        lat = get(f"results/{opt}P/latency.json")
        verdict = {}
        if lat:
            for name, r in lat["policies"].items():
                verdict[name] = {k: dict(p50_us=x["median"], p99_us=x["p99"], real_time=x["real_time"])
                                 for k, x in r.items() if isinstance(x, dict) and "p99" in x and k.endswith("_grid")}
        pol[v] = dict(w_h=get(f"results/{opt}P/w_h_selection.json"), diagnostics=get(f"results/{opt}P/policy_diagnostics.json"),
                      latency_grid=verdict, cl_equivalence=get(f"results/{opt}P/cl_equivalence.json"))
    summ = dict(offline=off_rows, table2=rows, family_summary=fsum, missing=missing,
                margins={k: ({c: m["delta_K"] for c, m in v["models"].items()} if v else None) for k, v in margins.items()},
                calibration_converged={k: (v or {}).get("converged") for k, v in margins.items()},
                checks=dict(build=get("results/O7M/build.json"), export=get("results/O7M/export_check.json"),
                            runner=get("results/O7M/runner_check.json")),
                policies=pol, references_found={k: v.exists() for k, v in REFS.items()}, provenance=provenance())
    write_json(OUT / "summary.json", summ)
    print(f"O7: {len(off_rows)} offline groups, {len(rows)} Table 2 rows, {len(fam)} family rows -> results/O7S/")
    for m in missing:
        print("  missing:", m)
    for r in rows:
        if r["group"].endswith(("margin", "filter")) and "nomargin" not in r["group"] and "nofilter" not in r["group"]:
            print(f"  {r['group']:34s} {r['path']:9s} >800 total {r['n_over_total']:3d}  max T {r['max_T_mean']:6.1f} K  "
                  f"<760 {r['pct_under_mean']:5.1f} %  solve {r['solve_ms_mean']:7.1f} ms")
    for r in fsum:
        if "nomargin" not in r["group"]:
            print(f"  family {r['group']:30s} {r['family']}: >800 {r['n_over_total']:4d} ({r['n_over_per_seed']})  max T {r['max_T']:6.1f} K")


if __name__ == "__main__":
    main()
