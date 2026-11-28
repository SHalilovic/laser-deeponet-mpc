#!/usr/bin/env python3
"""Summary of option O5 (learned policy on the O2 ensemble) next to its references.

    python scripts/o5_summarize.py

Writes results/O5S/:
  table2.csv          per group and path: mean, sample SD (ddof = 1) and per-seed values over the seeds.
                      Groups: 'O5 ens policy filter' / 'O5 ens policy nofilter' (seeds 0-2);
                      references 'v3 policy filter' / 'v3 policy nofilter' (ref_v3/results/G9/policy_vs_mpc.csv,
                      seeds 0-2), 'O2 ens MPC margin' / 'nomargin' (ref_o2, one ensemble) and
                      'v3 corner MPC margin' (ref_v3/results/G6, seeds 0-4)
  family.csv          every family run of O5 and of the references
  family_summary.csv  per group and family F1/F2/F3: steps > 800 K per seed (summed over the geometries), max T,
                      mean % < 760 K, mean power
  latency.csv         decision latency per policy, configuration, backend and filter (results/O5P/latency.json)
  summary.json        all of the above with the diagnostics, the w_h selection and the real-time verdict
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
from lmpc.policy import o5 as C                             # noqa: E402

spec = importlib.util.spec_from_file_location("sumcl", ROOT / "scripts" / "summarize_closed_loop.py")
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)
REF, REF2 = ref_dir("v3"), ref_dir("o2")
PATHS = ["Vertical", "Spiral", "Diagonal"]
KEYS = ["max_T", "n_over", "dur_over_ms", "pct_under", "pct_inside", "min_T", "rms", "mean_e", "max_under", "cov_viol",
        "mean_P", "mean_dP", "solve_ms", "n_fail", "cost_power", "cost_smooth", "delta1"]
OUT = ROOT / "results" / C.GATE_S


def runs_of(folder: Path):
    return {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json")) if not f.name.endswith(".failed.json")}


def agg(rows):
    out = {}
    for k in KEYS:
        v = np.array([float(r[k]) for r in rows], dtype=float)
        out[k + "_mean"] = float(v.mean())
        out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        out[k + "_per_seed"] = " ".join(f"{x:.3f}" for x in v)
    out["n_over_total"] = int(sum(int(float(r["n_over"])) for r in rows))
    out["seeds_with_violation"] = int(sum(float(r["n_over"]) > 0 for r in rows))
    return out


def flat_o5(r):
    x = SC.flat(r)
    x["filter_active_share"] = r["metrics"].get("policy", {}).get("filter_active_share", float("nan"))
    return x


def v3_policy_rows():
    f = REF / "results" / "G9" / "policy_vs_mpc.csv"
    if not f.exists():
        return []
    with open(f) as fh:
        return [r for r in csv.DictReader(fh) if r["run"].startswith(("PO__pol_s", "PF__pol_s"))]


def family_of(geom):
    return geom.split("_")[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = runs_of(ROOT / "results" / C.GATE_E / "runs")
    rows, ref_rows = [], []
    # ------------------------------------------------------------ Table 2
    per = defaultdict(list)
    for k, r in R.items():
        m = re.match(r"PO__(epol_s\d+)__(filter|nofilter)__(\w+)$", k)
        if m:
            per[(m.group(2), m.group(3))].append(dict(flat_o5(r), seed=m.group(1)))
    for tag in ("filter", "nofilter"):
        for p in PATHS:
            if per.get((tag, p)):
                xs = sorted(per[(tag, p)], key=lambda x: x["seed"])
                rows.append(dict(source="O5", group=f"O5 ens policy {tag}", path=p, n_seeds=len(xs), **agg(xs),
                                 filter_active_share_mean=float(np.mean([x["filter_active_share"] for x in xs]))))
    V3P = v3_policy_rows()
    for tag in ("filter", "nofilter"):
        for p in PATHS:
            xs = [r for r in V3P if re.match(rf"PO__pol_s\d+__{tag}__{p}$", r["run"])]
            if xs:
                ref_rows.append(dict(source="v3", group=f"v3 policy {tag}", path=p, n_seeds=len(xs), **agg(xs)))
    if (REF2 / "results" / "O2T" / "runs").exists():
        R2 = runs_of(REF2 / "results" / "O2T" / "runs")
        for tag in ("margin", "nomargin"):
            for p in PATHS:
                if (k := f"T2__ens__{tag}__{p}") in R2:
                    ref_rows.append(dict(source="O2", group=f"O2 ens MPC {tag}", path=p, n_seeds=1, **agg([SC.flat(R2[k])])))
    if (REF / "results" / "G6" / "runs").exists():
        RV = runs_of(REF / "results" / "G6" / "runs")
        for p in PATHS:
            xs = [SC.flat(RV[k]) for s in range(5) if (k := f"T2__cornerdelta_s{s}__{p}") in RV]
            if xs:
                ref_rows.append(dict(source="v3", group="v3 corner MPC margin", path=p, n_seeds=len(xs), **agg(xs)))
    if rows or ref_rows:
        SC.write_rows(OUT / "table2.csv", [dict(r) for r in rows + ref_rows])
    # ------------------------------------------------------------ family
    fam = []
    for k, r in sorted(R.items()):
        m = re.match(r"PF__(epol_s\d+)__filter__(.+)$", k)
        if m:
            fam.append(dict(source="O5", group="O5 ens policy filter", seed=m.group(1), geometry=m.group(2),
                            family=r["job"].get("family"), **{q: flat_o5(r)[q] for q in KEYS + ["filter_active_share"]}))
    for r in V3P:
        m = re.match(r"PF__(pol_s\d+)__filter__(.+)$", r["run"])
        if m:
            fam.append(dict(source="v3", group="v3 policy filter", seed=m.group(1), geometry=m.group(2),
                            family=family_of(m.group(2)), **{q: float(r[q]) for q in KEYS},
                            filter_active_share=float(r.get("filter_active_share", "nan") or "nan")))
    if (REF2 / "results" / "O2F" / "runs").exists():
        for k, r in sorted(runs_of(REF2 / "results" / "O2F" / "runs").items()):
            m = re.match(r"F__(.+?)__ens__margin$", k)
            if m:
                fam.append(dict(source="O2", group="O2 ens MPC margin", seed="ens", geometry=m.group(1),
                                family=r["job"].get("family"), **{q: SC.flat(r)[q] for q in KEYS}, filter_active_share=float("nan")))
    fsum = []
    if fam:
        SC.write_rows(OUT / "family.csv", fam)
        by = defaultdict(list)
        for x in fam:
            by[(x["group"], x["family"])].append(x)
        for (grp, fa), xs in sorted(by.items()):
            seeds = sorted({x["seed"] for x in xs})
            nper = [int(sum(x["n_over"] for x in xs if x["seed"] == s)) for s in seeds]
            fsum.append(dict(group=grp, family=fa, n_seeds=len(seeds), n_geometries=len({x["geometry"] for x in xs}),
                             n_over_per_seed=" ".join(map(str, nper)), n_over_mean=float(np.mean(nper)),
                             max_T=float(max(x["max_T"] for x in xs)), mean_pct_under=float(np.mean([x["pct_under"] for x in xs])),
                             mean_pct_inside=float(np.mean([x["pct_inside"] for x in xs])),
                             mean_P=float(np.mean([x["mean_P"] for x in xs]))))
        SC.write_rows(OUT / "family_summary.csv", fsum)
    # ------------------------------------------------------------ latency and diagnostics
    lat_rows, verdict = [], {}
    lf = ROOT / "results" / C.GATE_P / "latency.json"
    if lf.exists():
        L = read_json(lf)
        for pol, r in L["policies"].items():
            for key, v in r.items():
                m = re.match(r"(cpu\d+|cuda_graph)_(?:(pytorch|torchscript|onnxruntime)_)?(none|grid|two_stage|bisect)$", key)
                if m and isinstance(v, dict):
                    lat_rows.append(dict(policy=pol, config=m.group(1), backend=m.group(2) or "cuda", filter=m.group(3),
                                         **{q: v[q] for q in ("median", "p95", "p99", "max", "share_over_budget", "real_time")}))
        if lat_rows:
            SC.write_rows(OUT / "latency.csv", lat_rows)
        cfgs = sorted({(x["config"], x["backend"], x["filter"]) for x in lat_rows})
        for c in cfgs:
            xs = [x for x in lat_rows if (x["config"], x["backend"], x["filter"]) == c]
            verdict["/".join(c)] = dict(real_time_all_policies=all(x["real_time"] for x in xs),
                                        p99_max_us=max(x["p99"] for x in xs), median_max_us=max(x["median"] for x in xs))
    diag = read_json(ROOT / "results" / C.GATE_P / "policy_diagnostics.json") if (ROOT / "results" / C.GATE_P / "policy_diagnostics.json").exists() else None
    eqf = ROOT / "results" / C.GATE_P / "cl_equivalence.json"
    whf = ROOT / "results" / C.GATE_P / "w_h_selection.json"
    write_json(OUT / "summary.json", dict(option="O5", title="learned policy on the O2 ensemble, real-time filter",
                                          table2=rows, reference=ref_rows, family_summary=fsum, latency_verdict=verdict,
                                          latency_budget_us=C.LATENCY_BUDGET_US, diagnostics=diag,
                                          cl_equivalence=read_json(eqf) if eqf.exists() else None,
                                          w_h=read_json(whf) if whf.exists() else None, margins_K=C.o2_margins(),
                                          reference_found=dict(v3_policy=bool(V3P), o2=(REF2 / "results" / "O2T").exists()),
                                          provenance=provenance()))
    print(f"O5: {len(rows)} Table 2 rows, {len(ref_rows)} reference rows, {len(fam)} family rows, {len(lat_rows)} latency rows "
          f"-> results/{C.GATE_S}/")
    for x in rows + ref_rows:
        print(f"  {x['group']:26s} {x['path']:9s} max T {x['max_T_mean']:7.1f} K  >800 total {x['n_over_total']:3d}  "
              f"<760 {x['pct_under_mean']:5.1f} %  P {x['mean_P_mean']:5.2f} W  rms {x['rms_mean']:5.2f} K")
    for x in fsum:
        print(f"  family {x['family']} {x['group']:22s} >800 per seed {x['n_over_per_seed']:12s} max T {x['max_T']:7.1f} K  "
              f"<760 {x['mean_pct_under']:5.1f} %")
    for k, v in verdict.items():
        print(f"  latency {k:28s} p50 <= {v['median_max_us']:7.1f} us  p99 <= {v['p99_max_us']:7.1f} us  "
              f"real time: {'yes' if v['real_time_all_policies'] else 'no'}")


if __name__ == "__main__":
    main()
