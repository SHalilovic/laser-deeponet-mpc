#!/usr/bin/env python3
"""Summary of the option of this folder next to the v3 reference (ref_v3 -> the v3 folder).

    python scripts/opt_summarize.py

Writes results/<O>S/:
  table2.csv      per controller group and margin (nomargin / margin) and path: mean, sample SD
                  (ddof = 1) and per-seed values over the seeds; v3 reference rows 'v3 corner'
                  (no margin) and 'v3 corner+delta' recomputed from ref_v3/results/G6/runs with the same code
  coverage.csv    per-step coverage of the margins on the Table 2 paths (runs with rollouts)
  family.csv      every family run of the option and of the v3 reference (corner, corner+delta, s0)
  family_summary.csv  per family F1/F2/F3: steps > 800 K summed, max T, mean % < 760 K
  summary.json    the same in one file, with the calibrated margins and the provenance
O4: also the O2 'ens' rows (ref_o2, see lmpc.common.ref_dir), the reference the
learned margins are built on (same ensemble, constant margins = the floor of O4).
O6: also the O2 'ens' rows, the v3 rows of the matched seeds s0-s2, the family runs of the v3 corner MPC
seeds 1-2 (gate O6V) and, in summary.json, the offline TiDE results (results/O6A) and the LSTM export check.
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
from lmpc import options as O                       # noqa: E402
from lmpc.common import provenance, read_json, write_json   # noqa: E402

spec = importlib.util.spec_from_file_location("sumcl", ROOT / "scripts" / "summarize_closed_loop.py")
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)
REF = ref_dir("v3")
REF2 = ref_dir("o2")
PATHS = ["Vertical", "Spiral", "Diagonal"]
KEYS = ["max_T", "n_over", "dur_over_ms", "pct_under", "pct_inside", "min_T", "rms", "mean_e", "max_under", "cov_viol",
        "mean_P", "mean_dP", "solve_ms", "n_fail", "cost_power", "cost_smooth", "delta1"]


def runs_of(folder: Path):
    out = {}
    for f in sorted(folder.glob("*.json")):
        if not f.name.endswith(".failed.json"):
            out[f.stem] = json.loads(f.read_text())
    return out


def agg(rows):
    out = {}
    for k in KEYS:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k + "_mean"] = float(v.mean())
        out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        out[k + "_per_seed"] = " ".join(f"{x:.3f}" for x in v)
    out["n_over_total"] = int(sum(r["n_over"] for r in rows))
    out["seeds_with_violation"] = int(sum(r["n_over"] > 0 for r in rows))
    return out


def extra(r):
    m = r["metrics"]
    e = {}
    if "bias" in m:
        e["bias_mean_K"] = m["bias"]["mean_K"]
    if "normalized_margin" in m:
        e["margin1_median_K"] = m["normalized_margin"]["median_K"][0]
    if "learned_margin" in m:
        e["margin1_median_K"] = m["learned_margin"]["median_K"][0]
        e["margin1_mean_K"] = m["learned_margin"]["mean_K"][0]
        e["frac_above_floor_1"] = m["learned_margin"]["frac_above_floor"][0]
    return e


def main():
    opt = O.option()
    g = O.gates(opt)
    out_dir = ROOT / "results" / f"{opt}S"
    out_dir.mkdir(parents=True, exist_ok=True)
    R = runs_of(ROOT / "results" / g["table2"] / "runs")
    groups = defaultdict(lambda: defaultdict(list))
    for k, r in R.items():
        mm = re.match(r"T2__(.+?)__(nomargin|margin)__(\w+)$", k)
        if not mm:
            continue
        ctrl, tag, p = mm.groups()
        base = re.sub(r"_s\d+$", "", ctrl)
        groups[(base, tag)][p].append(dict(SC.flat(r), **extra(r), seed=ctrl))
    rows = []
    for (base, tag), per in sorted(groups.items()):
        for p in PATHS:
            if per.get(p):
                rows.append(dict(source=opt, group=f"{base} {tag}", path=p, n_seeds=len(per[p]), **agg(per[p])))
    ref_rows, ref_ok = [], (REF / "results" / "G6" / "runs").exists()
    if ref_ok:
        RV = runs_of(REF / "results" / "G6" / "runs")
        for grp, lab in (("corner", "v3 corner nomargin"), ("cornerdelta", "v3 corner margin")):
            for p in PATHS:
                per = [SC.flat(RV[k]) for s in range(5) if (k := f"T2__{grp}_s{s}__{p}") in RV]
                if per:
                    ref_rows.append(dict(source="v3", group=lab, path=p, n_seeds=len(per), **agg(per)))
            if opt == "O6":                       # matched seeds of the LSTM controllers (s0-s2)
                for p in PATHS:
                    per = [SC.flat(RV[k]) for s in range(3) if (k := f"T2__{grp}_s{s}__{p}") in RV]
                    if per:
                        ref_rows.append(dict(source="v3", group=lab + " s0-s2", path=p, n_seeds=len(per), **agg(per)))
    if opt in ("O4", "O6") and (REF2 / "results" / "O2T" / "runs").exists():
        R2 = runs_of(REF2 / "results" / "O2T" / "runs")
        for tag in ("nomargin", "margin"):
            for p in PATHS:
                k = f"T2__ens__{tag}__{p}"
                if k in R2:
                    ref_rows.append(dict(source="O2", group=f"O2 ens {tag}", path=p, n_seeds=1, **agg([SC.flat(R2[k])])))
    if rows or ref_rows:
        SC.write_rows(out_dir / "table2.csv", rows + ref_rows)
    cov = []
    for k, r in sorted(R.items()):
        c = SC.coverage_row(r)
        if c is not None and "__margin__" in k:
            norm = r.get("sd_scale") is not None
            lrn = r.get("learned") is not None
            # normalized or learned margins: violations are counted against the margin of each step; the
            # delta_i columns then hold the median effective margin of the run
            if norm or lrn:
                key = "normalized_margin" if norm else "learned_margin"
                for i, v in enumerate(r["metrics"][key]["median_K"]):
                    c[f"delta{i + 1}"] = v
            cov.append(dict(run=k, margin_mode="normalized" if norm else ("learned" if lrn else "constant"), **c))
    if cov:
        SC.write_rows(out_dir / "coverage.csv", cov)
    # family
    FR = runs_of(ROOT / "results" / g["family"] / "runs")
    fam = []
    for k, r in sorted(FR.items()):
        mm = re.match(r"F__(.+?)__(.+?)__(nomargin|margin)$", k)
        if mm:
            j = r["job"]
            lab = mm.group(2) if opt == "O6" else re.sub(r"_s0$", "", mm.group(2))     # O6: every seed labelled
            fam.append(dict(source=opt, geometry=mm.group(1), family=j.get("family"), param=j.get("param"),
                            group=f"{lab} {mm.group(3)}", **SC.flat(r)))
    if (REF / "results" / "G7" / "runs").exists():
        FV = runs_of(REF / "results" / "G7" / "runs")
        for k, r in sorted(FV.items()):
            mm = re.match(r"F__(.+?)__(corner|cornerdelta)_s0$", k)
            if mm:
                j = r["job"]
                fam.append(dict(source="v3", geometry=mm.group(1), family=j.get("family"), param=j.get("param"),
                                group="v3 corner" + ("_s0" if opt == "O6" else "") + " "
                                      + ("margin" if mm.group(2) == "cornerdelta" else "nomargin"), **SC.flat(r)))
    if opt == "O6" and (ROOT / "results" / "O6V" / "runs").exists():     # v3 corner MPC seeds 1-2 (made in O6)
        for k, r in sorted(runs_of(ROOT / "results" / "O6V" / "runs").items()):
            mm = re.match(r"F__(.+?)__cornerdelta_s(\d)$", k)
            if mm:
                j = r["job"]
                fam.append(dict(source="O6V", geometry=mm.group(1), family=j.get("family"), param=j.get("param"),
                                group=f"v3 corner_s{mm.group(2)} margin", **SC.flat(r)))
    if opt in ("O4", "O6") and (REF2 / "results" / "O2F" / "runs").exists():
        F2r = runs_of(REF2 / "results" / "O2F" / "runs")
        for k, r in sorted(F2r.items()):
            mm = re.match(r"F__(.+?)__ens__(nomargin|margin)$", k)
            if mm:
                j = r["job"]
                fam.append(dict(source="O2", geometry=mm.group(1), family=j.get("family"), param=j.get("param"),
                                group=f"O2 ens {mm.group(2)}", **SC.flat(r)))
    fsum = []
    if fam:
        SC.write_rows(out_dir / "family.csv", fam)
        by = defaultdict(list)
        for x in fam:
            by[(x["group"], x["family"])].append(x)
        for (grp, fa), xs in sorted(by.items()):
            fsum.append(dict(group=grp, family=fa, n_geometries=len(xs), n_over_total=int(sum(x["n_over"] for x in xs)),
                             max_T=float(max(x["max_T"] for x in xs)), mean_pct_under=float(np.mean([x["pct_under"] for x in xs])),
                             mean_pct_inside=float(np.mean([x["pct_inside"] for x in xs])),
                             mean_P=float(np.mean([x["mean_P"] for x in xs]))))
        SC.write_rows(out_dir / "family_summary.csv", fsum)
    dfile = O.delta_file(opt)
    o6 = {}
    if opt == "O6":                                                       # offline TiDE / baselines, LSTM export check
        for key, f in (("lstm_check", "O6B/lstm_check.json"), ("tide_selection", "O6A/tide_selection.json"),
                       ("tide_build", "O6A/tide_build.json"), ("offline", "O6A/offline_o6.json")):
            if (ROOT / "results" / f).exists():
                o6[key] = read_json(ROOT / "results" / f)
    write_json(out_dir / "summary.json", dict(option=opt, title=O.OPTIONS[opt]["title"], table2=rows, reference_v3=ref_rows,
                                              family_summary=fsum, margins=read_json(dfile)["models"] if dfile.exists() else None,
                                              reference_found=ref_ok, o6=o6 or None, provenance=provenance()))
    print(f"{opt}: {len(rows)} Table 2 rows, {len(cov)} coverage rows, {len(fam)} family rows "
          f"(v3 reference {'found' if ref_ok else 'NOT found'}) -> results/{opt}S/")
    for x in rows + ref_rows:
        print(f"  {x['group']:30s} {x['path']:9s} max T {x['max_T_mean']:7.1f} K  >800 total {x['n_over_total']:3d}  "
              f"<760 {x['pct_under_mean']:5.1f} %  P {x['mean_P_mean']:5.2f} W  rms {x['rms_mean']:5.2f} K  "
              f"solve {x['solve_ms_mean']:6.1f} ms")
    if o6.get("offline"):
        for g, names in o6["offline"]["groups"].items():
            M = o6["offline"]["models"]
            print(f"  offline {g:20s} seen {np.mean([M[n]['seen']['rmse_horizon_K'] for n in names]):6.2f} K  unseen "
                  f"{np.mean([M[n]['unseen']['rmse_horizon_K'] for n in names]):6.2f} K  latency "
                  f"{np.mean([M[n]['latency_cpu_batch1_ms']['median'] for n in names]):.3f} ms")
    for x in fsum:
        print(f"  family {x['family']} {x['group']:24s} >800 {x['n_over_total']:4d}  max T {x['max_T']:7.1f} K  "
              f"<760 {x['mean_pct_under']:5.1f} %")


if __name__ == "__main__":
    main()
