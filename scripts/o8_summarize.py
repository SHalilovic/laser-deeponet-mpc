#!/usr/bin/env python3
"""Summary of option O8 (results/O8S): start-up margins, settled check, Table 2 and family with the start-up margin,
next to the same O7 controllers without it (ref_o7), O2 'ens' (ref_o2) and the O5 policy (ref_o5).

    python scripts/o8_summarize.py [--variants msdh tide]

Every row is computed from the run logs (runs/<gate>/<id>.npz) with one function, for three step ranges:
settled k >= 10 (as every table of the paper), start-up k < 10 and all steps. Policies: summed over seeds 0-2.
Files: startup_margins.csv, table2.csv, family.csv, family_summary.csv, summary.json.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import ref_dir                                    # noqa: E402
from lmpc import startup as S                    # noqa: E402
from lmpc.common import read_json, write_json    # noqa: E402
from lmpc.data.family import family_paths        # noqa: E402
from lmpc.experiments import EVAL_PATHS          # noqa: E402

OUT = ROOT / "results" / S.GATE_S
TU, TL = 800.0, 760.0


def stats(files):
    """Metrics of a group of runs (one file per seed or one file): steps over 800 K (summed), max T, % < 760 K and %
    inside the window (pooled), for k >= 10, k < 10 and all steps."""
    files = [f for f in files if f is not None and Path(f).exists()]
    if not files:
        return None
    T = [np.load(f)["truth"] for f in files]
    P = [np.load(f)["P"] for f in files]
    out = dict(n_runs=len(files))
    for tag, sl in (("settled", slice(S.K_SU, None)), ("startup", slice(0, S.K_SU)), ("all", slice(None))):
        x = np.concatenate([t[sl] for t in T])
        out[tag] = dict(n_over=int((x > TU).sum()), max_T=float(x.max()), pct_under=float(100 * (x < TL).mean()),
                        pct_in=float(100 * ((x >= TL) & (x <= TU)).mean()),
                        mean_P=float(np.concatenate([p[sl] for p in P]).mean()))
    return out


def run_file(base, gate, rid):
    return base / "runs" / gate / f"{rid}.npz"


def rows_for(v):
    """{controller label: {path: [files]}} for Table 2 and the family."""
    V = S.VARIANTS[v]
    g8, o7 = S.gates(v), V["o7"]
    ref7, ref2, ref5 = ref_dir("o7"), ref_dir("o2"), ref_dir("o5")
    pols = S.policy_names(v)
    paths = list(EVAL_PATHS) + [g["name"] for g in family_paths()]
    fam = {g["name"] for g in family_paths()}

    def mpc8(p):
        return [run_file(ROOT, g8["family"], f"F__{p}__{V['ens']}__startup")] if p in fam else \
               [run_file(ROOT, g8["table2"], f"T2__{V['ens']}__startup__{p}")]

    def mpc7(p):
        return [run_file(ref7, f"{o7}F", f"F__{p}__{V['ens']}__margin")] if p in fam else \
               [run_file(ref7, f"{o7}T", f"T2__{V['ens']}__margin__{p}")]

    def o2(p):
        return [run_file(ref2, "O2F", f"F__{p}__ens__margin")] if p in fam else [run_file(ref2, "O2T", f"T2__ens__margin__{p}")]

    def pol(base, gate, names, p):
        tag = "PF" if p in fam else "PO"
        return [run_file(base, gate, f"{tag}__{n}__filter__{p}") for n in names]

    groups = {
        f"{V['ens']} MPC + start-up margin (O8)": {p: mpc8(p) for p in paths},
        f"{V['ens']} MPC (O7)": {p: mpc7(p) for p in paths},
        f"{V['prefix']} s0-s2 policy + start-up margin (O8)": {p: pol(ROOT, g8["eval"], pols, p) for p in paths},
        f"{V['prefix']} s0-s2 policy (O7)": {p: pol(ref7, f"{o7}E", pols, p) for p in paths},
        "O2 ens MPC (reference)": {p: o2(p) for p in paths},
        "O5 epol s0-s2 policy (reference)": {p: pol(ref5, "O5E", [f"epol_s{s}" for s in range(3)], p) for p in paths},
    }
    return groups


def fmt(x):
    return "" if x is None else (f"{x:.1f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(S.VARIANTS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(rule=S.__doc__.split("Rule (fixed before the runs)")[1].split("Evaluation")[0].strip(), variants={})
    m_rows, t_rows, f_rows, fs_rows = [], [], [], []
    fams = {g["name"]: g["family"] for g in family_paths()}
    for v in a.variants:
        V = S.VARIANTS[v]
        sv = dict(title=V["title"], startup={}, settled_check=None, table2={}, family={})
        for c in S.controllers(v):
            f = S.su_file(v, c)
            rounds = []
            r = 0
            while S.su_round_file(v, c, r).exists():
                rounds.append(read_json(S.su_round_file(v, c, r)))
                r += 1
            d = read_json(f) if f.exists() else None
            sv["startup"][c] = dict(deployed=d, rounds=[{k: x[k] for k in ("round", "delta_su_used_K", "delta_su_next_K",
                                                                            "quantile_unclipped_K", "change_K", "n", "startup",
                                                                            "bootstrap90_quantile_K")} for x in rounds])
            if d:
                m_rows.append(dict(variant=v, controller=c, settled_K=" ".join(f"{x:.2f}" for x in d["delta_settled_K"]),
                                   startup_K=" ".join(f"{x:.2f}" for x in d["delta_su_K"]), rounds=d["rounds_run"],
                                   converged=d["converged"],
                                   q95_unclipped_K=" ".join(f"{x:.2f}" for x in rounds[-1]["quantile_unclipped_K"]),
                                   n=rounds[-1]["n"]))
        ck = ROOT / "results" / S.gates(v)["check"] / "settled_check.json"
        if ck.exists():
            c = read_json(ck)
            sv["settled_check"] = {k: c[k] for k in ("delta_o7_K", "delta_check_K", "change_K", "within_tol",
                                                     "startup_quantile_on_scans_K")}
        for label, per in rows_for(v).items():
            for p in EVAL_PATHS:
                s = stats(per[p])
                sv["table2"].setdefault(label, {})[p] = s
                if s:
                    t_rows.append(dict(variant=v, controller=label, path=p, runs=s["n_runs"],
                                       **{f"{t}_{k}": fmt(s[t][k]) for t in ("settled", "startup", "all")
                                          for k in ("n_over", "max_T", "pct_under", "pct_in")}))
            agg = {}
            for g in family_paths():
                s = stats(per[g["name"]])
                if s is None:
                    continue
                f_rows.append(dict(variant=v, controller=label, path=g["name"], family=g["family"], runs=s["n_runs"],
                                   **{f"{t}_{k}": fmt(s[t][k]) for t in ("settled", "startup")
                                      for k in ("n_over", "max_T", "pct_under")}))
                a_ = agg.setdefault(fams[g["name"]], dict(settled_n_over=0, startup_n_over=0, settled_max_T=0.0,
                                                          startup_max_T=0.0, paths=0))
                a_["settled_n_over"] += s["settled"]["n_over"]
                a_["startup_n_over"] += s["startup"]["n_over"]
                a_["settled_max_T"] = max(a_["settled_max_T"], s["settled"]["max_T"])
                a_["startup_max_T"] = max(a_["startup_max_T"], s["startup"]["max_T"])
                a_["paths"] += 1
            sv["family"][label] = agg
            for fam, x in sorted(agg.items()):
                fs_rows.append(dict(variant=v, controller=label, family=fam, paths=x["paths"],
                                    settled_n_over=x["settled_n_over"], settled_max_T=fmt(x["settled_max_T"]),
                                    startup_n_over=x["startup_n_over"], startup_max_T=fmt(x["startup_max_T"])))
        summary["variants"][v] = sv
    for name, rows in (("startup_margins.csv", m_rows), ("table2.csv", t_rows), ("family.csv", f_rows),
                       ("family_summary.csv", fs_rows)):
        if rows:
            with (OUT / name).open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    write_json(OUT / "summary.json", summary)
    for r in m_rows:
        print(f"{r['variant']} {r['controller']}: start-up margins {r['startup_K']} K (settled {r['settled_K']} K), "
              f"{r['rounds']} rounds, converged {r['converged']}")
    for r in fs_rows:
        print(f"{r['variant']} {r['controller']:45s} {r['family']}: settled > 800 K {r['settled_n_over']:3d} (max {r['settled_max_T']}), "
              f"start-up > 800 K {r['startup_n_over']:3d} (max {r['startup_max_T']})")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
