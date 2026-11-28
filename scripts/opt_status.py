#!/usr/bin/env python3
"""One-line progress per step of the option of this folder (used by status.sh)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import options as O                       # noqa: E402


def count(gate, ids):
    d = ROOT / "results" / gate / "runs"
    done = sum((d / f"{i}.json").exists() for i in ids)
    failed = sum((d / f"{i}.failed.json").exists() for i in ids)
    return f"{done}/{len(ids)}" + (f" ({failed} FAILED)" if failed else "")


def status_o5():
    from lmpc.policy import o5 as C
    P = ROOT / "results" / C.GATE_P
    parts = [f"w_h {sum((P / 'wh' / f'w_h_{i}.json').exists() for i in range(3))}/3"
             + (" (selected)" if (P / "w_h_selection.json").exists() else ""),
             f"policies {sum((C.policy_dir(C.policy_name(s)) / 'meta.json').exists() for s in C.SEEDS)}/{len(C.SEEDS)}",
             "diagnose " + ("done" if (P / "policy_diagnostics.json").exists() else "no"),
             "evaluation " + count(C.GATE_E, [j["id"] for j in C.all_eval_jobs()]),
             "latency " + ("done" if (P / "latency.json").exists() else "no"),
             "check-cl " + ("done" if (P / "cl_equivalence.json").exists() else "no")]
    log = ROOT / "logs" / "O5_chain.log"
    last_line = log.read_text().strip().splitlines()[-1] if log.exists() and log.stat().st_size else "not started"
    print("O5 | " + " | ".join(parts) + f"\n     last: {last_line[:150]}")


def main():
    opt = O.option()
    if opt == "O5":
        return status_o5()
    g = O.gates(opt)
    parts = []
    if opt == "O3":
        from lmpc.data.cl_data import data_jobs
        parts.append("data " + count(g["data"], [j["id"] for j in data_jobs()]))
        w = (ROOT / "data_o3" / "windows" / "S1CL_Nh5_temps.npz").exists()
        nm = sum((ROOT / "models" / f"cl_corner_s{s}" / "meta.json").exists() for s in range(5))
        parts.append(f"windows {'yes' if w else 'no'}, models {nm}/5")
    try:
        from lmpc.mpc import calib_opt as CO
        r = CO.next_round(opt)
        if r == "done":
            n = sum(CO.round_file(opt, i).exists() for i in range(10))
            parts.append(f"calibration done ({n} rounds)")
        else:
            parts.append(f"calibration round {r}: " + count(g["cal"], [j["id"] for j in CO.cal_jobs(opt, r)]))
    except Exception as exc:                                    # before the inputs exist
        parts.append(f"calibration ? ({type(exc).__name__})")
    parts.append("table2 " + count(g["table2"], [j["id"] for j in O.table2_jobs(opt)]))
    parts.append("family " + count(g["family"], [j["id"] for j in O.family_jobs(opt)]))
    if opt == "O6":
        parts.append("v3 family s1-s2 " + count("O6V", [j["id"] for j in O.v3fam_jobs()]))
        nt = sum((ROOT / "models" / f"tide_L{L}_s{s}" / "meta.json").exists() for L in (10, 15, 20) for s in range(3))
        parts.append(f"TiDE models {nt}/9" + (", evaluated" if (ROOT / "results" / "O6A" / "offline_o6.json").exists() else ""))
    log = ROOT / "logs" / f"{opt}_chain.log"
    last_line = log.read_text().strip().splitlines()[-1] if log.exists() and log.stat().st_size else "not started"
    print(f"{opt} | " + " | ".join(parts) + f"\n     last: {last_line[:150]}")


if __name__ == "__main__":
    main()
