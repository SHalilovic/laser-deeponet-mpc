#!/usr/bin/env python3
"""Progress of the O7 lanes: state of every lane and finished / expected runs per gate."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import options as O                    # noqa: E402
from lmpc.mpc import calib_opt as CO             # noqa: E402
from lmpc.policy import o7 as P7                 # noqa: E402


def count(gate):
    d = ROOT / "results" / gate / "runs"
    if not d.exists():
        return 0, 0
    return len([f for f in d.glob("*.json") if not f.name.endswith(".failed.json")]), len(list(d.glob("*.failed.json")))


def main():
    import os
    for l in ("prep", "mpc-tide", "mpc-msdh", "pol-tide", "pol-msdh", "final"):
        state = "done" if (ROOT / f"logs/O7_{l}.done").exists() else "FAILED" if (ROOT / f"logs/O7_{l}.failed").exists() else "-"
        pid = ROOT / f"logs/O7_{l}.pid"
        if state == "-" and pid.exists():
            try:
                os.kill(int(pid.read_text()), 0); state = "running"
            except (OSError, ValueError):
                state = "stopped"
        last = ""
        log = ROOT / f"logs/O7_{l}.log"
        if log.exists():
            lines = [x for x in log.read_text().splitlines() if "O7 " in x]
            last = lines[-1][:110] if lines else ""
        print(f"{l:9s} {state:8s} {last}")
    trained = [n for n in O.TIDE + O.MSDH if (ROOT / "models" / n / "meta.json").exists()]
    print(f"models complete: {len(trained)} of 10")
    for opt in ("O7A", "O7B"):
        r = CO.next_round(opt)
        n_cal = len(CO.cal_jobs(opt, 0))
        done, fail = count(f"{opt}C")
        print(f"{opt}: calibration {'done' if r == 'done' else f'round {r}'} ({done} runs, {fail} failed; {n_cal} per round)", end="")
        for g, n in ((f"{opt}T", len(O.table2_jobs(opt))), (f"{opt}F", len(O.family_jobs(opt)))):
            d, f = count(g)
            print(f"; {g} {d}/{n}" + (f" ({f} failed)" if f else ""), end="")
        v = "tide" if opt == "O7A" else "msdh"
        d, f = count(P7.VARIANTS[v]["gate_e"])
        npol = sum((ROOT / "policies" / P7.policy_name(v, s) / "meta.json").exists() for s in P7.SEEDS)
        print(f"; policies {npol}/3; {P7.VARIANTS[v]['gate_e']} {d}/{len(P7.eval_jobs(v))}" + (f" ({f} failed)" if f else ""))


if __name__ == "__main__":
    main()
