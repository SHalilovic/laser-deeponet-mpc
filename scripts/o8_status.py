#!/usr/bin/env python3
"""Progress of the O8 lanes: state of every lane, start-up rounds and finished / expected runs per gate."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc import startup as S                    # noqa: E402
from lmpc.common import read_json                # noqa: E402


def count(gate, prefix=""):
    d = ROOT / "results" / gate / "runs"
    if not d.exists():
        return 0, 0
    ok = [f for f in d.glob(f"{prefix}*.json") if not f.name.endswith(".failed.json")]
    return len(ok), len(list(d.glob(f"{prefix}*.failed.json")))


def main():
    for l in ("mpc-msdh", "pol-msdh", "mpc-tide", "pol-tide", "final"):
        state = "done" if (ROOT / f"logs/O8_{l}.done").exists() else "FAILED" if (ROOT / f"logs/O8_{l}.failed").exists() else "-"
        pid = ROOT / f"logs/O8_{l}.pid"
        if state == "-" and pid.exists():
            try:
                os.kill(int(pid.read_text()), 0)
                state = "running"
            except (OSError, ValueError):
                state = "stopped"
        last = ""
        log = ROOT / f"logs/O8_{l}.log"
        if log.exists():
            lines = [x for x in log.read_text().splitlines() if "O8 " in x or x.startswith("round") or x.startswith("deployed")]
            last = lines[-1][:120] if lines else ""
        print(f"{l:9s} {state:8s} {last}")
    for v in S.VARIANTS:
        g = S.gates(v)
        parts = []
        for c, kind in S.controllers(v).items():
            r = S.next_round(v, c)
            per_round = S.N_SU * (1 if kind == "mpc" else len(S.POLICY_SEEDS))
            d, f = count(g["su"], f"SU_r{r}__{c}" if r != "done" else f"SU_r__{c}")
            if r == "done":
                su = read_json(S.su_file(v, c))["delta_su_K"] if S.su_file(v, c).exists() else None
                parts.append(f"{c} start-up done" + (f" ({', '.join(f'{x:.1f}' for x in su)} K)" if su else ""))
            else:
                parts.append(f"{c} start-up round {r}: {d}/{per_round}" + (f" ({f} failed)" if f else ""))
        for step, n in (("check", len(S.check_jobs(v))), ("table2", len(S.table2_jobs(v))), ("family", len(S.family_jobs(v))),
                        ("eval", len(S.eval_jobs(v)))):
            d, f = count(g[step])
            parts.append(f"{g[step]} {d}/{n}" + (f" ({f} failed)" if f else ""))
        print(f"{v}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
