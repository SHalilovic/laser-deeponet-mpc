#!/usr/bin/env python3
"""Inputs of the option of this folder (ends with 'inputs OK'); run by the stage chains (run/stage.sh)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lmpc.common import ref_dir                                    # noqa: E402
from lmpc import options as O                  # noqa: E402


def main():
    opt = O.option()
    need = ["configs/solver_production.json", "legacy/get_laser_path_functions.py"]
    need += [f"models/main_corner_s{s}/{f}" for s in range(5) for f in ("meta.json", "model.pth", "norm.npz")]
    if opt == "O3":
        need += ["results/G5/delta.json", "data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data/manifest_G3.json"]
    if opt == "O4":
        need += [f"models/margin_{v}/{f}" for v in "AB" for f in ["meta.json"] + [f"net_s{s}.npz" for s in range(5)]]
    if opt == "O5":
        need += ["data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data_o5/O2C_delta.json"]
    if opt == "O6":
        need += ["data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data/manifest_G3.json"]
        need += [f"models/{m}_s{s}/{f}" for m in ("lstm", "ssar") for s in range(3) for f in ("meta.json", "model.pth", "norm.npz")]
        if (ROOT / "data/manifest_G3.json").exists():
            man = json.loads((ROOT / "data/manifest_G3.json").read_text())
            need += [f"runs/data_G3/{r['file']}" for r in man["S1"] + man["S4"]]
    if opt == "O7":
        need += ["data/windows/S1_Nh5_temps.npz", "data/splits_G3.json", "data/manifest_G3.json"]
        need += [f"models/{m}_s{s}/{f}" for m in ("lstm", "ssar") for s in range(3) for f in ("meta.json", "model.pth", "norm.npz")]
        need += [f"models/tide_L10_s{s}/{f}" for s in range(3) for f in ("meta.json", "model.pth", "norm.npz")]
        if (ROOT / "data/manifest_G3.json").exists():
            man = json.loads((ROOT / "data/manifest_G3.json").read_text())
            need += [f"runs/data_G3/{r['file']}" for r in man["S1"] + man["S4"]]
    if opt == "O8":
        need += [f"models/{m}_s{s}/{f}" for m in ("msdh", "tide_L10") for s in range(5) for f in ("meta.json", "model.pth", "norm.npz")]
        need += [f"models/tide_L10_s{s}/hist_norm.npz" for s in range(5)]
        need += [f"policies/{p}_s{s}/{f}" for p in ("hpol", "tpol") for s in range(3) for f in ("meta.json", "policy.pth")]
        need += [str((ref_dir("o7") / f"results/{g}/delta.json").relative_to(ROOT)) for g in ("O7AC", "O7BC")]
    miss = [f for f in need if not (ROOT / f).exists()]
    if opt == "O8" and not miss:
        from lmpc import startup as S
        for v, V in S.VARIANTS.items():
            try:
                d = S.settled(v)
            except Exception as exc:
                miss.append(f"O7 margins of {v}: {exc}")
                continue
            for p in S.policy_names(v):
                m = json.loads((ROOT / "policies" / p / "meta.json").read_text())
                if m.get("variant") != v or [float(x) for x in m["delta_K"]] != d:
                    miss.append(f"policies/{p} was not trained with the O7 margins of {v} (ref_o7/results/{V['o7']}C)")
        if len(S.su_paths()) != S.N_SU:
            miss.append("start-up paths")
    if opt == "O7":
        for s in range(3):
            mf = ROOT / f"models/tide_L10_s{s}/meta.json"
            if mf.exists():
                sp = json.loads(mf.read_text()).get("spec", {})
                if sp.get("L") != 10 or sp.get("use_layer_norm") is not False:
                    miss.append(f"tide_L10_s{s} is not the O6 TiDE with L = 10 and use_layer_norm = False")
        sel = ref_dir("o6") / "results" / "O6A" / "tide_selection.json"
        if sel.exists() and json.loads(sel.read_text()).get("selected_L") != 10:
            miss.append("O6 selected another look-back than L = 10 (ref_o6/results/O6A/tide_selection.json)")
    if opt == "O5" and (ROOT / "data_o5/O2C_delta.json").exists():
        mine = json.loads((ROOT / "data_o5/O2C_delta.json").read_text())["models"]["ens"]["delta_K"]
        ref = ref_dir("o2") / "results" / "O2C" / "delta.json"
        if ref.exists() and json.loads(ref.read_text())["models"]["ens"]["delta_K"] != mine:
            miss.append("data_o5/O2C_delta.json differs from ref_o2/results/O2C/delta.json (O2 'ens' margins)")
        for s in range(5):
            mf = ROOT / f"models/main_corner_s{s}/meta.json"
            if mf.exists() and json.loads(mf.read_text()).get("spec", {}).get("activation") != "silu":
                miss.append(f"main_corner_s{s} is not the SiLU model of v3")
    if opt == "O3" and (ROOT / "data" / "manifest_G3.json").exists():
        man = json.loads((ROOT / "data" / "manifest_G3.json").read_text())
        s4 = [r["file"] for r in man["S4"]]
        miss += [f"runs/data_G3/{f}" for f in s4 if not (ROOT / "runs" / "data_G3" / f).exists()]
    if opt == "O3":
        for s in range(5):
            m = json.loads((ROOT / f"models/main_corner_s{s}/meta.json").read_text()) if (ROOT / f"models/main_corner_s{s}/meta.json").exists() else {}
            if m and m.get("spec", {}).get("activation") != "silu":
                miss.append(f"main_corner_s{s} is not the SiLU model of v3")
    for d in ("results", "runs", "logs", "models"):
        if (ROOT / d).is_symlink():
            miss.append(f"{d}/ must be a folder of this bundle, not a link (new files are written there)")
    warn = [] if (ref_dir("v3") / "results" / "G6" / "runs").exists() else ["ref_v3 (v3 results) not found: summaries without the v3 reference"]
    if opt == "O5" and not (ref_dir("v3") / "results" / "G9" / "policy_vs_mpc.csv").exists():
        warn.append("ref_v3/results/G9/policy_vs_mpc.csv not found: summary without the v3 policy reference")
    if opt == "O6" and not (ref_dir("v3") / "results" / "G7" / "runs").exists():
        warn.append("ref_v3/results/G7/runs not found: family summary without the v3 seed-0 reference")
    if opt == "O7":
        for ref, f in (("ref_o5", "results/O5E/runs"), ("ref_o6", "results/O6T/runs"), ("ref_o6", "results/O6V/runs"),
                       ("ref_v3", "results/G7/runs")):
            if not (ref_dir(ref[4:]) / f).exists():
                warn.append(f"{ref}/{f} not found: summary without that reference")
    if opt == "O8":
        for ref, f in (("ref_o7", "runs/O7BE"), ("ref_o7", "runs/O7AE"), ("ref_o5", "runs/O5E")):
            if not (ref_dir(ref[4:]) / f).exists():
                warn.append(f"{ref}/{f} not found: summary without that reference")
    if opt in ("O4", "O5", "O6", "O7", "O8") and not (ref_dir("o2") / "results" / "O2T" / "runs").exists():
        warn.append("ref_o2 (O2 results) not found: summaries without the O2 'ens' reference")
    print(f"option {opt}: {O.OPTIONS[opt]['title']}")
    for w in warn:
        print("WARNING:", w)
    print("inputs OK" if not miss else "MISSING: " + ", ".join(miss[:20]) + (" ..." if len(miss) > 20 else ""))
    raise SystemExit(1 if miss else 0)


if __name__ == "__main__":
    main()
