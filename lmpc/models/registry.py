"""All surrogate trainings of Revision 1 (implementation strategy WP5, model list).

The activation of every model except the selection runs and the LSTM is the one chosen
at gate G4 (results/G4/activation_selection.json, pre-registered rule in
select_activation()). Names are folder names under models/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ..common import ROOT, read_json

SELECTION_ACTS = ["silu", "gelu", "tanh", "relu"]
SEEDS = [0, 1, 2, 3, 4]
SELECTION_FILE = ROOT / "results" / "G4" / "activation_selection.json"
TIE_REL = 0.05


def selected_activation() -> Optional[str]:
    if SELECTION_FILE.exists():
        return read_json(SELECTION_FILE)["selected"]
    return None


def select_activation(val_rmse: Dict[str, float]) -> Dict:
    """Pre-registered rule: lowest validation horizon RMSE on held-out trajectories
    (seed 0, S1); models within 5 % of the best tie, and SiLU wins a tie."""
    best_act = min(val_rmse, key=val_rmse.get)
    best = val_rmse[best_act]
    ties = sorted(a for a, v in val_rmse.items() if v <= (1 + TIE_REL) * best)
    chosen = "silu" if "silu" in ties else best_act
    return dict(rule="lowest validation horizon RMSE (held-out runs, S1, seed 0); within 5 % = tie; "
                     "SiLU preferred on a tie", val_rmse_K=val_rmse, best=best_act, ties=ties,
                selected=chosen)


def _ms(name, data, seed, act, group, Nh=5, trunk="temps", p=100, width=128, split_seed=None):
    return dict(name=name, group=group, data=data, seed=seed, split_seed=seed if split_seed is None else split_seed,
                spec=dict(kind="msdeeponet", p=p, width=width, activation=act, trunk=trunk, horizon=Nh))


def model_list(act: Optional[str] = None) -> List[dict]:
    """act: the selected activation (None before selection; then only the selection group)."""
    out = [_ms(f"sel_{a}_S1_s0", "S1_Nh5_temps", 0, a, "selection") for a in SELECTION_ACTS]
    if act is None:
        return out
    for s in SEEDS:
        m = _ms(f"main_corner_s{s}", "S1_Nh5_temps", s, act, "main")
        if s == 0:
            m["alias_of"] = f"sel_{act}_S1_s0"        # identical configuration and seed
        out.append(m)
    for s in SEEDS:
        out.append(_ms(f"main_base_s{s}", "S2_Nh5_temps", s, act, "main"))
    for Nh in (3, 7, 10):
        out.append(_ms(f"abl_Nh{Nh}_s0", f"S1_Nh{Nh}_temps", 0, act, "ablation", Nh=Nh))
    for t in ("loc", "both"):
        out.append(_ms(f"abl_trunk_{t}_s0", f"S1_Nh5_{t}", 0, act, "ablation", trunk=t))
    for p in (50, 150):
        out.append(_ms(f"abl_p{p}_s0", "S1_Nh5_temps", 0, act, "ablation", p=p))
    for w in (64, 256):
        out.append(_ms(f"abl_w{w}_s0", "S1_Nh5_temps", 0, act, "ablation", width=w))
    for s in (0, 1, 2):
        out.append(dict(name=f"ssar_s{s}", group="baselines", data="S1_Nh5_temps", seed=s, split_seed=s,
                        spec=dict(kind="ssar", p=100, width=128, activation=act, trunk="tmax",
                                  horizon=1, deploy_horizon=5)))
        out.append(dict(name=f"lstm_s{s}", group="baselines", data="S1_Nh5_temps", seed=s, split_seed=s,
                        spec=dict(kind="lstm", hidden=128, layers=2, trunk="temps", horizon=5)))
    return out


def model_dir(name: str) -> Path:
    return ROOT / "models" / name
