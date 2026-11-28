"""Folders of the paper scripts: --root is the merged tree with data/, runs/ and results/ (default: the repository
root, after the archives are unpacked there), --out the folder for the figures and numbers (default: paper/output)."""
import argparse
from pathlib import Path

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
_ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "output")
_a, _ = _ap.parse_known_args()
ROOT, OUT = _a.root.resolve(), _a.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
