"""V2 — causal/OOD (C3 + C4). Scaffold: demo runs the C3 metric on synthetic data.

Real run needs the `models` extra + an OOD set (ImageNet-C 2510.18358 / domain-transfer QA).
Controls (mandatory): match controls by layer (2602.16740); watch backup/suppression heads
(2601.04398); evaluate under REAL distribution shift to separate from U-Hop (2404.03827).

    uv run python experiments/v2_ood.py --demo
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood.ood import demo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo or True:
        print("== V2 demo: mean ablation asymmetry (OOD drop / ID drop) by regime ==")
        print(demo().round(3).to_string())
        print("\n(real run: implement matched_ablation + pruning_compare in regime_ood.ood)")


if __name__ == "__main__":
    main()
