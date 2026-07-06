"""V0 — instrument calibration. Runs with numpy only (no model, no GPU).

Sweep intended regime x beta x seed, build patterns, measure (k_eff, Delta_group),
classify, and report how often the measured regime matches the intended one.
PASS if the (k_eff, Delta) plane separates the three regimes cleanly.

    uv run python experiments/v0_calibration.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood import make_regime, hopfield_step, k_eff, cluster_separation, classify  # noqa: E402
from regime_ood.utils import RESULTS, set_seed  # noqa: E402


def run(betas=(0.5, 1.0, 2.0, 4.0), seeds=range(8), dim=32):
    set_seed(0)
    rows = []
    for kind in ("single", "metastable", "averaging"):
        for seed in seeds:
            keys, query, intended = make_regime(kind, dim=dim, seed=seed)
            for beta in betas:
                w = hopfield_step(query, keys, beta)
                ke = k_eff(w)
                dg = cluster_separation(w, keys)
                pred = classify(ke, dg).value
                rows.append({"intended": intended, "beta": beta, "seed": seed,
                             "k_eff": ke, "delta_group": dg, "measured": pred})
    return pd.DataFrame(rows)


def main():
    df = run()
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "v0_results.csv", index=False)

    acc = float((df["intended"] == df["measured"]).mean())
    print("== V0 instrument calibration ==")
    print(f"rows={len(df)}  overall match={acc:.2%}\n")
    print("confusion (rows=intended, cols=measured):")
    conf = pd.crosstab(df["intended"], df["measured"])
    print(conf.to_string(), "\n")
    print("mean (k_eff, delta_group) by intended regime:")
    print(df.groupby("intended")[["k_eff", "delta_group"]].mean().round(3).to_string())
    print(f"\nsaved -> {RESULTS / 'v0_results.csv'}")
    print("GATE:", "PASS" if acc >= 0.80 else "REVIEW thresholds in regime_ood.regime")


if __name__ == "__main__":
    main()
