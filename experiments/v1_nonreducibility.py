"""V1 — non-reducibility of regime to entropy/grad (C2, load-bearing).

Real models: first extract per-head metrics, then run residual regression + partial corr +
matched-pair search.

    uv run python experiments/v1_nonreducibility.py --demo            # synthetic smoke
    uv run python experiments/v1_nonreducibility.py --model EleutherAI/pythia-160m  # needs [models]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood.nonreducibility import residual_regression, partial_correlation, find_matched_pairs  # noqa: E402
from regime_ood.utils import RESULTS  # noqa: E402


def demo_frame(n=300, seed=0):
    """Synthetic per-head table where delta has variance NOT explained by entropy/grad."""
    rng = np.random.default_rng(seed)
    renyi2 = rng.uniform(0, 3, n)
    grad_norm = 0.25 - (renyi2 / 3 - 0.5) ** 2 + rng.normal(0, 0.02, n)  # tied to spread
    delta = rng.uniform(0, 1.5, n) + 0.1 * renyi2                        # mostly independent axis
    target_ood = 0.5 * delta + 0.2 * renyi2 + rng.normal(0, 0.1, n)      # OOD uses BOTH
    return pd.DataFrame({"renyi2": renyi2, "grad_norm": grad_norm,
                         "delta": delta, "target_ood": target_ood})


def analyze(df: pd.DataFrame):
    rr = residual_regression(df, target="delta", controls=("renyi2", "grad_norm"))
    pc = partial_correlation(df, x="delta", y="target_ood", controls=("renyi2", "grad_norm")) \
        if "target_ood" in df else None
    pairs = find_matched_pairs(df)
    print("== V1 non-reducibility (C2) ==")
    print(f"R^2(delta ~ entropy+grad) = {rr['r2']:.3f}   (LOW => not reducible)")
    if pc:
        print(f"partial r(delta ; OOD | entropy,grad) = {pc['partial_r']:.3f} (p={pc['p']:.1e})")
    print(f"matched Q1/Q2 pairs (same entropy&grad, diff delta): {len(pairs)}")
    verdict = "SUPPORTS C2" if rr["r2"] < 0.5 and (not pc or pc["partial_r"] > 0) else "C2 AT RISK"
    print("VERDICT:", verdict)
    return rr, pc, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", type=str, default=None)
    args = ap.parse_args()
    if args.model:
        from regime_ood.extract import measure_attention
        from regime_ood.data_text import SAMPLE_TEXTS
        df = measure_attention(args.model, SAMPLE_TEXTS)
        df = df.rename(columns={"grad_proxy": "grad_norm"})
        df = df.dropna(subset=["renyi2", "grad_norm", "delta"]).reset_index(drop=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        df.to_parquet(RESULTS / "v1_headmetrics.parquet")
    else:
        df = demo_frame()
    analyze(df)


if __name__ == "__main__":
    main()
