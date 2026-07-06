"""V1h — confirm C2 across scale AND model family (vs entropy + REAL grad importance).

Runs the v1g C2 re-test on several models, saving a per-model parquet + a cumulative summary CSV
(written after each model so partial progress survives). Architecture-general (k_proj/qkv hooks).

    uv run python experiments/v1h_crossmodel.py
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v1g_real_grad import run, r2          # reuse the C2 re-test
from regime_ood.utils import RESULTS
warnings.filterwarnings("ignore")

MODELS = ["EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
          "HuggingFaceTB/SmolLM2-1.7B", "Qwen/Qwen2.5-1.5B"]


def main():
    summ = []
    for m in MODELS:
        short = m.split("/")[-1]
        try:
            df = run(m)
        except Exception as e:
            print(f"[skip] {short}: {str(e)[:120]}", flush=True)
            continue
        df.to_parquet(RESULTS / f"v1g_{short}.parquet")
        head = df.groupby(["layer", "head"]).mean(numeric_only=True).reset_index()
        row = {"model": short, "heads": len(head),
               "R2_entropy": round(r2(head, ["renyi2"]), 3),
               "R2_ent_proxy": round(r2(head, ["renyi2", "grad_proxy"]), 3),
               "R2_ent_HISreal": round(r2(head, ["renyi2", "his_real"]), 3),
               "corr_delta_HIS": round(head["delta"].corr(head["his_real"]), 3),
               "delta_mean": round(head["delta"].mean(), 3)}
        summ.append(row)
        pd.DataFrame(summ).to_csv(RESULTS / "v1h_crossmodel_summary.csv", index=False)
        print(f"DONE {short}: R2(delta~ent+HISreal)={row['R2_ent_HISreal']} "
              f"(ent alone {row['R2_entropy']}) delta_mean={row['delta_mean']}", flush=True)
    print("\n== cross-model C2 summary ==")
    if summ:
        print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
