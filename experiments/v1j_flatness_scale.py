"""V1j — confirm flatness (basin curvature) is reliable + entropy-independent across models."""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v1i_flatness import run, r2          # reuse measurement
from regime_ood.utils import RESULTS
warnings.filterwarnings("ignore")

MODELS = ["EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
          "HuggingFaceTB/SmolLM2-1.7B", "Qwen/Qwen2.5-1.5B"]


def splithalf(df, col, n=150):
    df = df.copy(); df["hid"] = df["layer"] * 1000 + df["head"]
    piv = df.pivot_table(index="hid", columns="sample", values=col)
    cols = list(piv.columns); rng = np.random.default_rng(0); rs = []
    for _ in range(n):
        rng.shuffle(cols)
        a, b = cols[:len(cols) // 2], cols[len(cols) // 2:]
        ma, mb = piv[a].mean(1), piv[b].mean(1); mk = ma.notna() & mb.notna()
        rs.append(np.corrcoef(ma[mk], mb[mk])[0, 1])
    r = float(np.mean(rs)); return 2 * r / (1 + r)


def main():
    summ = []
    for m in MODELS:
        short = m.split("/")[-1]
        try:
            df = run(m)
        except Exception as e:
            print(f"[skip] {short}: {str(e)[:110]}", flush=True); continue
        df.to_parquet(RESULTS / f"v1i_{short}.parquet")
        head = df.groupby(["layer", "head"]).mean(numeric_only=True).reset_index()
        row = {"model": short, "heads": len(head),
               "rel_sharp": round(splithalf(df, "sharpness"), 3),
               "rel_delta": round(splithalf(df, "delta"), 3),
               "R2_sharp_entropy": round(r2(head, ["renyi2"], "sharpness"), 3),
               "R2_delta_entropy": round(r2(head, ["renyi2"], "delta"), 3),
               "corr_sharp_delta": round(head["sharpness"].corr(head["delta"]), 3)}
        summ.append(row)
        pd.DataFrame(summ).to_csv(RESULTS / "v1j_flatness_scale.csv", index=False)
        print(f"DONE {short}: rel_sharp={row['rel_sharp']} R2(sharp~ent)={row['R2_sharp_entropy']}", flush=True)
    if summ:
        print("\n== flatness across models ==")
        print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
