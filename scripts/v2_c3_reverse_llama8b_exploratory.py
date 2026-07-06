"""EXPLORATORY (NOT pre-registered, NO gate, NOT used for the Llama C3 verdict).

부록 R: reverse transfer h->t is recorded "exploratory only". hotpot(600) train ->
trivia(600) eval, A=entropy vs B=ent+flat, paired one-sided DeLong (B>A) + flatness-alone
reverse transfer vs 0.5. Reuses LOCKED estimators from v2_c3_residual_test.py.

  uv run python scripts/v2_c3_reverse_llama8b_exploratory.py
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_c3_residual_test import delong_paired, delong_vs_chance, scores

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
SUMM = RES / "v2_c3_reverse_llama8b_summary.json"


def main():
    Lt = np.load(RES / "v2_qsec_llama8b_trivia.npz")
    Lh = np.load(RES / "v2_qsec_llama8b_hotpot.npz")
    yt, yh = Lt["y"].astype(int), Lh["y"].astype(int)
    XtA, XtB = Lt["Xe"], np.hstack([Lt["Xe"], Lt["Xf"]])
    XhA, XhB = Lh["Xe"], np.hstack([Lh["Xe"], Lh["Xf"]])

    out = {"model": "meta-llama/Llama-3.1-8B-Instruct",
           "status": "EXPLORATORY (not pre-registered, no gate, not used for the C3 verdict)"}
    sA = scores(XhA, yh, XtA)               # scaler fit on hotpot (train side here)
    sB = scores(XhB, yh, XtB)
    out["reverse_h2t_AvsB"] = delong_paired(yt, sA, sB)
    sF = scores(Lh["Xf"], yh, Lt["Xf"])
    out["reverse_h2t_flatness_alone_vs_chance"] = delong_vs_chance(yt, sF)

    json.dump(out, open(SUMM, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
