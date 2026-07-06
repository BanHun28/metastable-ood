"""EXPLORATORY analyses (NOT pre-registered, NO gates, NOT used for the C3 verdict).

1. Reverse transfer: hotpot(600) train -> trivia(600) eval, A=entropy vs B=ent+flat,
   paired one-sided DeLong (B>A) + flatness-alone reverse transfer vs 0.5.
2. Symmetric-section transfer: trivia (question-row features, as always) train ->
   hotpot QUESTION-ONLY features (v2_qsec_*_hotpot_qonly.npz) eval, A vs B paired DeLong.
   Compared against the full-section transfer (C3 main) in one table.

Reuses the DeLong implementation from scripts/v2_c3_residual_test.py.

  uv run python scripts/v2_c3_reverse_exploratory.py
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_c3_residual_test import delong_paired, delong_vs_chance, scores

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
SUMM = RES / "v2_c3_reverse_summary.json"


def main():
    Et = np.load(RES / "v2_qsec_entropy_trivia.npz")
    Eh = np.load(RES / "v2_qsec_entropy_hotpot.npz")
    Ft = np.load(RES / "v2_qsec_flatness_trivia.npz")
    Fh = np.load(RES / "v2_qsec_flatness_hotpot.npz")
    Eq = np.load(RES / "v2_qsec_entropy_hotpot_qonly.npz")
    Fq = np.load(RES / "v2_qsec_flatness_hotpot_qonly.npz")
    yt, yh = Et["y"].astype(int), Eh["y"].astype(int)
    assert np.array_equal(Eq["y"].astype(int), yh) and np.array_equal(Fq["y"].astype(int), yh)

    XtA, XtB = Et["X"], np.hstack([Et["X"], Ft["X"]])
    XhA, XhB = Eh["X"], np.hstack([Eh["X"], Fh["X"]])
    XqA, XqB = Eq["X"], np.hstack([Eq["X"], Fq["X"]])

    out = {"status": "EXPLORATORY (not pre-registered, no gate, not used for the C3 verdict)"}

    # 1. reverse transfer hotpot -> trivia
    sA = scores(XhA, yh, XtA)
    sB = scores(XhB, yh, XtB)
    out["reverse_h2t_AvsB"] = delong_paired(yt, sA, sB)
    sF = scores(Fh["X"], yh, Ft["X"])
    out["reverse_h2t_flatness_alone_vs_chance"] = delong_vs_chance(yt, sF)

    # 2. symmetric-section transfer: trivia(question rows) -> hotpot q-only features
    sAq = scores(XtA, yt, XqA)
    sBq = scores(XtB, yt, XqB)
    out["symmetric_t2h_qonly_AvsB"] = delong_paired(yh, sAq, sBq)
    sFq = scores(Ft["X"], yt, Fq["X"])
    out["symmetric_t2h_qonly_flatness_alone_vs_chance"] = delong_vs_chance(yh, sFq)

    # comparison table vs full-section main transfer (from the C3 summary, fixed values)
    c3 = json.load(open(RES / "v2_c3_residual_summary.json"))
    mt = c3["main_transfer_AvsB"]
    out["comparison_table_t2h"] = {
        "full_section (C3 main, pre-registered)": {
            "aucA_entropy": mt["aucA"], "aucB_ent_flat": mt["aucB"],
            "dAUC": mt["dAUC"], "p_one_sided": mt["p_one_sided"]},
        "symmetric_qonly (exploratory)": {
            "aucA_entropy": out["symmetric_t2h_qonly_AvsB"]["aucA"],
            "aucB_ent_flat": out["symmetric_t2h_qonly_AvsB"]["aucB"],
            "dAUC": out["symmetric_t2h_qonly_AvsB"]["dAUC"],
            "p_one_sided": out["symmetric_t2h_qonly_AvsB"]["p_one_sided"]},
    }
    json.dump(out, open(SUMM, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
