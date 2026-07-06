"""C3 flatness residual test -- Llama-3.1-8B-Instruct replication (docs/c3_preregistration.md 부록 R).

Confirmatory replication of the Qwen3-1.7B Stage 4 (scripts/v2_c3_residual_test.py): same
estimators and gate, only the inputs change to Llama. Imports the LOCKED DeLong / classifier
functions from v2_c3_residual_test.py verbatim -- no re-implementation.

Main: trivia(600) train -> hotpot(600) eval. A=entropy(1024) vs B=entropy+flatness(2048),
paired one-sided DeLong (B > A). Gate: PASS p<.05 & dAUC>=+.02 / WEAK p<.05 / FAIL p>=.05.
Sub-1: flatness-only transfer AUROC vs 0.5 (one-sided, DeLong SE).
Sub-2 (reference): trivia ID & hotpot ID, 5-fold (rs=0), per-fold paired DeLong.
Sensitivities (부록 R registered set): C in {0.01,0.1,1.0}; hotpot-eval excl truncated / excl parse_fail.

NOT run (not registered in 부록 R for Llama; recorded as skipped):
- B' (heads93): Qwen3-specific 448d |r_trivia|>0.9 list, not applicable to Llama 1024d.
- C3b dilution: Llama q-only features were never extracted (re-extraction forbidden).

Scaler is fit on the SOURCE (trivia) only -- inherited from scores() which fits on Xtr.

  uv run python scripts/v2_c3_residual_llama8b.py
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_c3_residual_test import delong_paired, delong_vs_chance, scores  # LOCKED estimators

SEED = 0
SUMM = RES / "v2_c3_residual_llama8b_summary.json"


def main():
    Lt = np.load(RES / "v2_qsec_llama8b_trivia.npz")
    Lh = np.load(RES / "v2_qsec_llama8b_hotpot.npz")
    assert np.array_equal(Lt["i"], Lt["i"]) and np.array_equal(Lh["i"], Lh["i"])
    yt, yh = Lt["y"].astype(int), Lh["y"].astype(int)
    XtA, XhA = Lt["Xe"], Lh["Xe"]                          # A: entropy 1024d
    XtF, XhF = Lt["Xf"], Lh["Xf"]                          # flatness alone 1024d
    XtB = np.hstack([XtA, XtF]); XhB = np.hstack([XhA, XhF])   # B: 2048d
    trunc_h, pfail_h = Lh["truncated"], Lh["parse_fail"]

    out = {"model": "meta-llama/Llama-3.1-8B-Instruct",
           "preregistration": "docs/c3_preregistration.md 부록 R (replication of v2_c3_residual_test.py)",
           "n": {"trivia": int(len(yt)), "hotpot": int(len(yh))},
           "dims": {"entropy_A": int(XtA.shape[1]), "ent+flat_B": int(XtB.shape[1])},
           "skipped": {
               "Bprime_heads93": "Qwen3-specific (448d |r_trivia|>0.9); not registered for Llama in 부록 R",
               "C3b_dilution": "Llama q-only features not extracted (re-extraction forbidden); not registered in 부록 R"}}

    # ---- MAIN: transfer trivia->hotpot, A vs B, paired DeLong one-sided (scaler fit on trivia) ----
    sA = scores(XtA, yt, XhA)
    sB = scores(XtB, yt, XhB)
    main_t = delong_paired(yh, sA, sB)
    if main_t["p_one_sided"] < 0.05 and main_t["dAUC"] >= 0.02:
        gate = "C3-PASS"
    elif main_t["p_one_sided"] < 0.05:
        gate = "C3-WEAK"
    else:
        gate = "C3-FAIL"
    out["main_transfer_AvsB"] = main_t
    out["gate"] = (gate + " (p=" + format(main_t["p_one_sided"], ".4f")
                   + ", dAUC=" + format(main_t["dAUC"], "+.4f") + ")")

    # ---- Sub-1: flatness alone transfer vs chance ----
    sF = scores(XtF, yt, XhF)
    out["sub1_flatness_alone_transfer"] = delong_vs_chance(yh, sF)

    # ---- Sub-2 (reference): ID A vs B per fold ----
    sub2 = {}
    for name, X1, X2, yy in (("trivia_id", XtA, XtB, yt), ("hotpot_id", XhA, XhB, yh)):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        folds = []
        for tr, te in skf.split(X1, yy):
            a = scores(X1[tr], yy[tr], X1[te])
            b = scores(X2[tr], yy[tr], X2[te])
            r = delong_paired(yy[te], a, b)
            folds.append({"aucA": r["aucA"], "aucB": r["aucB"], "dAUC": r["dAUC"],
                          "p_one_sided": r["p_one_sided"]})
        sub2[name] = {"folds": folds,
                      "mean_aucA": float(np.mean([f["aucA"] for f in folds])),
                      "mean_aucB": float(np.mean([f["aucB"] for f in folds])),
                      "mean_dAUC": float(np.mean([f["dAUC"] for f in folds]))}
    out["sub2_id_reference"] = sub2

    # ---- AUROC table extras: flatness-alone ID ----
    fl_id = {}
    for name, XF, yy in (("trivia_id", XtF, yt), ("hotpot_id", XhF, yh)):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        aucs = [roc_auc_score(yy[te], scores(XF[tr], yy[tr], XF[te])) for tr, te in skf.split(XF, yy)]
        fl_id[name] = {"mean": float(np.mean(aucs)), "std": float(np.std(aucs))}
    out["flatness_alone_id"] = fl_id

    # ---- C sensitivity (main transfer) ----
    c_sens = {}
    for C in (0.01, 0.1, 1.0):
        a = scores(XtA, yt, XhA, C); b = scores(XtB, yt, XhB, C)
        r = delong_paired(yh, a, b)
        c_sens[str(C)] = {"aucA": r["aucA"], "aucB": r["aucB"], "dAUC": r["dAUC"],
                          "p_one_sided": r["p_one_sided"]}
    out["C_sensitivity_transfer"] = c_sens

    # ---- eval-subset sensitivities (hotpot side) ----
    subs = {}
    for nm, mask in (("excl_truncated", ~trunc_h), ("excl_parse_fail", ~pfail_h)):
        r = delong_paired(yh[mask], sA[mask], sB[mask])
        subs[nm] = {"n": int(mask.sum()), "aucA": r["aucA"], "aucB": r["aucB"],
                    "dAUC": r["dAUC"], "p_one_sided": r["p_one_sided"]}
    out["eval_subset_sensitivity"] = subs

    json.dump(out, open(SUMM, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("GATE:", out["gate"])


if __name__ == "__main__":
    main()
