"""prereg v2-sym Stage C+D — unified labels + SYMMETRIC transfer test (Llama-3.1-8B).

Run ONLY after Stage B scale gate passes. Imports the LOCKED estimators
(delong_paired, delong_vs_chance, scores) from v2_c3_residual_test.py verbatim.

Stage C (unified label): correct = (single-gold normalized EM) OR (token-F1 > 0.5), computed
IDENTICALLY for both domains from the label jsonl (parsed_answer vs gold). Removes the
trivia(alias-EM)/hotpot(single-EM) asymmetry. Existing asymmetric label kept for sensitivity.

Stage D:
  PRIMARY = normalized-entropy features (A=Xe_norm 1024 vs B=Xe_norm+Xf 2048), UNIFIED label,
            trivia->hotpot, paired one-sided DeLong (B>A). scaler fit on trivia only.
            Gate: PASS p<.05 & dAUC>=+.02 / WEAK p<.05 / FAIL p>=.05.
  Sub-1   = flatness-alone transfer vs 0.5 (unified label).
  Sub-2   = trivia ID / hotpot ID, 5-fold A vs B (norm features, unified label).
  Sens    = raw-entropy features (A'); asymmetric label; C grid {0.01,0.1,1.0}.
  Reverse = hotpot->trivia, EXPLORATORY only (not gated, not the verdict).

  uv run python scripts/v2_c3_sym_stageD.py
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_c3_residual_test import delong_paired, delong_vs_chance, scores  # LOCKED
from v2_regate_trivia_llama8b import normalize_answer
from v2_regate_hotpot_llama8b import f1_token

SEED = 0
SUMM = RES / "v2_c3_sym_llama8b_summary.json"
TRI_JSONL = RES / "v2_regate_trivia_llama8b_n600.jsonl"
HOT_JSONL = RES / "v2_regate_hotpot_llama8b_n600.jsonl"


def unified_labels(jsonl_path):
    """correct = single-gold normalized EM OR token-F1>0.5 (identical both domains)."""
    rows = {}
    for l in open(jsonl_path):
        r = json.loads(l)
        rows[r["i"]] = r
    n = len(rows)
    y = np.zeros(n, dtype=int)
    for i in range(n):
        r = rows[i]
        p = r.get("parsed_answer")
        g = r["gold"]
        if p is None:
            y[i] = 0
            continue
        em = int(normalize_answer(p) == normalize_answer(g))
        f1 = f1_token(p, g)
        y[i] = int(em or f1 > 0.5)
    return y


def gate_of(r):
    if r["p_one_sided"] < 0.05 and r["dAUC"] >= 0.02:
        g = "C3-PASS"
    elif r["p_one_sided"] < 0.05:
        g = "C3-WEAK"
    else:
        g = "C3-FAIL"
    return g + " (p=" + format(r["p_one_sided"], ".4f") + ", dAUC=" + format(r["dAUC"], "+.4f") + ")"


def ci(r):
    return [r["dAUC"] - 1.96 * r["se_diff"], r["dAUC"] + 1.96 * r["se_diff"]]


def id_ref(XA, XB, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = []
    for tr, te in skf.split(XA, y):
        a = scores(XA[tr], y[tr], XA[te]); b = scores(XB[tr], y[tr], XB[te])
        rr = delong_paired(y[te], a, b)
        folds.append({"aucA": rr["aucA"], "aucB": rr["aucB"], "dAUC": rr["dAUC"]})
    return {"mean_aucA": float(np.mean([f["aucA"] for f in folds])),
            "mean_aucB": float(np.mean([f["aucB"] for f in folds])),
            "mean_dAUC": float(np.mean([f["dAUC"] for f in folds])), "folds": folds}


def main():
    T = np.load(RES / "v2_qsec_sym_llama8b_trivia.npz")
    H = np.load(RES / "v2_qsec_sym_llama8b_hotpot.npz")

    # ---- Stage C: labels ----
    yt_u = unified_labels(TRI_JSONL); yh_u = unified_labels(HOT_JSONL)
    yt_a = T["y"].astype(int); yh_a = H["y"].astype(int)   # existing asymmetric (alias / single)
    stageC = {
        "unified_rule": "EM(single-gold,normalized) OR token-F1>0.5, identical both domains",
        "acc_unified": {"trivia": float(yt_u.mean()), "hotpot": float(yh_u.mean())},
        "acc_asymmetric_existing": {"trivia_aliasEM": float(yt_a.mean()),
                                    "hotpot_singleEM": float(yh_a.mean())},
        "class_balance_unified": {"trivia": np.bincount(yt_u).tolist(),
                                  "hotpot": np.bincount(yh_u).tolist()}}

    XtAn, XhAn = T["Xe_norm"], H["Xe_norm"]            # primary feature: normalized entropy
    XtAr, XhAr = T["Xe_raw"], H["Xe_raw"]              # sensitivity feature: raw entropy
    XtF, XhF = T["Xf"], H["Xf"]
    XtBn = np.hstack([XtAn, XtF]); XhBn = np.hstack([XhAn, XhF])
    XtBr = np.hstack([XtAr, XtF]); XhBr = np.hstack([XhAr, XhF])

    out = {"prereg": "v2-sym Stage C+D (Llama-3.1-8B; symmetric q-rows + key-count-normalized "
                     "entropy + unified label). Original confounded C3 preserved separately.",
           "n": {"trivia": int(len(yt_u)), "hotpot": int(len(yh_u))},
           "primary_definition": "A=Xe_norm(1024) vs B=Xe_norm+Xf(2048), unified label, t->h, "
                                 "paired DeLong B>A, scaler fit on trivia only",
           "stageC_labels": stageC}

    # ---- PRIMARY ----
    sA = scores(XtAn, yt_u, XhAn); sB = scores(XtBn, yt_u, XhBn)
    pr = delong_paired(yh_u, sA, sB)
    pr["ci95_dAUC"] = ci(pr)
    out["primary_transfer_AvsB"] = pr
    out["gate"] = gate_of(pr)

    # ---- Sub-1 flatness alone vs chance (unified) ----
    sF = scores(XtF, yt_u, XhF)
    out["sub1_flatness_alone_transfer"] = delong_vs_chance(yh_u, sF)

    # ---- Sub-2 ID reference (norm features, unified) ----
    out["sub2_id_reference"] = {"trivia_id": id_ref(XtAn, XtBn, yt_u),
                                "hotpot_id": id_ref(XhAn, XhBn, yh_u)}

    # ---- Sensitivities ----
    sens = {}
    # feature: raw entropy (A')
    a = scores(XtAr, yt_u, XhAr); b = scores(XtBr, yt_u, XhBr)
    r = delong_paired(yh_u, a, b); r["ci95_dAUC"] = ci(r)
    sens["raw_entropy_feature_unified"] = r
    # label: asymmetric label, norm features
    a = scores(XtAn, yt_a, XhAn); b = scores(XtBn, yt_a, XhBn)
    r = delong_paired(yh_a, a, b); r["ci95_dAUC"] = ci(r)
    sens["asymmetric_label_normfeat"] = r
    # C grid (primary feature+label)
    cg = {}
    for C in (0.01, 0.1, 1.0):
        a = scores(XtAn, yt_u, XhAn, C); b = scores(XtBn, yt_u, XhBn, C)
        rr = delong_paired(yh_u, a, b)
        cg[str(C)] = {"aucA": rr["aucA"], "aucB": rr["aucB"], "dAUC": rr["dAUC"],
                      "p_one_sided": rr["p_one_sided"]}
    sens["C_grid_primary"] = cg
    out["sensitivities"] = sens

    # ---- comparison vs original confounded C3 ----
    try:
        orig = json.load(open(RES / "v2_c3_residual_llama8b_summary.json"))["main_transfer_AvsB"]
        out["comparison_vs_confounded_C3"] = {
            "confounded": {"aucA": orig["aucA"], "aucB": orig["aucB"], "dAUC": orig["dAUC"],
                           "p_one_sided": orig["p_one_sided"]},
            "symmetric_primary": {"aucA": pr["aucA"], "aucB": pr["aucB"], "dAUC": pr["dAUC"],
                                  "p_one_sided": pr["p_one_sided"]}}
    except Exception as e:
        out["comparison_vs_confounded_C3"] = {"error": str(e)}

    # ---- reverse h->t EXPLORATORY ----
    sAr = scores(XhAn, yh_u, XtAn); sBr = scores(XhBn, yh_u, XtBn)
    rev = delong_paired(yt_u, sAr, sBr); rev["ci95_dAUC"] = ci(rev)
    out["reverse_h2t_exploratory"] = {"status": "EXPLORATORY (not gated, not the verdict)", **rev}

    json.dump(out, open(SUMM, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("GATE:", out["gate"])


if __name__ == "__main__":
    main()
