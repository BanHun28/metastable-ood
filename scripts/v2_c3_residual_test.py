"""C3 flatness residual test per docs/c3_preregistration.md (+A1, A2).

Main: trivia(600) train -> hotpot(600) eval. A=entropy(448) vs B=entropy+flatness(896),
paired one-sided DeLong (B > A). Gate: PASS p<.05 & dAUC>=+.02 / WEAK p<.05 / FAIL p>=.05.
Sub-1: flatness-only transfer AUROC vs 0.5 (one-sided, DeLong SE).
Sub-2 (reference): trivia ID & hotpot ID, 5-fold (rs=0), per-fold paired DeLong.
B' sensitivity (Amendment 2): drop the 93 |r_trivia|>0.9 flatness columns (803d).
Sensitivities: C in {0.01,0.1,1.0}; hotpot-eval excl truncated / excl parse_fail.

DeLong: standard placement-based covariance for correlated AUCs on the same test set
(numpy only). One-sided p via normal CDF.

  uv run python scripts/v2_c3_residual_test.py
"""
import json, warnings
from pathlib import Path
import numpy as np
from scipy.stats import norm
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
SEED = 0
SUMM = RES / "v2_c3_residual_summary.json"


# ---------- DeLong (placement-based) ----------
def _placements(y, s):
    """V10 (per positive) and V01 (per negative) placement values, with tie=0.5."""
    pos = s[y == 1]
    neg = s[y == 0]
    m, n = len(pos), len(neg)
    # rank-based midrank computation
    def midrank(x):
        order = np.argsort(x)
        z = x[order]
        cum = np.zeros(len(x))
        i = 0
        while i < len(x):
            j = i
            while j < len(x) and z[j] == z[i]:
                j += 1
            cum[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        out = np.empty(len(x))
        out[order] = cum
        return out
    allv = np.concatenate([pos, neg])
    rall = midrank(allv)
    rpos = midrank(pos)
    rneg = midrank(neg)
    V10 = (rall[:m] - rpos) / n                       # per positive
    V01 = 1.0 - (rall[m:] - rneg) / m                 # per negative
    auc = V10.mean()
    return auc, V10, V01


def delong_paired(y, sA, sB):
    """Paired DeLong for two scores on the same test set. Returns aucA, aucB, seA, seB,
    se_diff, z (B-A), one-sided p for B>A."""
    aucA, V10A, V01A = _placements(y, sA)
    aucB, V10B, V01B = _placements(y, sB)
    m, n = len(V10A), len(V01A)
    s10 = np.cov(np.vstack([V10A, V10B]))             # 2x2
    s01 = np.cov(np.vstack([V01A, V01B]))
    var = s10 / m + s01 / n                           # covariance matrix of (aucA, aucB)
    se_diff = float(np.sqrt(max(var[0, 0] + var[1, 1] - 2 * var[0, 1], 1e-16)))
    z = (aucB - aucA) / se_diff
    p = float(1 - norm.cdf(z))                        # one-sided B > A
    return {"aucA": float(aucA), "aucB": float(aucB),
            "seA": float(np.sqrt(var[0, 0])), "seB": float(np.sqrt(var[1, 1])),
            "dAUC": float(aucB - aucA), "se_diff": se_diff, "z": float(z), "p_one_sided": p}


def delong_vs_chance(y, s):
    auc, V10, V01 = _placements(y, s)
    se = float(np.sqrt(np.var(V10, ddof=1) / len(V10) + np.var(V01, ddof=1) / len(V01)))
    z = (auc - 0.5) / max(se, 1e-16)
    return {"auc": float(auc), "se": se, "z": float(z), "p_one_sided": float(1 - norm.cdf(z))}


# ---------- classifier ----------
def scores(Xtr, ytr, Xte, C=1.0):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def main():
    Et = np.load(RES / "v2_qsec_entropy_trivia.npz")
    Eh = np.load(RES / "v2_qsec_entropy_hotpot.npz")
    Ft = np.load(RES / "v2_qsec_flatness_trivia.npz")
    Fh = np.load(RES / "v2_qsec_flatness_hotpot.npz")
    assert np.array_equal(Et["i"], Ft["i"]) and np.array_equal(Eh["i"], Fh["i"])
    assert np.array_equal(Et["y"], Ft["y"]) and np.array_equal(Eh["y"], Fh["y"])
    yt, yh = Et["y"].astype(int), Eh["y"].astype(int)
    XtA, XhA = Et["X"], Eh["X"]                          # A: entropy
    XtF, XhF = Ft["X"], Fh["X"]                          # flatness alone
    XtB = np.hstack([XtA, XtF]); XhB = np.hstack([XhA, XhF])   # B: 896d
    heads93 = [l.strip() for l in open(RES / "c3_heads93_rgt09.txt") if l.strip()]
    idx93 = [int(s[1:s.index("h")]) * 16 + int(s[s.index("h") + 1:]) for s in heads93]
    keep = np.array([j for j in range(448) if j not in set(idx93)])
    XtBp = np.hstack([XtA, XtF[:, keep]]); XhBp = np.hstack([XhA, XhF[:, keep]])  # B': 803d
    trunc_h, pfail_h = Eh["truncated"], Eh["parse_fail"]

    out = {"preregistration": "docs/c3_preregistration.md (A1, A2)",
           "n": {"trivia": int(len(yt)), "hotpot": int(len(yh))}}

    # ---- MAIN: transfer, A vs B, paired DeLong one-sided ----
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

    # ---- B' sensitivity on the main setting ----
    sBp = scores(XtBp, yt, XhBp)
    out["sens_Bprime_transfer"] = delong_paired(yh, sA, sBp)

    # ---- Sub-1: flatness alone vs chance ----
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

    json.dump(out, open(SUMM, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("GATE:", out["gate"])


if __name__ == "__main__":
    main()
