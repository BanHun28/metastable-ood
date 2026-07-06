"""Entropy OOD transfer evaluation (trivia <-> hotpot) under the validated paper regime.

Inputs: results/v2_qsec_entropy_trivia.npz, results/v2_qsec_entropy_hotpot.npz
Classifier everywhere: StandardScaler + L1-LR (liblinear), default C=1.0.

  1. hotpot ID: 5-fold stratified CV (random_state=0)  [paper anchor Table 6 hotpot q-only 0.60]
  2. transfer trivia->hotpot: fit on ALL trivia (scaler fit on trivia only), eval on ALL hotpot
  3. reverse hotpot->trivia (reference only, not gated)
  4. C sensitivity {0.01, 0.1, 1.0} for 1 & 2
  5. sensitivity: excl-truncated and excl-parse_fail versions of 1 & 2

PRE-REGISTERED GATE: transfer(trivia->hotpot) AUROC >= 0.9 * hotpot ID mean -> PASS.

  uv run python scripts/v2_ood_transfer.py
"""
import json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
SUMM = RES / "v2_ood_transfer_summary.json"
SEED = 0


def fit_eval(Xtr, ytr, Xte, yte, C):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000)
    clf.fit(sc.transform(Xtr), ytr)
    return float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1]))


def cv_id(X, y, C):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs = [fit_eval(X[tr], y[tr], X[te], y[te], C) for tr, te in skf.split(X, y)]
    return aucs


def main():
    tv = np.load(RES / "v2_qsec_entropy_trivia.npz")
    hp = np.load(RES / "v2_qsec_entropy_hotpot.npz")
    Xt, yt = tv["X"], tv["y"]
    Xh, yh = hp["X"], hp["y"]
    ht, hpf = hp["truncated"], hp["parse_fail"]
    tt = tv["truncated"]

    # 1. hotpot ID (C=1.0 main)
    id_aucs = cv_id(Xh, yh, 1.0)
    id_mean = float(np.mean(id_aucs))
    # 2. transfer trivia->hotpot
    tr_t2h = fit_eval(Xt, yt, Xh, yh, 1.0)
    # 3. reverse
    tr_h2t = fit_eval(Xh, yh, Xt, yt, 1.0)
    # 4. C sensitivity
    c_sens = {}
    for C in (0.01, 0.1, 1.0):
        c_sens[str(C)] = {"hotpot_id_mean": float(np.mean(cv_id(Xh, yh, C))),
                          "transfer_t2h": fit_eval(Xt, yt, Xh, yh, C)}
    # 5. sensitivity subsets (hotpot side filters; trivia train keeps its own filter for excl_trunc)
    sens = {}
    m = ~ht
    sens["excl_truncated"] = {
        "n_hotpot": int(m.sum()),
        "hotpot_id_mean": float(np.mean(cv_id(Xh[m], yh[m], 1.0))),
        "transfer_t2h": fit_eval(Xt[~tt], yt[~tt], Xh[m], yh[m], 1.0),
    }
    m2 = ~hpf
    sens["excl_parse_fail"] = {
        "n_hotpot": int(m2.sum()),
        "hotpot_id_mean": float(np.mean(cv_id(Xh[m2], yh[m2], 1.0))),
        "transfer_t2h": fit_eval(Xt, yt, Xh[m2], yh[m2], 1.0),
    }

    gate = "PASS" if tr_t2h >= 0.9 * id_mean else "FAIL"
    summary = {
        "classifier": "StandardScaler + L1-LR liblinear, C=1.0 (main)",
        "n": {"trivia": int(len(yt)), "hotpot": int(len(yh))},
        "label_mean": {"trivia": float(yt.mean()), "hotpot": float(yh.mean())},
        "trivia_id_prior": "see v2_qsec_entropy_trivia_summary.json (mean .680, gate PASS)",
        "hotpot_id": {"folds": id_aucs, "mean": id_mean, "std": float(np.std(id_aucs)),
                      "paper_anchor": 0.60},
        "transfer_trivia_to_hotpot": tr_t2h,
        "transfer_hotpot_to_trivia_ref": tr_h2t,
        "C_sensitivity": c_sens,
        "sensitivity": sens,
        "gate": gate,
        "gate_rule": "transfer(trivia->hotpot) >= 0.9 * hotpot ID mean",
        "gate_math": {"transfer": tr_t2h, "0.9*id_mean": 0.9 * id_mean},
    }
    json.dump(summary, open(SUMM, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("GATE:", gate)


if __name__ == "__main__":
    main()
