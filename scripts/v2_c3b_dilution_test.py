"""C3b dilution test per docs/c3_preregistration.md C3b (rule fixed before observation).

flatness-qonly hotpot ID: 5-fold stratified (seed 0), StandardScaler + L1-LR liblinear C=1.0.
Rule: ID >= 0.60 -> dilution hypothesis ACCEPTED (hold the domain-specific generalization,
C3 original verdict unchanged); < 0.60 -> dilution REJECTED (domain-specific conclusion usable).
Reference (not gated): entropy-qonly ID on the same folds; full-section values for context.

  uv run python scripts/v2_c3b_dilution_test.py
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
SEED = 0
SUMM = RES / "v2_c3b_dilution_summary.json"


def cv_id(X, y, C=1.0):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs = []
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000)
        clf.fit(sc.transform(X[tr]), y[tr])
        aucs.append(float(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1])))
    return aucs


def main():
    F = np.load(RES / "v2_qsec_flatness_hotpot_qonly.npz")
    E = np.load(RES / "v2_qsec_entropy_hotpot_qonly.npz")
    y = F["y"].astype(int)
    assert np.array_equal(F["y"], E["y"]) and np.array_equal(F["i"], E["i"])

    fl = cv_id(F["X"], y)
    en = cv_id(E["X"], y)
    fl_mean = float(np.mean(fl))
    rule = ("ACCEPTED (dilution): hold the domain-specific generalization; C3 original verdict unchanged"
            if fl_mean >= 0.60 else
            "REJECTED (dilution): domain-specific conclusion usable -- 'flatness correctness signal is "
            "domain-specific and does not transport OOD (scope: Qwen3-1.7B, trivia->hotpot, N=600)'")
    qlen = (F["qspans"][:, 1] - F["qspans"][:, 0])
    summary = {
        "prereg": "docs/c3_preregistration.md C3b (rule fixed before observation)",
        "n": int(len(y)), "label_mean": float(y.mean()),
        "qspan_tokens": {"mean": float(qlen.mean()), "min": int(qlen.min()), "max": int(qlen.max())},
        "flatness_qonly_hotpot_id": {"folds": fl, "mean": fl_mean, "std": float(np.std(fl))},
        "entropy_qonly_hotpot_id_ref": {"folds": en, "mean": float(np.mean(en)), "std": float(np.std(en))},
        "context_fullsection_values": {"flatness_id": 0.512, "entropy_id": 0.589},
        "threshold": 0.60,
        "verdict": rule,
    }
    json.dump(summary, open(SUMM, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
