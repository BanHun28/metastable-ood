"""prereg v2-sym Stage B — scale-verification GATE (run BEFORE the transfer test).

Descriptive stats (mean/std/min/p5/p50/p95/max) over all values, per domain, for:
entropy raw, entropy normalized, flatness. Plus hotpot question-token ID entropy AUROC
(5-fold, StandardScaler + L1-LR liblinear C=1.0, seed 0) vs the paper anchor ~0.60.

Adjudication is human-in-the-loop (printed flags only): if normalized entropy scales still
mismatch -> STOP; if flatness scales mismatch badly -> flag 'flatness needs normalization',
STOP. Do NOT auto-fix. No transfer test here.

  uv run python scripts/v2_c3_sym_stageB.py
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
OUT = RES / "v2_c3_sym_llama8b_stageB.json"
SEED = 0


def stats(a):
    v = np.asarray(a, dtype=np.float64).ravel()
    p = np.percentile(v, [0, 5, 50, 95, 100])
    return {"mean": float(v.mean()), "std": float(v.std()),
            "min": float(p[0]), "p5": float(p[1]), "p50": float(p[2]),
            "p95": float(p[3]), "max": float(p[4])}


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
    T = np.load(RES / "v2_qsec_sym_llama8b_trivia.npz")
    H = np.load(RES / "v2_qsec_sym_llama8b_hotpot.npz")
    yt, yh = T["y"].astype(int), H["y"].astype(int)

    sc = {}
    for feat in ("Xe_raw", "Xe_norm", "Xf"):
        sc[feat] = {"trivia": stats(T[feat]), "hotpot": stats(H[feat])}

    # overlap heuristic: |trivia.p50 - hotpot.p50| relative to pooled std, and p5/p95 alignment
    def overlap(feat):
        t, h = sc[feat]["trivia"], sc[feat]["hotpot"]
        pooled = 0.5 * (t["std"] + h["std"]) + 1e-12
        med_gap = abs(t["p50"] - h["p50"]) / pooled
        lo_gap = abs(t["p5"] - h["p5"]) / pooled
        hi_gap = abs(t["p95"] - h["p95"]) / pooled
        return {"median_gap_in_pooled_sd": float(med_gap),
                "p5_gap_in_pooled_sd": float(lo_gap),
                "p95_gap_in_pooled_sd": float(hi_gap)}

    ov = {f: overlap(f) for f in ("Xe_raw", "Xe_norm", "Xf")}

    # hotpot q-token ID entropy AUROC vs anchor ~0.60 (primary=norm, sensitivity=raw)
    anchor = {
        "hotpot_id_entropy_norm": {"folds": cv_id(H["Xe_norm"], yh)},
        "hotpot_id_entropy_raw": {"folds": cv_id(H["Xe_raw"], yh)},
        "trivia_id_entropy_norm": {"folds": cv_id(T["Xe_norm"], yt)},
    }
    for k in anchor:
        f = anchor[k]["folds"]
        anchor[k]["mean"] = float(np.mean(f)); anchor[k]["std"] = float(np.std(f))

    # programmatic flags (advisory; human adjudicates)
    flags = []
    if ov["Xe_norm"]["median_gap_in_pooled_sd"] > 1.0:
        flags.append("NORM_ENTROPY_SCALE_MISMATCH (median gap > 1 pooled sd) -> STOP candidate")
    if ov["Xf"]["median_gap_in_pooled_sd"] > 1.0:
        flags.append("FLATNESS_SCALE_MISMATCH -> flag 'flatness needs normalization', STOP candidate")
    am = anchor["hotpot_id_entropy_norm"]["mean"]
    if not (0.52 <= am <= 0.68):
        flags.append(f"HOTPOT_ID_ANCHOR_OFF (norm ID {am:.3f} not near ~0.60)")

    out = {"prereg": "v2-sym Stage B (scale gate, adjudication human-in-loop)",
           "n": {"trivia": int(len(yt)), "hotpot": int(len(yh))},
           "descriptive_stats": sc, "overlap_heuristics": ov,
           "id_anchor_check": anchor, "flags": flags}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
