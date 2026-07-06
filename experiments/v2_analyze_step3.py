"""STEP3 analysis on the big-N fast parquets (v2featfastN_{model}_{ds}).
trivia<->hotpot only, small-C L1, records L1-selected heads, OOD AUROC + paired bootstrap CI,
and an entropy learning-curve (train subsample) incl the equal-train-N (3000:3000) point to separate
direction effects from N effects. Usage: v2_analyze_step3.py [MODEL ...]   (default both)."""
import sys, itertools, warnings, re
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
PREFIX = "v2featfastN_"
DSETS = ["trivia", "hotpot"]
MODELS = sys.argv[1:] or ["Qwen2.5-1.5B", "Qwen2.5-3B"]
C = 0.03
FEATSETS = {"entropy": ["e_"], "flatness": ["f_"], "delta": ["d_"],
            "ent+flat": ["e_", "f_"], "ent+flat+delta": ["e_", "f_", "d_"]}


def cols(df, pref):
    return [c for c in df.columns if c != "label" and any(c.startswith(p) for p in pref)]


def fit(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=5000).fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))[:, 1]
    return roc_auc_score(yte, p), p, clf


def boot_diff_ci(yte, pc, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    yte = np.asarray(yte); pc = np.asarray(pc); pb = np.asarray(pb)
    idx = np.arange(len(yte)); d = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), True)
        if len(np.unique(yte[b])) < 2:
            continue
        d.append(roc_auc_score(yte[b], pc[b]) - roc_auc_score(yte[b], pb[b]))
    pt = roc_auc_score(yte, pc) - roc_auc_score(yte, pb)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(pt)


def main():
    log = open(RES / "v2_results_step3.txt", "w")
    def out(s): print(s); log.write(s + chr(10)); log.flush()
    for model in MODELS:
        dfs = {}
        for ds in DSETS:
            f = RES / (PREFIX + model + "_" + ds + ".parquet")
            if f.exists():
                dfs[ds] = pd.read_parquet(f)
        if len(dfs) < 2:
            out("[" + model + "] <2 datasets (have: " + ",".join(dfs) + "), skip")
            continue
        nfeat = dfs[DSETS[0]].shape[1] - 1
        out("==== " + model + " (feat_dim=" + str(nfeat) + ", C=" + str(C) + ") ====")
        out("  N: " + ", ".join(k + "=" + str(len(v)) for k, v in dfs.items()))
        npass = 0; ndir = 0
        for tr, te in itertools.permutations(dfs.keys(), 2):
            dtr, dte = dfs[tr], dfs[te]
            common = [c for c in dtr.columns if c in dte.columns]
            ytr = dtr["label"].to_numpy(int); yte = dte["label"].to_numpy(int)
            preds = {}; aucs = {}
            for fs, pref in FEATSETS.items():
                cc = [c for c in cols(dtr, pref) if c in common]
                a, p, _ = fit(dtr[cc].to_numpy(float), ytr, dte[cc].to_numpy(float), yte)
                aucs[fs] = a; preds[fs] = p
            lo, hi, diff = boot_diff_ci(yte, preds["ent+flat"], preds["entropy"])
            is_pass = lo > 0; is_harm = hi < 0
            ndir += 1; npass += int(is_pass)
            verdict = "[PASS]" if is_pass else ("(HARM)" if is_harm else "(ns)")
            out("  " + tr + "->" + te + ": ent=" + format(aucs["entropy"], ".3f")
                + " flat=" + format(aucs["flatness"], ".3f") + " d=" + format(aucs["delta"], ".3f")
                + " ent+flat=" + format(aucs["ent+flat"], ".3f")
                + " | Δ=" + format(diff, "+.3f") + " CI[" + format(lo, "+.3f") + "," + format(hi, "+.3f") + "] " + verdict)
        out("  VERDICT[" + model + "]: " + str(npass) + "/" + str(ndir) + " dirs (ent+flat-ent>0 & CI excl 0)")
        # L1-selected heads (entropy, trained on each dataset) = discovery tool
        for tr in dfs:
            cc = cols(dfs[tr], ["e_"])
            X = dfs[tr][cc].to_numpy(float); y = dfs[tr]["label"].to_numpy(int)
            sc = StandardScaler().fit(X)
            clf = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=5000).fit(sc.transform(X), y)
            nz = np.abs(clf.coef_[0]) > 1e-8
            layers = sorted(set(int(re.match(r"e_(\d+)_", cc[i]).group(1)) for i in np.where(nz)[0]))
            out("  L1 heads(entropy, train=" + tr + "): " + str(int(nz.sum())) + "/" + str(len(cc)) + " nonzero, layers=" + str(layers))
        # entropy learning-curve (random train subsample); N3000 column = equal-train-N fair point
        out("  learning-curve entropy OOD AUROC (random train subsample; N3000 = equal-train fair point):")
        for tr, te in itertools.permutations(dfs.keys(), 2):
            dtr, dte = dfs[tr], dfs[te]
            common = [c for c in dtr.columns if c in dte.columns]
            cc = [c for c in cols(dtr, ["e_"]) if c in common]
            yte = dte["label"].to_numpy(int)
            line = "    " + tr + "->" + te + ": "
            for Ntr in [1000, 2000, 3000, 5000]:
                if Ntr > len(dtr):
                    continue
                sub = dtr.sample(Ntr, random_state=0)
                a, _, _ = fit(sub[cc].to_numpy(float), sub["label"].to_numpy(int), dte[cc].to_numpy(float), yte)
                line += "N" + str(Ntr) + "=" + format(a, ".3f") + " "
            out(line)
    log.close()
    print("wrote results/v2_results_step3.txt")


main()
