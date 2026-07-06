"""ID + OOD AUROC as a function of train-N, per feature set (entropy/flatness/delta), on the big-N
fast parquets (v2featfastN_{model}_{ds}). Saves results/v2_idood_curve_{model}.txt.

The decisive diagnostic: if ID rises with N while OOD stays ~0.5, the OOD failure is cross-domain
SHIFT (negative transfer), not measurement collapse and not finite-sample variance.

Usage: v2_idood_curve.py [MODEL ...]   (default both Qwen2.5-1.5B, Qwen2.5-3B). C via env-free const."""
import sys, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
_args = sys.argv[1:]
PREFIX = next((a.split("=", 1)[1] for a in _args if a.startswith("prefix=")), "v2featfastN_")
DSETS = ["trivia", "hotpot"]
MODELS = [a for a in _args if not a.startswith("prefix=")] or ["Qwen2.5-1.5B", "Qwen2.5-3B"]
C = 0.1
FS = {"entropy": "e_", "flatness": "f_", "delta": "d_"}
N_GRID = [400, 600, 1000, 2000, 3000, 4000, 5000]


def id_test_size(n):
    """Adapt held-out size to dataset size: 30% capped at 1000 (so N=600 -> 180-200, not pool=0)."""
    return min(1000, max(150, int(0.3 * n)))


def cc(df, p):
    return [c for c in df.columns if c.startswith(p)]


def fit(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=5000).fit(sc.transform(Xtr), ytr)
    return roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])


def main():
    for model in MODELS:
        dfs = {}
        for d in DSETS:
            f = RES / (PREFIX + model + "_" + d + ".parquet")
            if f.exists():
                dfs[d] = pd.read_parquet(f)
        if len(dfs) < 2:
            print("[" + model + "] <2 datasets, skip")
            continue
        tag = "" if PREFIX == "v2featfastN_" else "_" + PREFIX.rstrip("_").replace("v2feat", "")
        out = open(RES / ("v2_idood_curve_" + model + tag + ".txt"), "w")
        def w(s): print(s); out.write(s + chr(10))
        w("== " + model + "  C=" + str(C) + "  (label=1 = answered correctly) ==")
        w("label_mean: " + ", ".join(d + "=" + format(dfs[d]["label"].mean(), ".3f") for d in dfs))
        w("")
        w("### ID AUROC -- held-out (30% cap 1000) within dataset, train = N random subsample of the rest ###")
        for d in dfs:
            df = dfs[d]; ts = id_test_size(len(df)); test = df.iloc[-ts:]; pool = df.iloc[:-ts]
            yte = test["label"].to_numpy(int)
            w("  [" + d + "] pool=" + str(len(pool)) + " test=" + str(ts))
            for name, pre in FS.items():
                cols = cc(df, pre); line = "    " + name.ljust(8) + ": "
                for N in N_GRID:
                    if N > len(pool):
                        continue
                    sub = pool.sample(N, random_state=0)
                    a = fit(sub[cols].to_numpy(float), sub["label"].to_numpy(int), test[cols].to_numpy(float), yte)
                    line += "N" + str(N) + "=" + format(a, ".3f") + " "
                w(line)
        w("")
        w("### OOD AUROC -- train = N random subsample of source, eval = ALL of target ###")
        for tr, te in itertools.permutations(dfs.keys(), 2):
            dtr, dte = dfs[tr], dfs[te]; yte = dte["label"].to_numpy(int)
            w("  [" + tr + "->" + te + "]")
            for name, pre in FS.items():
                cols = [c for c in cc(dtr, pre) if c in dte.columns]; line = "    " + name.ljust(8) + ": "
                for N in N_GRID:
                    if N > len(dtr):
                        continue
                    sub = dtr.sample(N, random_state=0)
                    a = fit(sub[cols].to_numpy(float), sub["label"].to_numpy(int), dte[cols].to_numpy(float), yte)
                    line += "N" + str(N) + "=" + format(a, ".3f") + " "
                w(line)
        out.close()
        print("wrote results/v2_idood_curve_" + model + ".txt")


main()
