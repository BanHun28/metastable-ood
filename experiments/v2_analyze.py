"""V2 analysis: cross-dataset OOD AUROC for entropy vs flatness vs delta vs combos.
Reads v2_feat_{model}_{dataset}.parquet. 6 directions, 5 seeds, bootstrap CI. Pre-registered pass rule.

  uv run python experiments/v2_analyze.py
"""
import sys, itertools, warnings, re, argparse
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODELS = ["Qwen2.5-3B", "Qwen2.5-1.5B"]
DSETS = ["trivia", "hotpot", "medmcqa"]
FEATSETS = {
    "entropy": ["e_"],
    "flatness": ["f_"],
    "delta": ["d_"],
    "ent+flat": ["e_", "f_"],
    "ent+flat+delta": ["e_", "f_", "d_"],
}

def cols(df, prefixes):
    return [c for c in df.columns if c != "label" and any(c.startswith(p) for p in prefixes)]

def pool_by_layer(df):
    """Reduce per-head features e_L_h/f_L_h/d_L_h to per-layer means e_L/f_L/d_L.
    Cuts dimensionality (576->108 at 3B) without leakage; keeps prefix so cols() still works."""
    groups = {}
    for c in df.columns:
        m = re.match(r"^([efd])_(\d+)_(\d+)$", c)
        if m:
            groups.setdefault(m.group(1) + "_" + m.group(2), []).append(c)
    data = {k: df[v].mean(axis=1) for k, v in groups.items()}
    pooled = pd.DataFrame(data)
    pooled["label"] = df["label"].values
    return pooled

def fit_auroc(Xtr, ytr, Xte, yte, seed):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=3000, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))[:, 1]
    return roc_auc_score(yte, p), p

def boot_diff_ci(yte, p_combo, p_base, n=1000, seed=0):
    """Paired bootstrap CI of (AUROC[combo] - AUROC[base]) on the SAME test set.
    Resample test examples jointly so the difference cancels shared sampling noise."""
    rng = np.random.default_rng(seed)
    yte = np.asarray(yte); p_combo = np.asarray(p_combo); p_base = np.asarray(p_base)
    idx = np.arange(len(yte)); diffs = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(yte[b])) < 2: continue
        diffs.append(roc_auc_score(yte[b], p_combo[b]) - roc_auc_score(yte[b], p_base[b]))
    point = roc_auc_score(yte, p_combo) - roc_auc_score(yte, p_base)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(point)

def main(pool=False):
    log = open(RES / "v2_results.txt", "w")
    def out(s): print(s); log.write(s + chr(10)); log.flush()
    out("FEATURE REP: " + ("layer-pooled (per-layer head-mean)" if pool else "per-head (raw)"))
    for model in MODELS:
        dfs = {}
        for ds in DSETS:
            f = RES / ("v2_feat_" + model + "_" + ds + ".parquet")
            if f.exists():
                dfs[ds] = pool_by_layer(pd.read_parquet(f)) if pool else pd.read_parquet(f)
        if len(dfs) < 2:
            out("[" + model + "] <2 datasets extracted, skipping (have: " + ",".join(dfs) + ")")
            continue
        npar = next(iter(dfs.values())).shape[1] - 1
        out("==== MODEL " + model + " (datasets: " + ",".join(dfs.keys()) + "; feat_dim=" + str(npar) + ") ====")
        rec = {}  # featset -> list of OOD aurocs across directions
        n_dir = 0; n_pass = 0
        for tr, te in itertools.permutations(dfs.keys(), 2):
            dtr, dte = dfs[tr], dfs[te]
            common = [c for c in dtr.columns if c in dte.columns]
            ytr = dtr["label"].to_numpy(int); yte = dte["label"].to_numpy(int)
            line = "  train=" + tr + " -> eval=" + te + " (OOD): "
            preds = {}
            for fs, pref in FEATSETS.items():
                cc = [c for c in cols(dtr, pref) if c in common]
                seeds_auc = []; lastp = None
                for sd in range(5):
                    a, p = fit_auroc(dtr[cc].to_numpy(float), ytr,
                                     dte[cc].to_numpy(float), yte, sd)
                    seeds_auc.append(a); lastp = p
                m = float(np.mean(seeds_auc)); sd_ = float(np.std(seeds_auc))
                rec.setdefault(fs, []).append(m)
                preds[fs] = lastp
                line += chr(10) + "      " + fs.ljust(16) + " AUROC=" + format(m, ".3f") + " +/-" + format(sd_, ".3f")
            # pre-registered test: paired bootstrap CI on (ent+flat - entropy) on the shared eval set
            lo, hi, diff = boot_diff_ci(yte, preds["ent+flat"], preds["entropy"])
            is_pass = lo > 0          # CI entirely positive: flatness adds significantly
            is_harm = hi < 0          # CI entirely negative: flatness hurts significantly
            n_dir += 1; n_pass += int(is_pass)
            verdict = "  excludes 0 [PASS]" if is_pass else ("  excludes 0 (HARM)" if is_harm else "  includes 0")
            line += chr(10) + "      " + "Δ(ent+flat-ent)".ljust(16) + " = " + format(diff, "+.3f") \
                + "  95%CI[" + format(lo, "+.3f") + "," + format(hi, "+.3f") + "]" + verdict
            out(line)
        # summary: mean OOD AUROC across directions + the key delta
        out("  --- mean OOD AUROC across directions ---")
        base = np.mean(rec.get("entropy", [0]))
        for fs in FEATSETS:
            mv = float(np.mean(rec[fs]))
            tag = ""
            if fs == "ent+flat":
                tag = "   <-- KEY: ent+flat vs entropy = " + format(mv - base, "+.3f")
            out("    " + fs.ljust(16) + " " + format(mv, ".3f") + tag)
        out("  VERDICT[" + model + "]: " + str(n_pass) + "/" + str(n_dir)
            + " directions with Δ(ent+flat-ent)>0 AND bootstrap CI excludes 0")
    out(chr(10) + "PASS rule: per direction Δ(ent+flat-entropy)>0 with 95% CI excluding 0; "
        + "STRONG PASS if this holds in >=2 directions AND both models.")
    log.close()
    print("wrote results/v2_results.txt")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="store_true", help="layer-pool per-head features (dim reduction)")
    main(pool=ap.parse_args().pool)
