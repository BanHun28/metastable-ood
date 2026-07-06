"""SCRATCH diagnostic (STEP 1, notes/v2_design.md:232-239): does changing ONLY the grading
(substring -> SQuAD exact-match+F1) recover the entropy baseline at N=600?

Re-generates trivia/hotpot deterministically EXACTLY as experiments/v2_extract.py does
(build/golds at :62-77, generate at :116-120), computes two labels per example:
  (a) substring  = v2_extract.py:120  (reproduction check vs stored parquet label)
  (b) exact+F1   = SQuAD-normalized EM OR token-F1>0.5 vs gold aliases.
Then re-evaluates entropy ID(70/30) + OOD(trivia<->hotpot) AUROC reusing stored e_ features.

Does NOT touch the production parquet. Writes results/scratch_grading_probe_{model}.json + stdout table.
"""
import sys, time, string, json, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path("/Users/banhun/banhun28/lab/metastable-ood")
RES = ROOT / "results"
NL = chr(10)
N = 600

# --- v2_extract.py:16-19 norm (used by substring grader at :119-120) ---
def norm(s):
    s = s.lower().strip()
    s = "".join(c for c in s if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))

# --- SQuAD normalization (paper 2602.13699 style): lowercase, strip punct + articles + ws ---
def squad_norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = " ".join(w for w in s.split() if w not in ("a", "an", "the"))
    return s

def f1_token(pred, gold):
    pt = squad_norm(pred).split(); gt = squad_norm(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = {}
    for w in pt:
        common[w] = min(pt.count(w), gt.count(w))
    nsame = sum(common.values())
    if nsame == 0:
        return 0.0
    prec = nsame / len(pt); rec = nsame / len(gt)
    return 2 * prec * rec / (prec + rec)

def grade_substring(pred_norm, golds):
    # exact v2_extract.py:120
    return int(any(norm(z) in pred_norm or pred_norm in norm(z) for z in golds if z))

def grade_em_f1(pred_raw, golds):
    # SQuAD: max over aliases of (EM OR F1>0.5)
    pn = squad_norm(pred_raw)
    for z in golds:
        if not z:
            continue
        if pn == squad_norm(z) or f1_token(pred_raw, z) > 0.5:
            return 1
    return 0

# --- dataset builders: EXACT copy of v2_extract.py:62-77 ---
def load_build(dataset):
    if dataset == "trivia":
        ds = list(load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:" + str(N) + "]"))
        def build(x):
            return ("Question: ", x["question"] + NL + "Answer:")
        def golds(x):
            return [x["answer"]["value"]] + list(x["answer"].get("aliases", []))
    else:
        ds = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:" + str(N) + "]"))
        def build(x):
            ctx = " ".join(" ".join(s) for s in x["context"]["sentences"])[:3000]
            return ("Context: " + ctx + NL + "Question: ", x["question"] + NL + "Answer:")
        def golds(x):
            return [x["answer"]]
    return ds, build, golds

def regen_labels(model_name, dataset, tok, model, dev):
    ds, build, golds = load_build(dataset)
    sub, emf1 = [], []
    raw_preds = []
    t0 = time.time()
    for si, x in enumerate(ds):
        prefix, qtext = build(x)
        prompt = prefix + qtext
        enc = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
        dec = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        first = dec.split(NL)[0]            # v2_extract.py:119 split on NL
        pred_norm = norm(first)            # v2_extract.py:119
        gl = golds(x)
        sub.append(grade_substring(pred_norm, gl))
        emf1.append(grade_em_f1(first, gl))
        raw_preds.append(first)
        if (si + 1) % 100 == 0:
            print("    " + dataset + " " + str(si + 1) + "/" + str(len(ds))
                  + " " + str(int(time.time() - t0)) + "s sub_acc="
                  + str(round(float(np.mean(sub)), 3)), flush=True)
    return np.array(sub), np.array(emf1), raw_preds

# --- entropy ID AUROC: 70/30, L1 C=0.1, StandardScaler train-only, 5 seeds ---
def ent_cols(df):
    return [c for c in df.columns if c.startswith("e_")]

def id_auroc(df, label):
    X = df[ent_cols(df)].to_numpy(float)
    y = np.asarray(label, int)
    if len(np.unique(y)) < 2:
        return float("nan")
    aucs = []
    for sd in range(5):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=sd, stratify=y)
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=3000, random_state=sd)
        clf.fit(sc.transform(Xtr), ytr)
        p = clf.predict_proba(sc.transform(Xte))[:, 1]
        aucs.append(roc_auc_score(yte, p))
    return float(np.mean(aucs))

def ood_auroc(dtr, ytr, dte, yte):
    common = [c for c in ent_cols(dtr) if c in ent_cols(dte)]
    Xtr = dtr[common].to_numpy(float); Xte = dte[common].to_numpy(float)
    ytr = np.asarray(ytr, int); yte = np.asarray(yte, int)
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return float("nan")
    aucs = []
    for sd in range(5):
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=3000, random_state=sd)
        clf.fit(sc.transform(Xtr), ytr)
        p = clf.predict_proba(sc.transform(Xte))[:, 1]
        aucs.append(roc_auc_score(yte, p))
    return float(np.mean(aucs))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)  # e.g. Qwen/Qwen2.5-3B
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    dev = "mps"
    print("== loading " + short + " ==", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="eager", dtype=torch.float32).to(dev).eval()

    data = {}
    for dataset in ["trivia", "hotpot"]:
        parq = RES / ("v2_feat_" + short + "_" + dataset + ".parquet")
        df = pd.read_parquet(parq)
        assert len(df) == N, "parquet N mismatch: " + str(len(df))
        print("== regen " + dataset + " (" + short + ") ==", flush=True)
        sub, emf1, preds = regen_labels(args.model, dataset, tok, model, dev)
        stored = df["label"].to_numpy(int)
        agree = float(np.mean(sub == stored))
        print("  SANITY agree(substring vs stored parquet label) = "
              + format(agree, ".4f"), flush=True)
        data[dataset] = dict(df=df, sub=sub, emf1=emf1, stored=stored, agree=agree, preds=preds)

    # gate: sanity must be ~1.0
    for dataset in ["trivia", "hotpot"]:
        if data[dataset]["agree"] < 0.97:
            print("!! ABORT: " + dataset + " substring-vs-stored agree="
                  + format(data[dataset]["agree"], ".4f") + " < 0.97 -> generation/row-match NOT reproduced.")
            return

    rows = []
    for dataset in ["trivia", "hotpot"]:
        d = data[dataset]
        for gname, lab in [("substring", d["sub"]), ("exact+F1", d["emf1"])]:
            rows.append(dict(
                model=short, dataset=dataset, grading=gname,
                acc=round(float(np.mean(d["stored"] if gname == "substring" else lab)), 3),
                label_mean=round(float(np.mean(lab)), 3),
                id_auroc=round(id_auroc(d["df"], lab), 3),
            ))
    # OOD both directions, per grading
    ood = {}
    for gname, key in [("substring", "sub"), ("exact+F1", "emf1")]:
        t = data["trivia"]; h = data["hotpot"]
        ood[(gname, "trivia->hotpot")] = round(ood_auroc(t["df"], t[key], h["df"], h[key]), 3)
        ood[(gname, "hotpot->trivia")] = round(ood_auroc(h["df"], h[key], t["df"], t[key]), 3)

    print(NL + "==== TABLE (" + short + ", N=" + str(N) + ") ====")
    hdr = ["dataset", "grading", "acc", "label_mean", "ID_AUROC"]
    print("  ".join(c.ljust(12) for c in hdr))
    for r in rows:
        print("  ".join([r["dataset"].ljust(12), r["grading"].ljust(12),
                          format(r["acc"], ".3f").ljust(12), format(r["label_mean"], ".3f").ljust(12),
                          format(r["id_auroc"], ".3f").ljust(12)]))
    print(NL + "  OOD entropy AUROC (5seed mean):")
    for gname in ["substring", "exact+F1"]:
        for direc in ["trivia->hotpot", "hotpot->trivia"]:
            print("    " + gname.ljust(10) + " " + direc.ljust(16) + " = "
                  + format(ood[(gname, direc)], ".3f"))

    out = dict(model=short, sanity_agree={d: data[d]["agree"] for d in data},
               rows=rows, ood={k[0] + "|" + k[1]: v for k, v in ood.items()})
    (RES / ("scratch_grading_probe_" + short + ".json")).write_text(json.dumps(out, indent=2))
    print(NL + "wrote results/scratch_grading_probe_" + short + ".json")

main()
