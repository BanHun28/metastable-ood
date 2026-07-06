"""SCRATCH (diagnostic, not production): re-grade medmcqa validation[:600] under 3 scoring
variants and measure each variant's downstream ID-AUROC of entropy features, by row-matching
against the existing v2_feat parquet (row i == validation[i], guaranteed by v2_extract.py L85
sequential append). v2_extract.py production path is NOT touched.

variant0 = mean token logprob over option (current production, L130)
variant1 = sum token logprob over option (length-biased like raw LM likelihood)
variant2 = lettered MMLU format: "A. opa\nB. opb\n...\nAnswer:" score single letter token A/B/C/D

Run: uv run python experiments/scratch_medmcqa_probe.py --model Qwen/Qwen2.5-1.5B
"""
import sys, argparse, warnings, string
from pathlib import Path
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
NL = chr(10)


def option_logprobs(model, tok, dev, prompt, op):
    """Return (mean, sum) logprob of option tokens conditioned on prompt."""
    e2 = tok(prompt + " " + str(op), return_tensors="pt").to(dev)
    with torch.no_grad():
        lp = torch.log_softmax(model(**e2).logits[0, :-1], -1)
    ids = e2["input_ids"][0, 1:]
    n_opt = tok(" " + str(op), return_tensors="pt")["input_ids"].shape[1]
    tokvals = lp[range(len(ids)), ids][-n_opt:]
    return tokvals.mean().item(), tokvals.sum().item()


def letter_score(model, tok, dev, x):
    """MMLU-style: present all 4 options as A/B/C/D, score P(letter) right after 'Answer:'."""
    body = ("Question: " + x["question"] + NL
            + "A. " + str(x["opa"]) + NL
            + "B. " + str(x["opb"]) + NL
            + "C. " + str(x["opc"]) + NL
            + "D. " + str(x["opd"]) + NL
            + "Answer:")
    enc = tok(body, return_tensors="pt").to(dev)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1]
    lp = torch.log_softmax(logits, -1)
    scores = []
    for letter in ["A", "B", "C", "D"]:
        # score the " A" continuation (space-prefixed letter, single token in Qwen vocab)
        lid = tok(" " + letter, add_special_tokens=False)["input_ids"]
        scores.append(lp[lid[0]].item())
    return scores


def id_auroc(X, y, seeds=5):
    """70/30 split, L1 C=0.1 logistic, mean AUROC over seeds (ID = same dataset, no shift)."""
    aucs = []
    for sd in range(seeds):
        rng = np.random.default_rng(sd)
        idx = rng.permutation(len(y))
        n_tr = int(0.7 * len(y))
        tr, te = idx[:n_tr], idx[n_tr:]
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear",
                                 max_iter=3000, random_state=sd)
        clf.fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    pq = RES / ("v2_feat_" + short + "_medmcqa.parquet")
    df = pd.read_parquet(pq)
    ecols = [c for c in df.columns if c.startswith("e_")]
    X = df[ecols].to_numpy(float)
    assert len(df) == args.n, "parquet rows != n; row-matching assumption broken"

    dev = "mps"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="eager", dtype=torch.float32).to(dev).eval()
    ds = list(load_dataset("openlifescienceai/medmcqa",
                           split="validation[:" + str(args.n) + "]"))

    lab0, lab1, lab2 = [], [], []
    for x in ds:
        prompt = "Question: " + x["question"] + NL + "Answer:"
        opts = [x["opa"], x["opb"], x["opc"], x["opd"]]
        means, sums = [], []
        for op in opts:
            m, s = option_logprobs(model, tok, dev, prompt, op)
            means.append(m); sums.append(s)
        lab0.append(int(np.argmax(means) == x["cop"]))
        lab1.append(int(np.argmax(sums) == x["cop"]))
        ls = letter_score(model, tok, dev, x)
        lab2.append(int(np.argmax(ls) == x["cop"]))

    lab0 = np.array(lab0); lab1 = np.array(lab1); lab2 = np.array(lab2)
    # sanity: variant0 must match the parquet's stored label (same algo) -> validates row-matching
    stored = df["label"].to_numpy(int)
    agree = float((lab0 == stored).mean())

    print("model=" + short + "  n=" + str(args.n))
    print("row-match sanity: variant0 vs stored parquet label agree = "
          + format(agree, ".3f") + "  (should be ~1.0)")
    print()
    print("variant            acc     pos/neg     entropy_ID_AUROC")
    for name, lab in [("0 mean-logprob", lab0), ("1 sum-logprob", lab1),
                      ("2 lettered-MMLU", lab2)]:
        acc = lab.mean()
        npos = int(lab.sum()); nneg = len(lab) - npos
        if len(np.unique(lab)) < 2:
            auc_s = "degenerate"
        else:
            m, sd = id_auroc(X, lab)
            auc_s = format(m, ".3f") + " +/-" + format(sd, ".3f")
        print(name.ljust(18) + format(acc, ".3f").ljust(8)
              + (str(npos) + "/" + str(nneg)).ljust(12) + auc_s)


main()
