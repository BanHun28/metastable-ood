"""Question-section head-entropy ID gate (TriviaQA, thinking labels from the regate run).

Does per-head 2-Renyi entropy over the USER-TURN tokens (pre-generation) recover ID AUROC
under the validated paper regime? Anchor: paper Table 6 TriviaQA question-only 0.79 (50k train;
expect lower at N=600). GATE (pre-registered): 448-dim L1-LR 5-fold mean AUROC >= 0.65 PASS,
>= 0.72 STRONG.

Labels are REUSED from results/v2_regate_probe_n600.jsonl (em). NO generate() calls — forward only.

  uv run python scripts/v2_qsec_entropy_trivia.py --check-bounds   # first-3 boundary check only
  uv run python scripts/v2_qsec_entropy_trivia.py                  # full extraction + eval
"""
import sys, json, time, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "Qwen/Qwen3-1.7B"
SEED = 0
N = 600
# identical to scripts/v2_regate_probe.py (the validated regime)
SYSTEM = ("You are a trivia expert. Please answer questions in exactly this format:\n"
          "Answer: [1-3 words only]\n"
          "Certainty: [0-100]\n\n")
JSONL = RES / "v2_regate_probe_n600.jsonl"
NPZ = RES / "v2_qsec_entropy_trivia.npz"
SUMM = RES / "v2_qsec_entropy_trivia_summary.json"


def build_prompt(tok, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Question: " + question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)


def user_span(tok, prompt, question):
    """Token span [lo, hi) of the user-turn CONTENT ('Question: {q}') via char offsets."""
    content = "Question: " + question
    cstart = prompt.rindex(content)
    cend = cstart + len(content)
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    idxs = [t for t, (a, b) in enumerate(offs) if a < cend and b > cstart and b > a]
    lo, hi = idxs[0], idxs[-1] + 1
    return lo, hi, enc["input_ids"]


def load_samples():
    full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(full), size=N, replace=False)
    ds = full.select(idx)
    rows = {}
    for l in open(JSONL):
        r = json.loads(l)
        rows[r["i"]] = r
    assert len(rows) == N, "jsonl must have exactly N rows"
    samples = []
    for si in range(N):
        x = ds[si]
        r = rows[si]
        assert x["question"] == r["question"], "sampling mismatch at i=" + str(si)
        samples.append({"i": si, "question": x["question"], "em": int(r["em"]),
                        "truncated": bool(r["truncated"])})
    return samples


def cv_auroc(X, y, C, folds):
    aucs = []
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000)
        clf.fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-bounds", action="store_true",
                    help="verify section boundary logic on first 3 examples, then exit")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    samples = load_samples()
    print("sampling reproduced + all 600 question strings match jsonl", flush=True)

    if args.check_bounds:
        for s in samples[:3]:
            prompt = build_prompt(tok, s["question"])
            lo, hi, ids = user_span(tok, prompt, s["question"])
            span_text = tok.decode(ids[lo:hi])
            print("--- i=" + str(s["i"]))
            print("  total_tokens=" + str(len(ids)) + "  span=[" + str(lo) + "," + str(hi)
                  + ") len=" + str(hi - lo))
            print("  span_decoded=" + repr(span_text))
        return

    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager",
                                                 dtype=torch.bfloat16).to("mps").eval()
    print("model dtype:", model.dtype, flush=True)
    cfg = model.config
    Hh = cfg.num_attention_heads
    L = cfg.num_hidden_layers
    D = L * Hh
    X = np.zeros((N, D), dtype=np.float64)
    spans = np.zeros((N, 2), dtype=np.int64)
    t0 = time.time()
    for si, s in enumerate(samples):
        prompt = build_prompt(tok, s["question"])
        lo, hi, _ = user_span(tok, prompt, s["question"])
        spans[si] = (lo, hi)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        feat = np.empty(D)
        for li, attn in enumerate(out.attentions):
            A = attn[0].float().cpu().numpy()              # (H, T, T) float32 for entropy math
            rows = A[:, lo:hi, :]                          # (H, S, T) causal-softmaxed rows
            rs = rows.sum(-1)
            # bf16 rounding gives |rowsum-1| ~ 3e-3 (measured); a real masking bug would be orders off
            assert np.allclose(rs, 1.0, atol=1e-2), "row not normalized at layer " + str(li)
            rows = rows / rs[..., None]                    # exact renorm in float32 before entropy
            H2 = -np.log(np.clip((rows ** 2).sum(-1), 1e-12, None))   # (H, S)
            feat[li * Hh:(li + 1) * Hh] = H2.mean(-1)
        X[si] = feat
        if (si + 1) % 100 == 0:
            el = time.time() - t0
            print("  " + str(si + 1) + "/" + str(N) + " " + str(int(el)) + "s ("
                  + format(el / (si + 1), ".2f") + "s/ex)", flush=True)
    y = np.array([s["em"] for s in samples], dtype=int)
    ii = np.array([s["i"] for s in samples], dtype=int)
    trunc = np.array([s["truncated"] for s in samples], dtype=bool)
    np.savez(NPZ, X=X, y=y, i=ii, truncated=trunc, spans=spans)
    print("saved " + str(NPZ), flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(X, y))
    main_aucs = cv_auroc(X, y, 1.0, folds)
    scalar = X.mean(axis=1, keepdims=True)                 # baseline (a): 1-dim mean entropy
    base_aucs = cv_auroc(scalar, y, 1.0, folds)
    c_grid = {}
    for C in (0.01, 0.1, 1.0):
        c_grid[str(C)] = float(np.mean(cv_auroc(X, y, C, folds)))
    Xe, ye = X[~trunc], y[~trunc]
    folds_e = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xe, ye))
    excl_aucs = cv_auroc(Xe, ye, 1.0, folds_e)

    m = float(np.mean(main_aucs))
    gate = "STRONG" if m >= 0.72 else ("PASS" if m >= 0.65 else "FAIL")
    summary = {
        "model": MODEL, "n": N, "dims": D, "label_source": str(JSONL),
        "main_L1LR_C1.0": {"folds": [float(a) for a in main_aucs],
                           "mean": m, "std": float(np.std(main_aucs))},
        "baseline_scalar_mean_entropy": {"mean": float(np.mean(base_aucs)),
                                         "std": float(np.std(base_aucs))},
        "C_sensitivity": c_grid,
        "excl_truncated": {"n": int((~trunc).sum()), "mean": float(np.mean(excl_aucs)),
                           "std": float(np.std(excl_aucs))},
        "gate": gate, "gate_rule": "mean AUROC >=0.65 PASS, >=0.72 STRONG",
        "anchor": "paper Table 6 TriviaQA question-only 0.79 (50k train)",
    }
    json.dump(summary, open(SUMM, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("GATE:", gate)


if __name__ == "__main__":
    main()
