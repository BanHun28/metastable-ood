"""Hotpot question/context-section head-entropy features (forward-only, NO generation).

Labels reused from results/v2_regate_hotpot_n600.jsonl (em). Prompt identical to
scripts/v2_regate_hotpot.py (paper A.3, full ctx one-sentence-per-line, thinking template).

SECTION (pre-registered, DIFFERENT from trivia): the ENTIRE user-turn content
(Context+Question) — the paper's "question/context tokens" (Table 1 Q=1,243 includes context).
Do NOT cut to the question sentence only.

Feature math identical to scripts/v2_qsec_entropy_trivia.py: per-head 2-Renyi entropy in
float32 with row renormalization (atol=1e-2 assert), mean over section rows -> 448 dims.
Long sequences (1.4k-2.5k tokens): per-layer immediate float32->entropy->discard.

  uv run python scripts/v2_qsec_entropy_hotpot.py --check-bounds   # first-3 boundary check
  uv run python scripts/v2_qsec_entropy_hotpot.py                  # full extraction
"""
import sys, json, time, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "Qwen/Qwen3-1.7B"
SEED = 0
N = 600
# identical to scripts/v2_regate_hotpot.py (paper Appendix A.3 verbatim)
SYSTEM = ("You are a helpful assistant. "
          "Answer the question using the information in the provided passages."
          "Please answer questions in exactly this format:\n"
          "Answer: [1-5 words only]\n"
          "Certainty: [0-100]\n\n")
JSONL = RES / "v2_regate_hotpot_n600.jsonl"
NPZ = RES / "v2_qsec_entropy_hotpot.npz"


def build_ctx(x):
    sents = []
    for sl in x["context"]["sentences"]:
        sents.extend(sl)
    return "\n".join(sents)


def build_user(x):
    return "Context: " + build_ctx(x) + "\n\n" + "Question: " + x["question"] + "\n"


def build_prompt(tok, x):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user(x)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)


def user_span(tok, prompt, content):
    """Token span [lo, hi) of the FULL user-turn content via char offsets
    (same method as v2_qsec_entropy_trivia.py, content = whole user message)."""
    cstart = prompt.rindex(content)
    cend = cstart + len(content)
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    idxs = [t for t, (a, b) in enumerate(offs) if a < cend and b > cstart and b > a]
    lo, hi = idxs[0], idxs[-1] + 1
    return lo, hi, enc["input_ids"]


def load_samples():
    full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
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
        samples.append({"i": si, "x": x, "em": int(r["em"]),
                        "truncated": bool(r["truncated"]),
                        "parse_fail": bool(r["parse_fail"])})
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-bounds", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    samples = load_samples()
    print("sampling reproduced + all 600 question strings match jsonl", flush=True)

    if args.check_bounds:
        for s in samples[:3]:
            content = build_user(s["x"])
            prompt = build_prompt(tok, s["x"])
            lo, hi, ids = user_span(tok, prompt, content)
            span_text = tok.decode(ids[lo:hi])
            print("--- i=" + str(s["i"]))
            print("  total_tokens=" + str(len(ids)) + "  span=[" + str(lo) + "," + str(hi)
                  + ") len=" + str(hi - lo))
            print("  span_head=" + repr(span_text[:120]))
            print("  span_tail=" + repr(span_text[-120:]))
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
        content = build_user(s["x"])
        prompt = build_prompt(tok, s["x"])
        lo, hi, _ = user_span(tok, prompt, content)
        spans[si] = (lo, hi)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        feat = np.empty(D)
        for li, attn in enumerate(out.attentions):
            # peak-memory control: move one layer to cpu/float32, compute, discard
            A = attn[0].float().cpu().numpy()              # (H, T, T)
            rows = A[:, lo:hi, :]
            rs = rows.sum(-1)
            assert np.allclose(rs, 1.0, atol=1e-2), "row not normalized at layer " + str(li)
            rows = rows / rs[..., None]
            H2 = -np.log(np.clip((rows ** 2).sum(-1), 1e-12, None))
            feat[li * Hh:(li + 1) * Hh] = H2.mean(-1)
            del A, rows
        X[si] = feat
        del out
        if (si + 1) % 50 == 0:
            el = time.time() - t0
            print("  " + str(si + 1) + "/" + str(N) + " " + str(int(el)) + "s ("
                  + format(el / (si + 1), ".2f") + "s/ex)", flush=True)
    y = np.array([s["em"] for s in samples], dtype=int)
    ii = np.array([s["i"] for s in samples], dtype=int)
    trunc = np.array([s["truncated"] for s in samples], dtype=bool)
    pfail = np.array([s["parse_fail"] for s in samples], dtype=bool)
    np.savez(NPZ, X=X, y=y, i=ii, truncated=trunc, parse_fail=pfail, spans=spans)
    print("saved " + str(NPZ) + "  (label_mean=" + format(float(y.mean()), ".3f") + ")")


if __name__ == "__main__":
    main()
