"""HotpotQA thinking-label generation under the validated paper regime (mirror of
scripts/v2_regate_probe.py, which passed the TriviaQA acc gate at .335).

Differences from the trivia probe (everything else identical: greedy, MAX_NEW=1024,
bf16, token-id think split, Certainty-safe Answer regex, resumable JSONL):
  - dataset: hotpotqa/hotpot_qa "distractor" validation, seed-0 sample of N
  - prompt: paper Appendix A.3 verbatim (system below); user = "Context: {ctx}\n\n" +
    "Question: {q}\n" with ctx = ALL paragraphs' sentences flattened ONE PER LINE (full, no cap)
  - gold: single answer string (no aliases) -> normalized EM, plus standard token-F1 (em_f1 = F1>0.5)
  - gate: CI95 contains 0.38 (paper Table 1 Qwen3-1.7B hotpot) OR lo >= 0.33

  uv run python scripts/v2_regate_hotpot.py --smoke          # 5 examples, early break
  uv run python scripts/v2_regate_hotpot.py [--n 600]
"""
import sys, json, time, string, re, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "Qwen/Qwen3-1.7B"
# paper Appendix A.3 verbatim — NOTE: no space between "passages." and "Please" (paper concatenates so)
SYSTEM = ("You are a helpful assistant. "
          "Answer the question using the information in the provided passages."
          "Please answer questions in exactly this format:\n"
          "Answer: [1-5 words only]\n"
          "Certainty: [0-100]\n\n")
MAX_NEW = 1024
# paper anchors (Table 1, Qwen3-1.7B hotpot): acc ~0.38, think ~316 tokens, ans ~19 tokens
SEED = 0
THINK_END_ID = 151668  # </think>
ANS_RE = re.compile(r"Answer:\s*(.+?)(?:\s*Certainty\s*:|\n|$)", re.IGNORECASE)


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = " ".join(w for w in s.split() if w not in ("a", "an", "the"))
    return s


def f1_token(pred, gold):
    """Standard hotpot token-F1 on normalized strings (empty-string edge cases handled)."""
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = {}
    for w in pt:
        common[w] = min(pt.count(w), gt.count(w))
    nsame = sum(common.values())
    if nsame == 0:
        return 0.0
    prec = nsame / len(pt)
    rec = nsame / len(gt)
    return 2 * prec * rec / (prec + rec)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def build_ctx(x):
    """Paper style: flatten all paragraphs' sentences, ONE SENTENCE PER LINE."""
    sents = []
    for sl in x["context"]["sentences"]:
        sents.extend(sl)
    return "\n".join(sents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    assert "Base" not in MODEL
    tag = "n" + str(args.n)
    jsonl = RES / ("v2_regate_hotpot_" + tag + ".jsonl")
    summ_p = RES / ("v2_regate_hotpot_" + tag + "_summary.json")
    log_p = RES / ("v2_regate_hotpot_" + tag + ".log")

    def log(s):
        print(s, flush=True)
        open(log_p, "a").write(s + "\n")

    tok = AutoTokenizer.from_pretrained(MODEL)
    assert tok.convert_tokens_to_ids("</think>") == THINK_END_ID
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps").eval()
    log("model dtype: " + str(model.dtype))

    full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(full), size=args.n, replace=False)
    ds = full.select(idx)

    done = 0
    if jsonl.exists():
        lines = open(jsonl).read().splitlines()
        good = []
        for l in lines:
            try:
                json.loads(l)
                good.append(l)
            except Exception:
                break
        if len(good) != len(lines):
            open(jsonl, "w").write("\n".join(good) + ("\n" if good else ""))
            log("resume: dropped " + str(len(lines) - len(good)) + " partial line(s)")
        done = len(good)
        log("resume: " + str(done) + " examples already done")
    out_f = open(jsonl, "a")

    t0 = time.time()
    for si in range(done, len(ds)):
        x = ds[si]
        user = "Context: " + build_ctx(x) + "\n\n" + "Question: " + x["question"] + "\n"
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        enc = tok(prompt, return_tensors="pt").to("mps")
        n_prompt = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        gen_ids = g[0][n_prompt:]
        n_gen = int(gen_ids.shape[0])
        truncated = bool(n_gen >= MAX_NEW)
        dec = tok.decode(gen_ids, skip_special_tokens=True)
        ids = gen_ids.tolist()
        try:
            cut = len(ids) - ids[::-1].index(THINK_END_ID)
        except ValueError:
            cut = len(ids) if truncated else 0
        ans_part = tok.decode(ids[cut:], skip_special_tokens=True)
        think_tokens, ans_tokens = cut, len(ids) - cut

        m = ANS_RE.search(ans_part)
        parsed = m.group(1).strip() if m else None
        gold = x["answer"]
        if parsed is not None:
            pn = normalize_answer(parsed)
            em = int(pn == normalize_answer(gold))
            raw_strict = int(parsed.strip() == gold.strip())
            f1 = f1_token(parsed, gold)
        else:
            em = 0
            raw_strict = 0
            f1 = 0.0
        out_f.write(json.dumps({
            "i": si, "question": x["question"], "gold": gold,
            "prompt_tokens": n_prompt, "raw_output": dec, "parsed_answer": parsed,
            "em": em, "raw_strict": raw_strict, "f1": f1, "em_f1": int(f1 > 0.5),
            "parse_fail": parsed is None,
            "think_tokens": think_tokens, "ans_tokens": ans_tokens, "truncated": truncated,
        }, ensure_ascii=False) + "\n")
        out_f.flush()
        if args.smoke and si < 5:
            log("--- [" + str(si) + "] Q: " + x["question"][:80])
            log("    prompt_toks=" + str(n_prompt) + " gold=" + repr(gold)
                + " parsed=" + repr(parsed) + " em=" + str(em) + " f1=" + format(f1, ".2f"))
            log("    think=" + str(think_tokens) + " (anchor ~316)  ans=" + repr(ans_part.strip()[:120]))
        if args.smoke and si + 1 >= 5:
            break
        if (si + 1) % 10 == 0:
            el = time.time() - t0
            rate = el / (si + 1 - done)
            log("  " + str(si + 1) + "/" + str(len(ds)) + " " + str(int(el)) + "s ("
                + format(rate, ".1f") + "s/ex, ETA " + format(rate * (len(ds) - si - 1) / 60, ".0f") + "min)")
    out_f.close()

    rows = []
    for l in open(jsonl):
        try:
            rows.append(json.loads(l))
        except Exception:
            pass
    n = len(rows)
    k = sum(r["em"] for r in rows)
    lo, hi = wilson_ci(k, n)
    pf = sum(r["parse_fail"] for r in rows) / n
    pf_ex = sum(1 for r in rows if r["parse_fail"] and not r["truncated"]) / n
    tr = sum(r["truncated"] for r in rows) / n
    tt = [r["think_tokens"] for r in rows]
    pt = [r["prompt_tokens"] for r in rows]
    if args.smoke:
        gate = "SKIPPED (smoke)"
    else:
        gate = "PASS" if (lo <= 0.38 <= hi) or lo >= 0.33 else "FAIL"
    summary = {
        "model": MODEL, "n": n, "seed": SEED,
        "acc_em": k / n, "acc_ci95": [lo, hi],
        "acc_em_f1": sum(r["em_f1"] for r in rows) / n,
        "acc_raw_strict": sum(r["raw_strict"] for r in rows) / n,
        "parse_fail_rate": pf, "parse_fail_excl_trunc": pf_ex, "truncated_rate": tr,
        "prompt_tokens": {"mean": float(np.mean(pt)), "p90": float(np.percentile(pt, 90))},
        "think_tokens": {"mean": float(np.mean(tt)), "median": float(np.median(tt))},
        "gate": gate,
        "gate_rule": "CI95 contains 0.38 (paper Table 1 Qwen3-1.7B hotpot) OR lo >= 0.33",
    }
    json.dump(summary, open(summ_p, "w"), indent=1)
    log(json.dumps(summary, indent=1))
    log("GATE: " + gate)


if __name__ == "__main__":
    main()
