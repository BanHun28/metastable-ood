"""HeadEntropy(2602.13699) regime reproduction probe — TriviaQA acc re-gate.

Paper setup (do NOT alter): post-trained Qwen/Qwen3-1.7B, thinking mode, greedy,
max_new_tokens=1024, zero-shot, system prompt forcing "Answer: X / Certainty: NN",
TriviaQA rc.nocontext closed-book, official alias-normalized exact match.

GATE: acc 95% CI contains 0.33 OR lower bound >= 0.28.  (acc reproduction only;
AUROC reproduction is a separate, bigger-N concern.)

Resumable: appends one JSON line per example to the .jsonl; on restart skips done lines.

  uv run python scripts/v2_regate_probe.py [--n 600] [--smoke]
"""
import sys, json, time, string, re, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "Qwen/Qwen3-1.7B"  # post-trained repo (the -Base variant is "Qwen/Qwen3-1.7B-Base")
SYSTEM = ("You are a trivia expert. Please answer questions in exactly this format:\n"
          "Answer: [1-3 words only]\n"
          "Certainty: [0-100]\n\n")
MAX_NEW = 1024
SEED = 0
THINK_END_ID = 151668  # </think>
ANS_RE = re.compile(r"Answer:\s*(.+?)(?:\s*Certainty\s*:|\n|$)", re.IGNORECASE)


def normalize_answer(s):
    """SQuAD/TriviaQA standard: lower, remove punctuation, remove articles, fix whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = " ".join(w for w in s.split() if w not in ("a", "an", "the"))
    return s


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--smoke", action="store_true", help="print first 5 raw outputs")
    args = ap.parse_args()

    assert "Base" not in MODEL, "must be the post-trained model, not -Base"
    jsonl = RES / ("v2_regate_probe_n" + str(args.n) + ".jsonl")
    summ_p = RES / ("v2_regate_probe_n" + str(args.n) + "_summary.json")
    log_p = RES / ("v2_regate_probe_n" + str(args.n) + ".log")

    def log(s):
        print(s, flush=True)
        open(log_p, "a").write(s + "\n")

    tok = AutoTokenizer.from_pretrained(MODEL)
    assert tok.convert_tokens_to_ids("</think>") == THINK_END_ID, "THINK_END_ID mismatch"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps").eval()
    log("model dtype: " + str(model.dtype))

    full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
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
                break  # partial trailing line: drop it and everything after
        if len(good) != len(lines):
            open(jsonl, "w").write("\n".join(good) + ("\n" if good else ""))
            log("resume: dropped " + str(len(lines) - len(good)) + " partial line(s)")
        done = len(good)
        log("resume: " + str(done) + " examples already done")
    out_f = open(jsonl, "a")

    t0 = time.time()
    for si in range(done, len(ds)):
        x = ds[si]
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Question: " + x["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        gen_ids = g[0][enc["input_ids"].shape[1]:]
        n_gen = int(gen_ids.shape[0])
        truncated = bool(n_gen >= MAX_NEW)
        dec = tok.decode(gen_ids, skip_special_tokens=True)

        # token-id based think/answer split (Qwen official pattern; robust to
        # skip_special_tokens stripping the tag from decoded text)
        ids = gen_ids.tolist()
        try:
            cut = len(ids) - ids[::-1].index(THINK_END_ID)  # position right after </think>
        except ValueError:
            cut = len(ids) if truncated else 0  # no </think>: all thinking if truncated, else all answer
        think_part = tok.decode(ids[:cut], skip_special_tokens=True)
        ans_part = tok.decode(ids[cut:], skip_special_tokens=True)
        think_tokens, ans_tokens = cut, len(ids) - cut

        m = ANS_RE.search(ans_part)
        parsed = m.group(1).strip() if m else None
        aliases = list(x["answer"].get("aliases", [])) + list(x["answer"].get("normalized_aliases", []))
        gold_norm = {normalize_answer(a) for a in aliases if a}
        if parsed is not None:
            pn = normalize_answer(parsed)
            em = int(pn in gold_norm)
            strict = int(pn == normalize_answer(x["answer"]["value"]))
        else:
            em = 0
            strict = 0
        raw_strict = int(parsed is not None
                         and parsed.strip() == x["answer"]["value"].strip())
        out_f.write(json.dumps({
            "i": si, "question": x["question"], "gold": x["answer"]["value"],
            "n_aliases": len(gold_norm), "raw_output": dec, "parsed_answer": parsed,
            "em": em, "strict_single_gold": strict, "raw_strict": raw_strict,
            "parse_fail": parsed is None,
            "think_tokens": think_tokens, "ans_tokens": ans_tokens, "truncated": truncated,
        }, ensure_ascii=False) + "\n")
        out_f.flush()
        if args.smoke and si < 5:
            log("--- [" + str(si) + "] Q: " + x["question"][:80])
            log("    gold=" + repr(x["answer"]["value"]) + " parsed=" + repr(parsed)
                + " em=" + str(em) + " strict=" + str(strict) + " raw_strict=" + str(raw_strict))
            log("    cut=" + str(cut) + "/" + str(n_gen)
                + " raw_head=" + repr(dec[:90]) + " ans=" + repr(ans_part.strip()[:120]))
        if args.smoke and si + 1 >= 5:
            break
        if (si + 1) % 10 == 0:
            el = time.time() - t0
            rate = el / (si + 1 - done)
            eta_min = rate * (len(ds) - si - 1) / 60
            log("  " + str(si + 1) + "/" + str(len(ds)) + " " + str(int(el)) + "s"
                + " (" + format(rate, ".1f") + "s/ex, ETA " + format(eta_min, ".0f") + "min)")
    out_f.close()

    rows = []
    for l in open(jsonl):
        try:
            rows.append(json.loads(l))
        except Exception:
            pass  # drop a trailing partial line
    n = len(rows)
    k = sum(r["em"] for r in rows)
    lo, hi = wilson_ci(k, n)
    k_strict = sum(r["strict_single_gold"] for r in rows)
    k_raw = sum(r.get("raw_strict", 0) for r in rows)
    pf = sum(r["parse_fail"] for r in rows) / n
    pf_ex = sum(1 for r in rows if r["parse_fail"] and not r["truncated"]) / n
    tr = sum(r["truncated"] for r in rows) / n
    tt = [r["think_tokens"] for r in rows]
    at = [r["ans_tokens"] for r in rows]
    if args.smoke:
        gate = "SKIPPED (smoke)"
    else:
        gate = "PASS" if (lo <= 0.33 <= hi) or lo >= 0.28 else "FAIL"
    summary = {
        "model": MODEL, "n": n, "seed": SEED,
        "acc_alias_em": k / n, "acc_ci95": [lo, hi],
        "acc_strict_single_gold": k_strict / n,
        "acc_raw_strict": k_raw / n,
        "parse_fail_rate": pf, "parse_fail_excl_trunc": pf_ex, "truncated_rate": tr,
        "think_tokens": {"mean": float(np.mean(tt)), "median": float(np.median(tt)),
                         "p90": float(np.percentile(tt, 90))},
        "ans_tokens": {"mean": float(np.mean(at)), "median": float(np.median(at))},
        "gate": gate,
        "gate_rule": "CI95 contains 0.33 OR lower bound >= 0.28",
    }
    json.dump(summary, open(summ_p, "w"), indent=1)
    log(json.dumps(summary, indent=1))
    log("GATE: " + summary["gate"])


if __name__ == "__main__":
    main()
