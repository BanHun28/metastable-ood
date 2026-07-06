"""Appendix R Stage 1 — Llama-3.1-8B-Instruct TriviaQA labels (N=600, non-thinking).

Per docs/c3_preregistration.md Appendix R (registered 2026-06-11, gates fixed there):
  - model meta-llama/Llama-3.1-8B-Instruct, bf16, MPS, chat template, NO thinking logic
  - system prompt = paper Appendix A.1 verbatim (identical to v2_regate_probe.py)
  - greedy (do_sample=False, no temperature), max_new_tokens=64
  - SAME 600 questions as the Qwen3 run: seed-0 sampling reproduced and asserted row-by-row
    against results/v2_regate_probe_n600.jsonl questions; on any mismatch -> abort (no resampling)
  - grading: 3-way decomposition raw_strict / strict(normalize) / alias EM, bootstrap CI95
    (B=1000, seed=0)
  - NO gate verdict in code — numbers only; adjudication happens in review
  - resumable JSONL (skips already-done "i")

  uv run python scripts/v2_regate_trivia_llama8b.py [--n 600] [--smoke]
"""
import sys, json, time, string, re, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 0
MAX_NEW = 64
SYSTEM = ("You are a trivia expert. Please answer questions in exactly this format:\n"
          "Answer: [1-3 words only]\n"
          "Certainty: [0-100]\n\n")
REF_JSONL = RES / "v2_regate_probe_n600.jsonl"   # Qwen3 run: fixes the question set
ANS_RE = re.compile(r"Answer:\s*(.+?)(?:\s*Certainty\s*:|\n|$)", re.IGNORECASE)
CERT_RE = re.compile(r"Certainty\s*:", re.IGNORECASE)


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


TRAIL_NUM_RE = re.compile(r":\s*\d{1,3}\s*$")


def parse_answer(dec):
    """Amendment R-1 staged fallback. Returns (parsed|None, parse_method|None).
    (1) 'Answer:' line -> (2) text before 'Certainty:' -> (3) first non-blank line.
    (2)(3): strip a trailing ':<ws>1-3 digits' (keeps pure numeric answers like '1969')."""
    m = ANS_RE.search(dec)
    if m and m.group(1).strip():
        return m.group(1).strip(), "answer_line"
    m2 = CERT_RE.search(dec)
    if m2:
        pre = TRAIL_NUM_RE.sub("", dec[:m2.start()].strip()).strip()
        if pre:
            return pre, "pre_certainty"
    for line in dec.splitlines():
        if line.strip():
            s = TRAIL_NUM_RE.sub("", line.strip()).strip()
            if s:
                return s, "first_line"
            break  # first non-blank line only
    return None, None


def bootstrap_ci(vals, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    n = len(v)
    means = [v[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--smoke", action="store_true", help="first 5 examples, early break")
    args = ap.parse_args()

    jsonl = RES / ("v2_regate_trivia_llama8b_n" + str(args.n) + ".jsonl")
    summ_p = RES / ("v2_regate_trivia_llama8b_n" + str(args.n) + "_summary.json")
    log_p = RES / ("v2_regate_trivia_llama8b_n" + str(args.n) + ".log")

    def log(s):
        print(s, flush=True)
        open(log_p, "a").write(s + "\n")

    # ---- fixed question set: reproduce seed-0 sampling, assert vs the Qwen3 jsonl ----
    ref = {}
    for l in open(REF_JSONL):
        r = json.loads(l)
        ref[r["i"]] = r["question"]
    if len(ref) != 600:
        sys.exit("ABORT: reference jsonl does not contain exactly 600 rows -- cannot fix question set")
    full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(full), size=600, replace=False)
    ds = full.select(idx)
    for si in range(600):
        if ds[si]["question"] != ref[si]:
            sys.exit("ABORT: question mismatch at i=" + str(si) + " -- id restoration failed; "
                     "stopping per Appendix R (no self-resampling)")
    log("question set fixed: 600/600 match the Qwen3 run (v2_regate_probe_n600.jsonl)")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps").eval()
    log("model dtype: " + str(model.dtype))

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

    nrun = len(ds) if args.n >= 600 else args.n
    t0 = time.time()
    for si in range(done, nrun):
        x = ds[si]
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Question: " + x["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        gen_ids = g[0][enc["input_ids"].shape[1]:]
        n_gen = int(gen_ids.shape[0])
        truncated = bool(n_gen >= MAX_NEW)          # EOS not reached within budget
        dec = tok.decode(gen_ids, skip_special_tokens=True)

        if si == 0:
            log("=== rendered prompt (si=0, full text) ===")
            log(prompt)
            log("=== end rendered prompt ===")
        parsed, parse_method = parse_answer(dec)                    # Amendment R-1 fallback
        m = ANS_RE.search(dec)
        parsed_strict = m.group(1).strip() if m and m.group(1).strip() else None
        has_cert = bool(CERT_RE.search(dec))
        aliases = list(x["answer"].get("aliases", [])) + list(x["answer"].get("normalized_aliases", []))
        gold = x["answer"]["value"]
        gold_norm = {normalize_answer(a) for a in aliases if a}
        if parsed is not None:
            pn = normalize_answer(parsed)
            em = int(pn in gold_norm)
            strict = int(pn == normalize_answer(gold))
            raw_strict = int(parsed.strip() == gold.strip())
        else:
            em = strict = raw_strict = 0
        em_strict_parser = int(parsed_strict is not None
                               and normalize_answer(parsed_strict) in gold_norm)
        parsed_n_words = len(normalize_answer(parsed).split()) if parsed else 0
        out_f.write(json.dumps({
            "i": si, "question": x["question"], "gold": gold, "n_aliases": len(gold_norm),
            "raw_output": dec, "parsed_answer": parsed, "parse_method": parse_method,
            "parsed_n_words": parsed_n_words,
            "em": em, "em_strict_parser": em_strict_parser,
            "strict_single_gold": strict, "raw_strict": raw_strict,
            "parse_fail": parsed is None, "has_certainty_line": has_cert,
            "ans_tokens": n_gen, "truncated": truncated,
        }, ensure_ascii=False) + "\n")
        out_f.flush()
        if args.smoke and si < 20:
            log("--- [" + str(si) + "] Q: " + x["question"][:80])
            log("    gold=" + repr(gold) + " parsed=" + repr(parsed) + " method=" + str(parse_method)
                + " em=" + str(em) + " em_strict=" + str(em_strict_parser))
            log("    n_gen=" + str(n_gen) + " gen=" + repr(dec[:120]))
        if args.smoke and si + 1 >= 20:
            break
        if (si + 1) % 25 == 0:
            el = time.time() - t0
            rate = el / (si + 1 - done)
            log("  " + str(si + 1) + "/" + str(nrun) + " " + str(int(el)) + "s ("
                + format(rate, ".1f") + "s/ex, ETA " + format(rate * (nrun - si - 1) / 60, ".0f") + "min)")
    out_f.close()

    rows = []
    for l in open(jsonl):
        try:
            rows.append(json.loads(l))
        except Exception:
            pass
    n = len(rows)
    ems = [r["em"] for r in rows]
    lo, hi = bootstrap_ci(ems)
    at = [r["ans_tokens"] for r in rows]
    pm = {}
    for r in rows:
        pm[str(r.get("parse_method"))] = pm.get(str(r.get("parse_method")), 0) + 1
    # parsed_n_words: stored field, recomputed identically for rows written before the column existed
    for r in rows:
        if "parsed_n_words" not in r:
            p = r.get("parsed_answer")
            r["parsed_n_words"] = len(normalize_answer(p).split()) if p else 0
    n4 = [r for r in rows if r["parsed_n_words"] >= 4]
    summary = {
        "model": MODEL, "n": n, "seed": SEED, "max_new_tokens": MAX_NEW,
        "question_set": "fixed to Qwen3 run (asserted 600/600)",
        "acc_alias_em": float(np.mean(ems)), "acc_alias_em_ci95_bootstrap": [lo, hi],
        "acc_alias_em_strict_parser": float(np.mean([r.get("em_strict_parser", 0) for r in rows])),
        "acc_strict_single_gold": float(np.mean([r["strict_single_gold"] for r in rows])),
        "acc_raw_strict": float(np.mean([r["raw_strict"] for r in rows])),
        "parse_method_distribution": pm,
        "fallback_rate": float(np.mean([r.get("parse_method") in ("pre_certainty", "first_line")
                                        for r in rows])),
        "parse_fail_rate": float(np.mean([r["parse_fail"] for r in rows])),
        "truncated_rate": float(np.mean([r["truncated"] for r in rows])),
        "certainty_line_rate": float(np.mean([r["has_certainty_line"] for r in rows])),
        "ans_tokens": {"mean": float(np.mean(at)), "median": float(np.median(at)),
                       "p90": float(np.percentile(at, 90)), "anchor": "~9 tokens (paper)"},
        "parsed_n_words_ge4": {
            "share": float(len(n4) / n) if n else 0.0,
            "em0_share_within": float(np.mean([r["em"] == 0 for r in n4])) if n4 else None,
        },
        "note": "gate adjudication happens in review per Appendix R -- no verdict here",
        "note_template_header": ("chat template auto-header (Cutting Knowledge Date / Today Date "
                                 "26 Jul 2024) = template default, fixed string, run-date 무관"),
    }
    json.dump(summary, open(summ_p, "w"), indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
