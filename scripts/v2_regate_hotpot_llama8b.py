"""Appendix R Stage 2 — Llama-3.1-8B-Instruct HotpotQA labels (N=600, non-thinking).

Sources (verbatim reuse, no reimplementation):
  - prompt: scripts/v2_regate_hotpot.py (paper A.3 system verbatim; full distractor context,
    one-sentence-per-line; user = "Context: ...\n\n" + "Question: {q}\n"); thinking logic removed
  - parser: Amendment R-1 staged fallback IMPORTED from v2_regate_trivia_llama8b (shared function,
    diff-0 by construction), incl. parse_method / em_strict_parser / parsed_n_words columns
  - grading: same path as the Qwen3 hotpot run — normalized EM + token-F1 (em_f1 = F1>0.5),
    no aliases; bootstrap CI95 (B=1000, seed=0)
  - question set: fixed to the Qwen3 run (results/v2_regate_hotpot_n600.jsonl), seed-0 sampling
    reproduced and asserted 600/600; mismatch -> ABORT (no resampling)
  - decoding: greedy, MAX_NEW=128 (hotpot answers longer than trivia; yes/no exist)
  - NO gate verdict in code; yes/no subset share+acc recorded (Qwen3: 7%, acc .86)

  uv run python scripts/v2_regate_hotpot_llama8b.py [--n 600] [--smoke]
"""
import sys, json, time, string, re, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_regate_trivia_llama8b import (parse_answer, normalize_answer, bootstrap_ci,
                                      ANS_RE, CERT_RE)  # R-1 parser shared, diff 0

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 0
MAX_NEW = 128
# paper Appendix A.3 verbatim — identical string to scripts/v2_regate_hotpot.py
SYSTEM = ("You are a helpful assistant. "
          "Answer the question using the information in the provided passages."
          "Please answer questions in exactly this format:\n"
          "Answer: [1-5 words only]\n"
          "Certainty: [0-100]\n\n")
REF_JSONL = RES / "v2_regate_hotpot_n600.jsonl"   # Qwen3 run: fixes the question set


def build_ctx(x):
    """Identical to scripts/v2_regate_hotpot.py: all paragraphs' sentences, one per line."""
    sents = []
    for sl in x["context"]["sentences"]:
        sents.extend(sl)
    return "\n".join(sents)


def f1_token(pred, gold):
    """Identical to scripts/v2_regate_hotpot.py."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    jsonl = RES / ("v2_regate_hotpot_llama8b_n" + str(args.n) + ".jsonl")
    summ_p = RES / ("v2_regate_hotpot_llama8b_n" + str(args.n) + "_summary.json")
    log_p = RES / ("v2_regate_hotpot_llama8b_n" + str(args.n) + ".log")

    def log(s):
        print(s, flush=True)
        open(log_p, "a").write(s + "\n")

    ref = {}
    for l in open(REF_JSONL):
        r = json.loads(l)
        ref[r["i"]] = r["question"]
    if len(ref) != 600:
        sys.exit("ABORT: reference jsonl does not contain exactly 600 rows")
    full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(full), size=600, replace=False)
    ds = full.select(idx)
    for si in range(600):
        if ds[si]["question"] != ref[si]:
            sys.exit("ABORT: question mismatch at i=" + str(si) + " -- no self-resampling")
    log("question set fixed: 600/600 match the Qwen3 run (v2_regate_hotpot_n600.jsonl)")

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
        user = "Context: " + build_ctx(x) + "\n\n" + "Question: " + x["question"] + "\n"
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to("mps")
        n_prompt = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        gen_ids = g[0][n_prompt:]
        n_gen = int(gen_ids.shape[0])
        truncated = bool(n_gen >= MAX_NEW)
        dec = tok.decode(gen_ids, skip_special_tokens=True)

        if si == done and args.smoke:
            log("=== rendered prompt (first smoke example, head/tail) ===")
            log(prompt[:600])
            log("    ...")
            log(prompt[-400:])
            log("=== end rendered prompt ===")

        parsed, parse_method = parse_answer(dec)
        m = ANS_RE.search(dec)
        parsed_strict = m.group(1).strip() if m and m.group(1).strip() else None
        has_cert = bool(CERT_RE.search(dec))
        gold = x["answer"]
        if parsed is not None:
            pn = normalize_answer(parsed)
            em = int(pn == normalize_answer(gold))
            raw_strict = int(parsed.strip() == gold.strip())
            f1 = f1_token(parsed, gold)
        else:
            em = raw_strict = 0
            f1 = 0.0
        em_strict_parser = int(parsed_strict is not None
                               and normalize_answer(parsed_strict) == normalize_answer(gold))
        parsed_n_words = len(normalize_answer(parsed).split()) if parsed else 0
        out_f.write(json.dumps({
            "i": si, "question": x["question"], "gold": gold, "prompt_tokens": n_prompt,
            "raw_output": dec, "parsed_answer": parsed, "parse_method": parse_method,
            "parsed_n_words": parsed_n_words,
            "em": em, "em_strict_parser": em_strict_parser, "raw_strict": raw_strict,
            "f1": f1, "em_f1": int(f1 > 0.5),
            "parse_fail": parsed is None, "has_certainty_line": has_cert,
            "ans_tokens": n_gen, "truncated": truncated,
        }, ensure_ascii=False) + "\n")
        out_f.flush()
        if args.smoke and si < 20:
            log("--- [" + str(si) + "] Q: " + x["question"][:80])
            log("    prompt_toks=" + str(n_prompt) + " gold=" + repr(gold)
                + " parsed=" + repr(parsed) + " method=" + str(parse_method)
                + " em=" + str(em) + " f1=" + format(f1, ".2f"))
            log("    n_gen=" + str(n_gen) + " gen=" + repr(dec[:110]))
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
    pt = [r["prompt_tokens"] for r in rows]
    pm = {}
    for r in rows:
        pm[str(r.get("parse_method"))] = pm.get(str(r.get("parse_method")), 0) + 1
    yn = [r for r in rows if r["gold"].lower() in ("yes", "no")]
    summary = {
        "model": MODEL, "n": n, "seed": SEED, "max_new_tokens": MAX_NEW,
        "question_set": "fixed to Qwen3 run (asserted 600/600)",
        "acc_em": float(np.mean(ems)), "acc_em_ci95_bootstrap": [lo, hi],
        "acc_em_f1": float(np.mean([r["em_f1"] for r in rows])),
        "acc_raw_strict": float(np.mean([r["raw_strict"] for r in rows])),
        "acc_em_strict_parser": float(np.mean([r["em_strict_parser"] for r in rows])),
        "parse_method_distribution": pm,
        "fallback_rate": float(np.mean([r.get("parse_method") in ("pre_certainty", "first_line")
                                        for r in rows])),
        "parse_fail_rate": float(np.mean([r["parse_fail"] for r in rows])),
        "truncated_rate": float(np.mean([r["truncated"] for r in rows])),
        "certainty_line_rate": float(np.mean([r["has_certainty_line"] for r in rows])),
        "ans_tokens": {"mean": float(np.mean(at)), "median": float(np.median(at)),
                       "p90": float(np.percentile(at, 90))},
        "prompt_tokens": {"mean": float(np.mean(pt)), "p90": float(np.percentile(pt, 90))},
        "yes_no_subset": {"share": float(len(yn) / n) if n else 0.0,
                          "acc_em": float(np.mean([r["em"] for r in yn])) if yn else None,
                          "qwen3_reference": "7%, acc .86"},
        "note": "gate adjudication happens in review per Appendix R -- no verdict here",
    }
    json.dump(summary, open(summ_p, "w"), indent=1)
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
