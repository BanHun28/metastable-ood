"""F2 — label balance: does Qwen2.5-3B get a non-degenerate mix of correct/incorrect on each dataset?
TriviaQA/HotpotQA: generate short answer, grade by normalized substring match.
MedMCQA: argmax over option log-probs. ~40 examples each."""
import time, re, string, torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

OUT = "/Users/banhun/banhun28/lab/metastable-ood/results/f2_report.txt"
def log(s):
    print(s, flush=True); open(OUT, "a").write(s + "\n")
open(OUT, "w").close()

dev = "mps"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B", attn_implementation="eager", dtype=torch.float32).to(dev).eval()
log("loaded.")

def norm(s):
    s = s.lower().strip()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def gen(prompt, k=12):
    enc = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=k, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

def run_gen_ds(name, items, build, answers, n):
    correct = 0; t = time.time()
    for i in range(n):
        out = gen(build(items[i]))
        pred = norm(out.split("\n")[0])
        golds = answers(items[i])
        ok = any(norm(g) in pred or pred in norm(g) for g in golds if g)
        correct += ok
    acc = correct / n
    log(f"[{name}] n={n} acc={acc:.2f} ({correct}/{n})  {time.time()-t:.0f}s  "
        f"-> {'OK both classes' if 0.1<=acc<=0.9 else 'WARN degenerate'}")

# TriviaQA
try:
    tq = list(load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:40]"))
    run_gen_ds("TriviaQA",
               tq,
               lambda x: f"Question: {x['question']}\nAnswer:",
               lambda x: [x['answer']['value']] + list(x['answer'].get('aliases', [])),
               40)
except Exception as e:
    log(f"[TriviaQA] FAIL {str(e)[:140]}")

# HotpotQA
try:
    hq = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:40]"))
    def hp_build(x):
        ctx = " ".join(" ".join(s) for s in x["context"]["sentences"])[:3000]
        return f"Context: {ctx}\nQuestion: {x['question']}\nAnswer:"
    run_gen_ds("HotpotQA", hq, hp_build, lambda x: [x["answer"]], 40)
except Exception as e:
    log(f"[HotpotQA] FAIL {str(e)[:140]}")

# MedMCQA via logprob
try:
    md = list(load_dataset("openlifescienceai/medmcqa", split="validation[:40]"))
    letters = ["opa", "opb", "opc", "opd"]
    correct = 0; t = time.time()
    for x in md:
        stem = f"Question: {x['question']}\nAnswer:"
        scores = []
        for op in letters:
            txt = " " + str(x[op])
            enc = tok(stem + txt, return_tensors="pt").to(dev)
            with torch.no_grad():
                lp = torch.log_softmax(model(**enc).logits[0, :-1], -1)
            ids = enc["input_ids"][0, 1:]
            n_opt = tok(txt, return_tensors="pt")["input_ids"].shape[1]
            scores.append(lp[range(len(ids)), ids][-n_opt:].mean().item())
        correct += int(np.argmax(scores) == x["cop"])
    acc = correct / len(md)
    log(f"[MedMCQA] n={len(md)} acc={acc:.2f} ({correct}/{len(md)})  {time.time()-t:.0f}s  "
        f"-> {'OK both classes' if 0.1<=acc<=0.9 else 'WARN degenerate'}")
except Exception as e:
    log(f"[MedMCQA] FAIL {str(e)[:140]}")

log("F2 DONE")
