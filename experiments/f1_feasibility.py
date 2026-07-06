"""F1 — Qwen2.5-3B feasibility on MPS: generation throughput + hook sanity for the 3 QA shapes.
Writes a plain-text report so we can decide generation-grading vs MCQA-only."""
import time, torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = "/Users/banhun/banhun28/lab/metastable-ood/results/f1_report.txt"
def log(s):
    print(s, flush=True)
    open(OUT, "a").write(s + "\n")

open(OUT, "w").close()
dev = "mps"
t0 = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B", attn_implementation="eager", dtype=torch.float32).to(dev).eval()
log(f"loaded Qwen2.5-3B in {time.time()-t0:.1f}s  layers={model.config.num_hidden_layers} "
    f"heads={model.config.num_attention_heads} kv={model.config.num_key_value_heads}")

# three prompt shapes mimicking the paper's datasets
short_q = "Question: What is the capital of France?\nAnswer:"                       # TriviaQA-like (short)
long_ctx = ("Context: " + ("The river flows north through the valley. " * 120) +
            "\nQuestion: Which direction does the river flow?\nAnswer:")            # HotpotQA-like (long ctx)
mcqa = ("Question: Which organ pumps blood?\nOptions:\nA) Liver\nB) Heart\n"
        "C) Lung\nD) Kidney\nAnswer:")                                              # MedMCQA-like

def time_forward(prompt, label):
    enc = tok(prompt, return_tensors="pt").to(dev)
    n = enc["input_ids"].shape[1]
    torch.mps.synchronize(); t = time.time()
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    torch.mps.synchronize()
    nan = bool(torch.isnan(out.attentions[-1]).any())
    log(f"[{label}] tokens={n}  forward+attn={time.time()-t:.2f}s  NaN={nan}")
    return n

def time_gen(prompt, label, k=8):
    enc = tok(prompt, return_tensors="pt").to(dev)
    torch.mps.synchronize(); t = time.time()
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=k, do_sample=False,
                            pad_token_id=tok.eos_token_id)
    torch.mps.synchronize()
    ans = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    log(f"[{label}] gen {k}tok={time.time()-t:.2f}s  ->  {ans.strip()[:60]!r}")

log("\n-- forward (feature extraction cost, with attentions) --")
for p, l in [(short_q, "short"), (long_ctx, "long_ctx"), (mcqa, "mcqa")]:
    time_forward(p, l)
log("\n-- generation (label cost) --")
for p, l in [(short_q, "short"), (long_ctx, "long_ctx"), (mcqa, "mcqa")]:
    time_gen(p, l)

# MCQA via option log-prob (no free generation) — the cheap grading path
log("\n-- MCQA argmax-logprob grading (no generation) --")
stem = "Question: Which organ pumps blood?\nAnswer:"
opts = [" Liver", " Heart", " Lung", " Kidney"]
torch.mps.synchronize(); t = time.time()
scores = []
for o in opts:
    enc = tok(stem + o, return_tensors="pt").to(dev)
    with torch.no_grad():
        lp = torch.log_softmax(model(**enc).logits[0, :-1], -1)
    ids = enc["input_ids"][0, 1:]
    n_opt = tok(o, return_tensors="pt")["input_ids"].shape[1]
    scores.append(lp[range(len(ids)), ids][-n_opt:].mean().item())
torch.mps.synchronize()
log(f"option logprobs={[round(s,2) for s in scores]} pick={opts[int(np.argmax(scores))].strip()} "
    f"({time.time()-t:.2f}s for 4 options)")
log("\nF1 DONE")
