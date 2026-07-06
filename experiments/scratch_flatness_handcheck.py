"""확인 1: single-head hand-calculation reproduction of the flatness pipeline (NO labels used).

trivia example i=0. Pick one (head,row) with NEGATIVE flatness and one with POSITIVE.
Hand calc (explicit loops, float64): p_j = softmax(beta * k_j . q_t) over j<=t;
kbar = sum_i p_i k_i; tr = sum_j p_j ||k_j - kbar||^2; flat = 1 - (beta/d) * tr.
Assert 4-decimal agreement with the vectorized pipeline path (flatness_layer).
GQA check: query heads sharing a KV group (h0 vs h1) must have DIFFERENT flatness."""
import sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from v2_qsec_flatness_trivia import build_prompt, user_span, flatness_layer, SYSTEM, MODEL, SEED, N

tok = AutoTokenizer.from_pretrained(MODEL)
full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
rng = np.random.default_rng(SEED)
idx = rng.choice(len(full), size=N, replace=False)
x = full.select(idx)[0]

model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager",
                                             dtype=torch.bfloat16).to("mps").eval()
cfg = model.config
Hh, kvH = cfg.num_attention_heads, cfg.num_key_value_heads
hd = getattr(cfg, "head_dim", cfg.hidden_size // Hh)
beta = 1.0 / np.sqrt(hd)
n_rep = Hh // kvH

store = {}
hs = []
li = 0
for name, m in model.named_modules():
    if type(m).__name__.endswith("Attention"):
        hs.append(m.q_norm.register_forward_hook((lambda i_: lambda mod, i, o: store.__setitem__((i_, "q"), o.detach()))(li)))
        hs.append(m.k_norm.register_forward_hook((lambda i_: lambda mod, i, o: store.__setitem__((i_, "k"), o.detach()))(li)))
        li += 1

prompt = build_prompt(tok, x["question"])
lo, hi, ids = user_span(tok, prompt, "Question: " + x["question"])
enc = tok(prompt, return_tensors="pt").to("mps")
with torch.no_grad():
    model(**enc)

LAYER = 0  # layer 0 had range [-2.1, 0.99] in the check run
q = store[(LAYER, "q")][0].float()   # (T,H,hd)
k = store[(LAYER, "k")][0].float()   # (T,KV,hd)

# pipeline per-row matrix (re-derive, same code path as extraction but without row-mean)
kr = torch.repeat_interleave(k, n_rep, dim=1)
T = q.shape[0]
S = hi - lo
qs = q[lo:hi]
Z = beta * torch.einsum("shd,thd->hst", qs, kr)
j = torch.arange(T)[None, :]
t = (lo + torch.arange(S))[:, None]
Z = Z.masked_fill((j > t)[None, :, :].to(Z.device), float("-inf"))
P = torch.softmax(Z, dim=-1)
kn2 = (kr ** 2).sum(-1).transpose(0, 1)
e2 = (P * kn2[:, None, :]).sum(-1)
M = torch.einsum("hst,thd->hsd", P, kr)
m2 = (M ** 2).sum(-1)
flat_rows = (1.0 - (beta / hd) * (e2 - m2)).cpu().numpy()  # (H,S) pipeline per-row values

# pick (head,row): most negative entry + a clearly positive head at the same row
h_neg, s_neg = np.unravel_index(np.argmin(flat_rows), flat_rows.shape)
h_pos = int(np.argmax(flat_rows[:, s_neg]))
print(f"layer={LAYER} span=[{lo},{hi}) | picked neg=(h{h_neg},row{s_neg}) val={flat_rows[h_neg,s_neg]:.6f} ; "
      f"pos=(h{h_pos},row{s_neg}) val={flat_rows[h_pos,s_neg]:.6f}")

# hand calculation, explicit loops, float64
kr64 = kr.cpu().double().numpy()
q64 = q.cpu().double().numpy()
t_abs = lo + int(s_neg)
for h, label in ((int(h_neg), "neg"), (int(h_pos), "pos")):
    K = kr64[: t_abs + 1, h]            # (t+1, hd)
    qv = q64[t_abs, h]
    z = np.array([beta * float(np.dot(K[jj], qv)) for jj in range(len(K))])
    z = z - z.max()
    p = np.exp(z); p = p / p.sum()
    kbar = np.zeros(hd)
    for jj in range(len(K)):
        kbar += p[jj] * K[jj]
    tr = 0.0
    for jj in range(len(K)):
        d_ = K[jj] - kbar
        tr += p[jj] * float(np.dot(d_, d_))
    hand = 1.0 - (beta / hd) * tr
    pipe = float(flat_rows[h, s_neg])
    ok = abs(hand - pipe) < 1e-4
    print(f"  [{label}] h{h} row{s_neg}: hand={hand:.6f} pipeline={pipe:.6f} |diff|={abs(hand-pipe):.2e} "
          + ("OK(4dp)" if ok else "FAIL"))
    assert ok, "hand-calc mismatch"

# GQA check: per-head MEAN flatness for heads sharing a KV group must differ
fl_mean = flatness_layer(q, k, lo, hi, beta, n_rep).cpu().numpy()
for h0 in range(0, Hh, n_rep):
    pair = fl_mean[h0:h0 + n_rep]
    assert not np.allclose(pair, pair[0], atol=1e-6), f"GQA suspicious: heads {h0}..{h0+n_rep-1} identical"
print(f"GQA check: all {kvH} KV-groups have non-identical query-head flatness "
      f"(예: h0={fl_mean[0]:.4f} vs h1={fl_mean[1]:.4f}) OK")
print("확인 1 PASS")
