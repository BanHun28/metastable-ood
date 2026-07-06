"""Trivia question-section per-head FLATNESS features (post-QK-Norm, pre-RoPE keys).

Per docs/c3_preregistration.md (incl. Amendment 1):
  - key/query source: model.layers[i].self_attn.{q_norm,k_norm} OUTPUT (post-QK-Norm, pre-RoPE;
    verified against transformers Qwen3Attention.forward: norm happens before apply_rotary_pos_emb)
  - formula identical to the C1/C2 implementation (v2_extract.py:56 sharp_an):
      flat(t) = 1 - (beta/d) * sum_j p_j ||k_j - kbar||^2,  p = softmax(beta * K[:t+1] @ q_t),
      beta = 1/sqrt(head_dim), d = head_dim.  GQA: kv heads repeated to all heads (np.repeat order).
  - prompt build identical to scripts/v2_qsec_entropy_trivia.py; section spans LOADED from
    results/v2_qsec_entropy_trivia.npz (recomputed and asserted equal — no new boundaries).
  - labels/i/truncated copied from the entropy npz; parse_fail joined from the regate jsonl.

  uv run python scripts/v2_qsec_flatness_trivia.py --check    # first 3: shapes/spans/value range
  uv run python scripts/v2_qsec_flatness_trivia.py            # full 600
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
SYSTEM = ("You are a trivia expert. Please answer questions in exactly this format:\n"
          "Answer: [1-3 words only]\n"
          "Certainty: [0-100]\n\n")
ENT_NPZ = RES / "v2_qsec_entropy_trivia.npz"
JSONL = RES / "v2_regate_probe_n600.jsonl"
OUT_NPZ = RES / "v2_qsec_flatness_trivia.npz"


def build_prompt(tok, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Question: " + question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)


def user_span(tok, prompt, content):
    cstart = prompt.rindex(content)
    cend = cstart + len(content)
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    idxs = [t for t, (a, b) in enumerate(offs) if a < cend and b > cstart and b > a]
    return idxs[0], idxs[-1] + 1, enc["input_ids"]


def flatness_layer(q, k, lo, hi, beta, n_rep):
    """Vectorized sharp_an over section rows. q:(T,H,hd) k:(T,KV,hd) torch float32 on device.
    Returns (H,) per-head mean flatness over rows [lo,hi)."""
    k = torch.repeat_interleave(k, n_rep, dim=1)            # (T,H,hd) — np.repeat-order GQA map
    T, H, hd = q.shape
    S = hi - lo
    qs = q[lo:hi]                                            # (S,H,hd)
    Z = beta * torch.einsum("shd,thd->hst", qs, k)           # (H,S,T)
    j = torch.arange(T, device=q.device)[None, :]
    t = (lo + torch.arange(S, device=q.device))[:, None]
    Z = Z.masked_fill((j > t)[None, :, :], float("-inf"))    # causal: j <= t
    P = torch.softmax(Z, dim=-1)                             # (H,S,T)
    kn2 = (k ** 2).sum(-1).transpose(0, 1)                   # (H,T)
    e2 = (P * kn2[:, None, :]).sum(-1)                       # (H,S)  sum_j p ||k_j||^2
    M = torch.einsum("hst,thd->hsd", P, k)                   # (H,S,hd) weighted mean key
    m2 = (M ** 2).sum(-1)                                    # (H,S)
    flat = 1.0 - (beta / hd) * (e2 - m2)                     # (H,S)
    return flat.mean(-1)                                     # (H,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    ent = np.load(ENT_NPZ)
    spans0, y0, i0, trunc0 = ent["spans"], ent["y"], ent["i"], ent["truncated"]
    pfail = np.zeros(N, dtype=bool)
    for l in open(JSONL):
        r = json.loads(l)
        pfail[r["i"]] = bool(r["parse_fail"])

    tok = AutoTokenizer.from_pretrained(MODEL)
    full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(full), size=N, replace=False)
    ds = full.select(idx)

    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager",
                                                 dtype=torch.bfloat16).to("mps").eval()
    cfg = model.config
    Hh, L = cfg.num_attention_heads, cfg.num_hidden_layers
    kvH = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // Hh)
    beta = 1.0 / np.sqrt(hd)
    n_rep = Hh // kvH
    D = L * Hh
    print(f"model dtype: {model.dtype}  H={Hh} kv={kvH} hd={hd} beta=1/sqrt({hd})", flush=True)

    store = {}
    handles = []
    li = 0
    for name, m in model.named_modules():
        if type(m).__name__.endswith("Attention"):
            handles.append(m.q_norm.register_forward_hook(
                (lambda i_: lambda mod, inp, out: store.__setitem__((i_, "q"), out.detach()))(li)))
            handles.append(m.k_norm.register_forward_hook(
                (lambda i_: lambda mod, inp, out: store.__setitem__((i_, "k"), out.detach()))(li)))
            li += 1
    assert li == L, f"hooked {li} attention layers, expected {L}"

    nrun = 3 if args.check else N
    X = np.zeros((N, D), dtype=np.float64)
    t0 = time.time()
    for si in range(nrun):
        x = ds[si]
        store.clear()
        prompt = build_prompt(tok, x["question"])
        lo2, hi2, ids = user_span(tok, prompt, "Question: " + x["question"])
        lo, hi = int(spans0[si][0]), int(spans0[si][1])
        assert (lo2, hi2) == (lo, hi), f"span mismatch at i={si}: recomputed ({lo2},{hi2}) vs stored ({lo},{hi})"
        assert hi <= len(ids), "span exceeds tokenized length"
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            model(**enc)
        feat = np.empty(D)
        for l in range(L):
            q = store[(l, "q")][0].float()                   # (T,H,hd) post-QK-Norm pre-RoPE
            k = store[(l, "k")][0].float()                   # (T,KV,hd)
            if si == 0 and l == 0:
                print(f"  hook shapes: q={tuple(q.shape)} k={tuple(k.shape)} (expect (T,{Hh},{hd})/(T,{kvH},{hd}))", flush=True)
            fl = flatness_layer(q, k, lo, hi, beta, n_rep)   # (H,)
            feat[l * Hh:(l + 1) * Hh] = fl.cpu().numpy()
        X[si] = feat
        if args.check:
            v = X[si]
            print(f"--- i={si} span=[{lo},{hi}) len={hi-lo} | flatness range [{v.min():.4f}, {v.max():.4f}] mean {v.mean():.4f}")
        elif (si + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  {si+1}/{N} {int(el)}s ({el/(si+1):.2f}s/ex)", flush=True)
    for h in handles:
        h.remove()
    if args.check:
        return
    np.savez(OUT_NPZ, X=X, y=y0, i=i0, truncated=trunc0, parse_fail=pfail, spans=spans0)
    print("saved", OUT_NPZ)


if __name__ == "__main__":
    main()
