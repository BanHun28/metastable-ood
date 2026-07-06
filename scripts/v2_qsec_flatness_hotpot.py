"""Hotpot question/context-section per-head FLATNESS features (post-QK-Norm, pre-RoPE keys).

Mirror of scripts/v2_qsec_flatness_trivia.py with hotpot prompt build (identical to
scripts/v2_qsec_entropy_hotpot.py / v2_regate_hotpot.py, paper A.3). Section spans LOADED
from results/v2_qsec_entropy_hotpot.npz (recomputed + asserted). Formula/beta/d per
docs/c3_preregistration.md Amendment 1.

  uv run python scripts/v2_qsec_flatness_hotpot.py --check
  uv run python scripts/v2_qsec_flatness_hotpot.py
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
SYSTEM = ("You are a helpful assistant. "
          "Answer the question using the information in the provided passages."
          "Please answer questions in exactly this format:\n"
          "Answer: [1-5 words only]\n"
          "Certainty: [0-100]\n\n")
ENT_NPZ = RES / "v2_qsec_entropy_hotpot.npz"
OUT_NPZ = RES / "v2_qsec_flatness_hotpot.npz"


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
    cstart = prompt.rindex(content)
    cend = cstart + len(content)
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    idxs = [t for t, (a, b) in enumerate(offs) if a < cend and b > cstart and b > a]
    return idxs[0], idxs[-1] + 1, enc["input_ids"]


def flatness_layer(q, k, lo, hi, beta, n_rep):
    """Identical to v2_qsec_flatness_trivia.py:flatness_layer."""
    k = torch.repeat_interleave(k, n_rep, dim=1)
    T, H, hd = q.shape
    S = hi - lo
    qs = q[lo:hi]
    Z = beta * torch.einsum("shd,thd->hst", qs, k)
    j = torch.arange(T, device=q.device)[None, :]
    t = (lo + torch.arange(S, device=q.device))[:, None]
    Z = Z.masked_fill((j > t)[None, :, :], float("-inf"))
    P = torch.softmax(Z, dim=-1)
    kn2 = (k ** 2).sum(-1).transpose(0, 1)
    e2 = (P * kn2[:, None, :]).sum(-1)
    M = torch.einsum("hst,thd->hsd", P, k)
    m2 = (M ** 2).sum(-1)
    flat = 1.0 - (beta / hd) * (e2 - m2)
    return flat.mean(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    ent = np.load(ENT_NPZ)
    spans0, y0, i0 = ent["spans"], ent["y"], ent["i"]
    trunc0, pfail0 = ent["truncated"], ent["parse_fail"]

    tok = AutoTokenizer.from_pretrained(MODEL)
    full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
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
    assert li == L

    nrun = 3 if args.check else N
    X = np.zeros((N, D), dtype=np.float64)
    t0 = time.time()
    for si in range(nrun):
        x = ds[si]
        store.clear()
        prompt = build_prompt(tok, x)
        lo2, hi2, ids = user_span(tok, prompt, build_user(x))
        lo, hi = int(spans0[si][0]), int(spans0[si][1])
        assert (lo2, hi2) == (lo, hi), f"span mismatch at i={si}"
        assert hi <= len(ids)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            model(**enc)
        feat = np.empty(D)
        for l in range(L):
            q = store[(l, "q")][0].float()
            k = store[(l, "k")][0].float()
            if si == 0 and l == 0:
                print(f"  hook shapes: q={tuple(q.shape)} k={tuple(k.shape)}", flush=True)
            fl = flatness_layer(q, k, lo, hi, beta, n_rep)
            feat[l * Hh:(l + 1) * Hh] = fl.cpu().numpy()
            del q, k
        X[si] = feat
        if args.check:
            v = X[si]
            print(f"--- i={si} span=[{lo},{hi}) len={hi-lo} | flatness range [{v.min():.4f}, {v.max():.4f}] mean {v.mean():.4f}")
        elif (si + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {si+1}/{N} {int(el)}s ({el/(si+1):.2f}s/ex)", flush=True)
    for h in handles:
        h.remove()
    if args.check:
        return
    np.savez(OUT_NPZ, X=X, y=y0, i=i0, truncated=trunc0, parse_fail=pfail0, spans=spans0)
    print("saved", OUT_NPZ)


if __name__ == "__main__":
    main()
