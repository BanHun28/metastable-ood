"""C3b: hotpot QUESTION-TOKEN-ONLY re-aggregation (dilution check, docs/c3_preregistration.md C3b).

Clone of v2_qsec_flatness_hotpot.py with ONE change: rows averaged over the "Question: {q}"
token span only (Context tokens excluded). Same prompt, same model, same hooks
(post-QK-Norm pre-RoPE, Amendment 1), same formula/beta/d. In the SAME forward pass we also
re-aggregate ENTROPY (from model attention, output_attentions, identical math to
v2_qsec_entropy_hotpot.py) over the question span — reference metric per C3b prereg.

Span note: question content = "Question: " + q (trailing "\n" excluded if it tokenizes as a
separate token; --check prints decoded spans for boundary verification).

  uv run python scripts/v2_qsec_flatness_hotpot_qonly.py --check   # first 3: spans + decode
  uv run python scripts/v2_qsec_flatness_hotpot_qonly.py           # full 600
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
OUT_FLAT = RES / "v2_qsec_flatness_hotpot_qonly.npz"
OUT_ENT = RES / "v2_qsec_entropy_hotpot_qonly.npz"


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


def span_of(tok, prompt, content):
    cstart = prompt.rindex(content)
    cend = cstart + len(content)
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    idxs = [t for t, (a, b) in enumerate(offs) if a < cend and b > cstart and b > a]
    return idxs[0], idxs[-1] + 1, enc["input_ids"]


def flatness_layer(q, k, lo, hi, beta, n_rep):
    """Identical to v2_qsec_flatness_hotpot.py:flatness_layer (rows [lo,hi) only)."""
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
    spans_full, y0, i0 = ent["spans"], ent["y"], ent["i"]
    trunc0, pfail0 = ent["truncated"], ent["parse_fail"]

    tok = AutoTokenizer.from_pretrained(MODEL)
    full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(full), size=N, replace=False)
    ds = full.select(idx)

    if args.check:
        for si in range(3):
            x = ds[si]
            prompt = build_prompt(tok, x)
            flo, fhi, ids = span_of(tok, prompt, build_user(x))
            qlo, qhi, _ = span_of(tok, prompt, "Question: " + x["question"])
            assert (flo, fhi) == (int(spans_full[si][0]), int(spans_full[si][1])), "full-span mismatch"
            assert flo <= qlo and qhi <= fhi, "question span outside user span"
            print(f"--- i={si}")
            print(f"  full user span=[{flo},{fhi}) len={fhi-flo}  |  question-only span=[{qlo},{qhi}) len={qhi-qlo}")
            print(f"  q_span_decoded={tok.decode(ids[qlo:qhi])!r}")
        return

    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager",
                                                 dtype=torch.bfloat16).to("mps").eval()
    cfg = model.config
    Hh, L = cfg.num_attention_heads, cfg.num_hidden_layers
    kvH = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // Hh)
    beta = 1.0 / np.sqrt(hd)
    n_rep = Hh // kvH
    D = L * Hh
    print(f"model dtype: {model.dtype}  H={Hh} kv={kvH} hd={hd}", flush=True)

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

    XF = np.zeros((N, D), dtype=np.float64)
    XE = np.zeros((N, D), dtype=np.float64)
    qspans = np.zeros((N, 2), dtype=np.int64)
    t0 = time.time()
    for si in range(N):
        x = ds[si]
        store.clear()
        prompt = build_prompt(tok, x)
        flo, fhi, ids = span_of(tok, prompt, build_user(x))
        qlo, qhi, _ = span_of(tok, prompt, "Question: " + x["question"])
        assert (flo, fhi) == (int(spans_full[si][0]), int(spans_full[si][1]))
        assert flo <= qlo and qhi <= fhi
        qspans[si] = (qlo, qhi)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        featF = np.empty(D)
        featE = np.empty(D)
        for l in range(L):
            # flatness: analytic from post-QK-Norm pre-RoPE hooks, question rows only
            q = store[(l, "q")][0].float()
            k = store[(l, "k")][0].float()
            featF[l * Hh:(l + 1) * Hh] = flatness_layer(q, k, qlo, qhi, beta, n_rep).cpu().numpy()
            # entropy: model attention rows (identical math to v2_qsec_entropy_hotpot.py)
            A = out.attentions[l][0].float().cpu().numpy()
            rows = A[:, qlo:qhi, :]
            rs = rows.sum(-1)
            assert np.allclose(rs, 1.0, atol=1e-2), f"row not normalized at layer {l}"
            rows = rows / rs[..., None]
            H2 = -np.log(np.clip((rows ** 2).sum(-1), 1e-12, None))
            featE[l * Hh:(l + 1) * Hh] = H2.mean(-1)
            del A, rows, q, k
        XF[si] = featF
        XE[si] = featE
        del out
        if (si + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {si+1}/{N} {int(el)}s ({el/(si+1):.2f}s/ex)", flush=True)
    for h in handles:
        h.remove()
    np.savez(OUT_FLAT, X=XF, y=y0, i=i0, truncated=trunc0, parse_fail=pfail0,
             spans_fulluser=spans_full, qspans=qspans)
    np.savez(OUT_ENT, X=XE, y=y0, i=i0, truncated=trunc0, parse_fail=pfail0,
             spans_fulluser=spans_full, qspans=qspans)
    print("saved", OUT_FLAT)
    print("saved", OUT_ENT)


if __name__ == "__main__":
    main()
