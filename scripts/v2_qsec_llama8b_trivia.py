"""Appendix R Stage 3 — Llama-3.1-8B trivia features: per-head entropy + analytic flatness
(combined, ONE forward per example; structure follows v2_qsec_flatness_hotpot_qonly.py).

Pre-checks (recorded in Appendix R / report):
  (a) label column = "em" (same as the Qwen3 pipelines: trivia alias-EM from the label jsonl)
  (b) GQA map = torch.repeat_interleave(k, n_rep, dim=1), n_rep = H//kvH (Llama: 32/8 -> 4)
  (c) key source = PRE-RoPE RAW keys (k_proj output reshaped) — Llama has no QK-Norm;
      A1 adaptation recorded in Appendix R ("Stage 3 적응 사항")

Features (definitions frozen): user-turn-token rows, per-head 2-Renyi entropy from model
attention (float32, row renorm atol=1e-2) + analytic flatness 1-(beta/d)*tr(weighted key cov),
beta=1/sqrt(head_dim), d=head_dim. Dims: 32L x 32H = 1024 each.

  uv run python scripts/v2_qsec_llama8b_trivia.py --check    # 5 examples: bounds/shape/value sanity
  uv run python scripts/v2_qsec_llama8b_trivia.py            # full 600
"""
import sys, json, time, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_regate_trivia_llama8b import SYSTEM  # F1: single source of truth (main() is __name__-guarded)

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 0
N = 600
JSONL = RES / "v2_regate_trivia_llama8b_n600.jsonl"
OUT = RES / "v2_qsec_llama8b_trivia.npz"
SUMM = RES / "v2_qsec_llama8b_trivia_summary.json"


def build_prompt(tok, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Question: " + question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def user_span(tok, prompt, content):
    cstart = prompt.rindex(content)
    cend = cstart + len(content)
    enc = tok(prompt, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    idxs = [t for t, (a, b) in enumerate(offs) if a < cend and b > cstart and b > a]
    return idxs[0], idxs[-1] + 1, enc["input_ids"]


def flatness_layer(q, k, lo, hi, beta, n_rep):
    """Identical math to v2_qsec_flatness_trivia.py:flatness_layer (Qwen3 pipeline)."""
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


def load_labels(jsonl_path):
    rows = {}
    for l in open(jsonl_path):
        r = json.loads(l)
        rows[r["i"]] = r
    assert len(rows) == N, "label jsonl must have exactly N rows"
    return rows


def run(dataset_loader, build_prompt_fn, content_fn, jsonl_path, out_npz, out_summ,
        check_only=False, check_prompt_tokens=False):
    tok = AutoTokenizer.from_pretrained(MODEL)
    labels = load_labels(jsonl_path)
    ds = dataset_loader()
    for si in range(N):
        assert ds[si]["question"] == labels[si]["question"], "row mismatch at i=" + str(si)
    print("label join: 600/600 question match", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager",
                                                 dtype=torch.bfloat16).to("mps").eval()
    cfg = model.config
    Hh, L = cfg.num_attention_heads, cfg.num_hidden_layers
    kvH = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // Hh)
    beta = 1.0 / np.sqrt(hd)
    n_rep = Hh // kvH
    D = L * Hh
    print(f"model dtype: {model.dtype}  L={L} H={Hh} kv={kvH} hd={hd} -> D={D}", flush=True)

    store = {}
    handles = []
    li = 0
    for name, m in model.named_modules():
        if type(m).__name__.endswith("Attention"):
            # pre-RoPE RAW q/k: projection outputs, reshaped below (Llama has no QK-Norm)
            handles.append(m.q_proj.register_forward_hook(
                (lambda i_: lambda mod, inp, out: store.__setitem__((i_, "q"), out.detach()))(li)))
            handles.append(m.k_proj.register_forward_hook(
                (lambda i_: lambda mod, inp, out: store.__setitem__((i_, "k"), out.detach()))(li)))
            li += 1
    assert li == L, f"hooked {li} layers, expected {L}"

    nrun = 5 if check_only else N
    XE = np.zeros((N, D))
    XF = np.zeros((N, D))
    spans = np.zeros((N, 2), dtype=np.int64)
    t0 = time.time()
    for si in range(nrun):
        x = ds[si]
        store.clear()
        prompt = build_prompt_fn(tok, x)
        lo, hi, ids = user_span(tok, prompt, content_fn(x))
        assert 0 < lo < hi <= len(ids), "bad span"
        if check_prompt_tokens:  # F2: cross-check vs the Stage 2 label run's tokenization
            assert len(ids) == labels[si]["prompt_tokens"], f"token count mismatch at i={si}"
        spans[si] = (lo, hi)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        featE = np.empty(D)
        featF = np.empty(D)
        for l in range(L):
            q = store[(l, "q")][0].float().reshape(-1, Hh, hd)    # (T,32,128) pre-RoPE raw
            k = store[(l, "k")][0].float().reshape(-1, kvH, hd)   # (T,8,128)
            featF[l * Hh:(l + 1) * Hh] = flatness_layer(q, k, lo, hi, beta, n_rep).cpu().numpy()
            A = out.attentions[l][0].float().cpu().numpy()
            rows = A[:, lo:hi, :]
            rs = rows.sum(-1)
            assert np.allclose(rs, 1.0, atol=1e-2), f"row not normalized at layer {l}"
            rows = rows / rs[..., None]
            H2 = -np.log(np.clip((rows ** 2).sum(-1), 1e-12, None))
            featE[l * Hh:(l + 1) * Hh] = H2.mean(-1)
            del A, rows, q, k
        XE[si] = featE
        XF[si] = featF
        del out
        store.clear()
        torch.mps.empty_cache()  # return freed MPS blocks to the OS — without this the cache
        # pool accumulates across varying-T examples (observed: 53GB footprint on 8B hotpot)
        if check_only:
            T = len(ids)
            print(f"--- i={si} span=[{lo},{hi}) len={hi-lo} T={T}")
            print(f"    entropy range [{featE.min():.3f},{featE.max():.3f}] (limit log(T)={np.log(T):.2f})"
                  f"  flatness range [{featF.min():.3f},{featF.max():.3f}] mean {featF.mean():.3f}")
        elif (si + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {si+1}/{N} {int(el)}s ({el/(si+1):.2f}s/ex)", flush=True)
    for h in handles:
        h.remove()
    if check_only:
        return
    y = np.array([int(labels[si]["em"]) for si in range(N)], dtype=int)
    trunc = np.array([bool(labels[si]["truncated"]) for si in range(N)])
    pfail = np.array([bool(labels[si]["parse_fail"]) for si in range(N)])
    ii = np.arange(N)
    np.savez(out_npz, Xe=XE, Xf=XF, y=y, i=ii, truncated=trunc, parse_fail=pfail, spans=spans)
    summary = {"model": MODEL, "n": N, "dims_each": D, "label_column": "em",
               "label_source": str(jsonl_path), "label_mean": float(y.mean()),
               "key_source": "pre-RoPE raw (k_proj output; Llama has no QK-Norm — A1 adaptation)",
               "gqa": f"repeat_interleave n_rep={n_rep}",
               "span_tokens": {"mean": float((spans[:, 1] - spans[:, 0]).mean())},
               "entropy_range": [float(XE.min()), float(XE.max())],
               "flatness_range": [float(XF.min()), float(XF.max())]}
    json.dump(summary, open(out_summ, "w"), indent=1)
    print("saved", out_npz)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    def loader():
        full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        idx = np.random.default_rng(SEED).choice(len(full), size=N, replace=False)
        return full.select(idx)

    run(loader,
        lambda tok, x: build_prompt(tok, x["question"]),
        lambda x: "Question: " + x["question"],
        JSONL, OUT, SUMM, check_only=args.check)


if __name__ == "__main__":
    main()
