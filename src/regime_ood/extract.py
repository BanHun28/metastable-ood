"""V1/V2 measurement on real HuggingFace models. Needs the `models` extra (torch+transformers).

Key improvement over the proxy version:
  Delta is computed on REAL per-head key vectors (pre-rotary, position-invariant content keys),
  captured via forward hooks on the key projection. Metrics are aggregated over ALL query
  positions per head (the regime *distribution*, not a single last-token point).

Supported key projections: GPTNeoX (fused query_key_value), GPT2 (c_attn), Llama/Mistral/Qwen
(k_proj, incl. GQA). Other archs fall back to hidden-state proxy with a warning.
torch/transformers import lazily so the rest of the package imports without them.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

from .metrics import k_eff, renyi2_entropy, grad_proxy, cluster_separation, count_k


def _key_hooks(model):
    """Register forward hooks capturing per-head key tensors. Returns (handles, store, meta)."""
    cfg = model.config
    H = cfg.num_attention_heads
    kvH = getattr(cfg, "num_key_value_heads", H) or H
    hd = getattr(cfg, "head_dim", None) or (cfg.hidden_size // H)
    store, handles, kinds = {}, [], {}
    mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Attention")]

    def mk(idx):
        def hook(mod, inp, out):
            store[idx] = out.detach()
        return hook

    for idx, (_, mod) in enumerate(mods):
        proj = None
        for attr in ("query_key_value", "c_attn", "k_proj"):
            if hasattr(mod, attr):
                proj, kinds[idx] = getattr(mod, attr), attr
                break
        if proj is None:
            kinds[idx] = None
            continue
        handles.append(proj.register_forward_hook(mk(idx)))
    return handles, store, (H, kvH, hd, cfg.hidden_size, kinds, len(mods))


def _split_keys(out, kind, H, kvH, hd, hidden):
    """Reconstruct per-head keys (N, H, hd) from a captured projection output (1, N, F)."""
    o = out[0]
    N = o.shape[0]
    if kind == "query_key_value":
        k = o.view(N, H, 3 * hd)[:, :, hd:2 * hd]
    elif kind == "c_attn":
        k = o[:, hidden:2 * hidden].reshape(N, H, hd)
    elif kind == "k_proj":
        k = o.view(N, kvH, hd)
        if kvH != H:
            k = k.repeat_interleave(H // kvH, dim=1)
    else:
        return None
    return k.float().cpu().numpy()


def measure_attention(model_name, texts, device="cpu", max_len=64, min_keys=3):
    """Per-(sample, layer, head) metrics DataFrame, aggregated over query positions.

    Delta uses real per-head keys when the arch is supported, else hidden-state proxy.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", dtype=torch.float32
    ).to(device).eval()
    handles, store, (H, kvH, hd, hidden, kinds, n_layers) = _key_hooks(model)
    used_proxy = False
    rows = []
    try:
        for s_idx, text in enumerate(texts):
            store.clear()
            enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
            with torch.no_grad():
                out = model(**enc, output_attentions=True, output_hidden_states=True)
            attns, hiddens = out.attentions, out.hidden_states
            for L, attn in enumerate(attns):
                A = attn[0].cpu().numpy()                       # (H, N, N)
                kind = kinds.get(L)
                keys_lh = _split_keys(store[L], kind, H, kvH, hd, hidden) if L in store else None
                if keys_lh is None:
                    keys_lh = np.repeat(hiddens[L][0].cpu().numpy()[:, None, :], H, axis=1)
                    used_proxy = True
                Hh, N, _ = A.shape
                for h in range(Hh):
                    kh = keys_lh[:, h, :]                       # (N, hd) real per-head keys
                    ks, r2s, gps, deltas = [], [], [], []
                    for i in range(N):
                        if i + 1 < min_keys:
                            continue
                        w = A[h, i, :i + 1]
                        s = w.sum()
                        if s <= 0 or not np.isfinite(s):
                            continue
                        w = w / s
                        ks.append(k_eff(w)); r2s.append(renyi2_entropy(w))
                        gps.append(grad_proxy(w))
                        deltas.append(cluster_separation(w, kh[:i + 1]))
                    if not ks:
                        continue
                    rows.append({
                        "sample": s_idx, "layer": L, "head": h, "n": N,
                        "k_eff": float(np.mean(ks)), "renyi2": float(np.mean(r2s)),
                        "grad_proxy": float(np.mean(gps)), "delta": float(np.mean(deltas)),
                        "count_k": int(np.round(np.mean([count_k(A[h, -1, :])]))),
                    })
    finally:
        for hd_ in handles:
            hd_.remove()
    if used_proxy:
        warnings.warn("some layers used hidden-state key proxy (unsupported arch)")
    return pd.DataFrame(rows)
