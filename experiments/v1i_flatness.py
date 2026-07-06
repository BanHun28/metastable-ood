"""V1i — measure per-head BASIN FLATNESS (energy curvature under perturbation), then ask:
is flatness just entropy, or an independent axis? (the metastable 'flat plateau' face)

Hopfield energy of a query x over a head's keys K:  E(x) = -(1/b) logsumexp(b*Kx) + 0.5||x||^2.
Sharpness (curvature) = avg over small random d of [E(x+d)+E(x-d)-2E(x)] / |d|^2.
Flat basin (metastable, robust) = LOW sharpness. Sharp (single/outlier) = HIGH sharpness.

    uv run python experiments/v1i_flatness.py --model EleutherAI/pythia-160m
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood import k_eff, renyi2_entropy, grad_proxy, cluster_separation  # noqa: E402
from regime_ood.utils import RESULTS                                          # noqa: E402
warnings.filterwarnings("ignore")


def _qk_hooks(model):
    cfg = model.config
    H = cfg.num_attention_heads
    kvH = getattr(cfg, "num_key_value_heads", H) or H
    hd = cfg.hidden_size // H
    store, handles = {}, []
    mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Attention")]

    def mk(idx, which):
        def hook(mod, inp, out):
            store[(idx, which)] = out.detach()
        return hook
    for idx, (_, m) in enumerate(mods):
        if hasattr(m, "query_key_value"):
            handles.append(m.query_key_value.register_forward_hook(mk(idx, "qkv")))
        else:
            if hasattr(m, "q_proj"):
                handles.append(m.q_proj.register_forward_hook(mk(idx, "q")))
            if hasattr(m, "k_proj"):
                handles.append(m.k_proj.register_forward_hook(mk(idx, "k")))
    return handles, store, (H, kvH, hd, len(mods))


def _qk(store, idx, H, kvH, hd):
    """Return per-head (q, k) arrays shape (N, H, hd)."""
    if (idx, "qkv") in store:
        o = store[(idx, "qkv")][0].cpu().numpy()
        N = o.shape[0]; o = o.reshape(N, H, 3 * hd)
        return o[:, :, :hd], o[:, :, hd:2 * hd]
    q = store[(idx, "q")][0].cpu().numpy(); k = store[(idx, "k")][0].cpu().numpy()
    N = q.shape[0]
    q = q.reshape(N, H, hd)
    k = k.reshape(N, kvH, hd)
    if kvH != H:
        k = np.repeat(k, H // kvH, axis=1)
    return q, k


def _energy(x, K, beta):
    return -(1.0 / beta) * logsumexp(beta * (K @ x)) + 0.5 * float(x @ x)


def _sharpness(q, K, beta, rng, m=8, rel=0.02):
    base = _energy(q, K, beta)
    eps = rel * (np.linalg.norm(q) + 1e-9)
    s = 0.0
    for _ in range(m):
        d = rng.standard_normal(q.shape); d *= eps / (np.linalg.norm(d) + 1e-12)
        s += (_energy(q + d, K, beta) + _energy(q - d, K, beta) - 2 * base) / (eps * eps)
    return s / m


def run(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from regime_ood.data_text import SAMPLE_TEXTS
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", dtype=torch.float32).eval()
    handles, store, (H, kvH, hd, nL) = _qk_hooks(model)
    beta = 1.0 / np.sqrt(hd)
    rng = np.random.default_rng(0)
    rows = []
    try:
        for s_idx, text in enumerate(SAMPLE_TEXTS):
            store.clear()
            enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
            with torch.no_grad():
                out = model(**enc, output_attentions=True)
            for L, attn in enumerate(out.attentions):
                A = attn[0].cpu().numpy()
                q_lh, k_lh = _qk(store, L, H, kvH, hd)
                Hh, N, _ = A.shape
                for h in range(Hh):
                    qh, kh = q_lh[:, h, :], k_lh[:, h, :]
                    ke, r2, gp, d2, sh = [], [], [], [], []
                    for i in range(N):
                        if i + 1 < 3:
                            continue
                        w = A[h, i, :i + 1]; w = w / w.sum()
                        ke.append(k_eff(w)); r2.append(renyi2_entropy(w)); gp.append(grad_proxy(w))
                        d2.append(cluster_separation(w, kh[:i + 1]))
                        sh.append(_sharpness(qh[i], kh[:i + 1], beta, rng))
                    if ke:
                        rows.append({"sample": s_idx, "layer": L, "head": h, "k_eff": np.mean(ke),
                                     "renyi2": np.mean(r2), "grad_norm": np.mean(gp),
                                     "delta": np.mean(d2), "sharpness": np.mean(sh)})
    finally:
        for hnd in handles:
            hnd.remove()
    return pd.DataFrame(rows)


def r2(df, controls, target):
    from sklearn.linear_model import LinearRegression
    X = df[list(controls)].to_numpy(float); y = df[target].to_numpy(float)
    p = LinearRegression().fit(X, y).predict(X)
    return 1 - np.sum((y - p) ** 2) / (np.sum((y - y.mean()) ** 2) or 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    args = ap.parse_args()
    df = run(args.model)
    short = args.model.split("/")[-1]
    head = df.groupby(["layer", "head"]).mean(numeric_only=True).reset_index()
    df.to_parquet(RESULTS / f"v1i_{short}.parquet")

    # signal-vs-noise: split-half reliability across texts (is flatness reproducible?)
    df["hid"] = df["layer"] * 1000 + df["head"]
    rng2 = np.random.default_rng(0)
    def splithalf(col, n=200):
        piv = df.pivot_table(index="hid", columns="sample", values=col)
        cols = list(piv.columns); rs = []
        for _ in range(n):
            rng2.shuffle(cols)
            a, b = cols[:len(cols) // 2], cols[len(cols) // 2:]
            ma, mb = piv[a].mean(1), piv[b].mean(1)
            mk = ma.notna() & mb.notna()
            rs.append(np.corrcoef(ma[mk], mb[mk])[0, 1])
        r = float(np.mean(rs)); return r, 2 * r / (1 + r)
    print(f"== {short}: reliability (signal vs noise) ==")
    for c in ["renyi2", "delta", "sharpness"]:
        r, sb = splithalf(c)
        tag = "SIGNAL" if sb > 0.6 else ("weak" if sb > 0.3 else "NOISE-like")
        print(f"  {c:10s} split-half r={r:+.3f}  SB_full={sb:+.3f}  {tag}")
    print()
    print(f"== {short}: is FLATNESS (sharpness) just entropy? ({len(head)} heads) ==\n")
    print("correlations:")
    for c in ["renyi2", "k_eff", "delta", "grad_norm"]:
        print(f"  corr(sharpness, {c:9s}) = {head['sharpness'].corr(head[c]):+.3f}")
    print("\nR^2(sharpness ~ controls)  [high vs entropy => flatness IS entropy]")
    print(f"  entropy alone        = {r2(head, ['renyi2'], 'sharpness'):.3f}")
    print(f"  entropy + delta      = {r2(head, ['renyi2','delta'], 'sharpness'):.3f}")
    print(f"  delta alone          = {r2(head, ['delta'], 'sharpness'):.3f}")
    print(f"\nsharpness: mean={head['sharpness'].mean():.3f} std={head['sharpness'].std():.3f} "
          f"min={head['sharpness'].min():.3f} max={head['sharpness'].max():.3f}")


if __name__ == "__main__":
    main()
