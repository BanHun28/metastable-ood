"""V1e — does Delta live in the RoPE-AFTER key space? Compare D2 (pre-rotary) vs D4 (post-rotary).

D4 captures the EXACT post-rotary keys the model uses, by wrapping apply_rotary_pos_emb
(no convention guessing). Decisive test of (a) measurement-location vs (b) real-absence.

    uv run python experiments/v1e_rope_delta.py --model EleutherAI/pythia-160m
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood import k_eff, renyi2_entropy, grad_proxy, cluster_separation  # noqa: E402
from regime_ood.extract import _key_hooks, _split_keys                        # noqa: E402
from regime_ood.data_text import SAMPLE_TEXTS                                 # noqa: E402
from regime_ood.utils import RESULTS                                          # noqa: E402
warnings.filterwarnings("ignore")


def r2(df, col):
    from sklearn.linear_model import LinearRegression
    X = df[["renyi2", "grad_norm"]].to_numpy(float); y = df[col].to_numpy(float)
    p = LinearRegression().fit(X, y).predict(X)
    return 1 - np.sum((y - p) ** 2) / (np.sum((y - y.mean()) ** 2) or 1e-12)


def run(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.gpt_neox.modeling_gpt_neox as gneox

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", dtype=torch.float32).eval()
    handles, store, (H, kvH, hd, hidden, kinds, nL) = _key_hooks(model)

    post = []
    orig = gneox.apply_rotary_pos_emb
    def patched(q, k, cos, sin, unsqueeze_dim=1):
        qr, kr = orig(q, k, cos, sin, unsqueeze_dim)
        post.append(kr.detach())          # (B, H, N, hd)
        return qr, kr
    gneox.apply_rotary_pos_emb = patched

    rows = []
    try:
        for text in SAMPLE_TEXTS:
            store.clear(); post.clear()
            enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
            with torch.no_grad():
                out = model(**enc, output_attentions=True)
            for L, attn in enumerate(out.attentions):
                A = attn[0].numpy()                                  # (H, N, N)
                pre = _split_keys(store[L], kinds.get(L), H, kvH, hd, hidden)   # (N, H, hd)
                aft = post[L][0].permute(1, 0, 2).cpu().numpy()      # (N, H, hd)
                Hh, N, _ = A.shape
                for h in range(Hh):
                    kpre, kaft = pre[:, h, :], aft[:, h, :]
                    ke, r2e, gp, d2, d4 = [], [], [], [], []
                    for i in range(N):
                        if i + 1 < 3:
                            continue
                        w = A[h, i, :i + 1]; w = w / w.sum()
                        ke.append(k_eff(w)); r2e.append(renyi2_entropy(w)); gp.append(grad_proxy(w))
                        d2.append(cluster_separation(w, kpre[:i + 1], normalize=True))
                        d4.append(cluster_separation(w, kaft[:i + 1], normalize=True))
                    if ke:
                        rows.append({"layer": L, "head": h, "k_eff": np.mean(ke),
                                     "renyi2": np.mean(r2e), "grad_norm": np.mean(gp),
                                     "D2_pre": np.mean(d2), "D4_post": np.mean(d4)})
    finally:
        gneox.apply_rotary_pos_emb = orig
        for hnd in handles:
            hnd.remove()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    args = ap.parse_args()
    df = run(args.model)
    short = args.model.split("/")[-1]
    df.to_parquet(RESULTS / f"v1e_{short}.parquet")
    print(f"== {short}: D2 (RoPE-pre) vs D4 (RoPE-post), {len(df)} head-rows ==")
    print(f"{'delta':10s} {'mean':>8s} {'std':>8s} {'min':>8s} {'max':>8s} {'R2~ent+grad':>12s}")
    for c in ["D2_pre", "D4_post"]:
        s = df[c]
        print(f"{c:10s} {s.mean():8.3f} {s.std():8.3f} {s.min():8.3f} {s.max():8.3f} {r2(df,c):12.3f}")
    print(f"\ncorr(D2,D4)={df['D2_pre'].corr(df['D4_post']):.2f}")
    print("WANT for D4: wider spread (escape ~0) AND low R2 (stays independent).")


if __name__ == "__main__":
    main()
