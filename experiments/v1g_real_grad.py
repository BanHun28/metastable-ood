"""V1g — re-test C2 with the REAL gradient-based head importance (HIS), not the forward proxy.

HIS_h = | token-averaged <dL/dA_h, A_h> |   (L = LM cross-entropy; needs backprop).
Question: does Delta stay independent of entropy + REAL grad importance?
  R2(Delta ~ entropy + HIS_real) still ~0.5 -> C2 holds with the proper control.
  jumps toward 1 -> Delta was a proxy for gradient importance -> C2 collapses.

    uv run python experiments/v1g_real_grad.py --model EleutherAI/pythia-160m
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


def run(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", dtype=torch.float32).eval()
    handles, store, (H, kvH, hd, hidden, kinds, nL) = _key_hooks(model)
    rows = []
    try:
        for text in SAMPLE_TEXTS:
            store.clear()
            enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
            out = model(**enc, labels=enc["input_ids"], output_attentions=True)
            for a in out.attentions:
                a.retain_grad()
            model.zero_grad(set_to_none=True)
            out.loss.backward()
            for L, attn in enumerate(out.attentions):
                A = attn[0].detach().numpy()              # (H, N, N)
                gA = attn.grad[0].numpy()                 # (H, N, N)
                keys = _split_keys(store[L], kinds.get(L), H, kvH, hd, hidden)
                Hh, N, _ = A.shape
                for h in range(Hh):
                    kh = keys[:, h, :]
                    ke, r2, gp, d2, inner = [], [], [], [], []
                    for i in range(N):
                        if i + 1 < 3:
                            continue
                        w = A[h, i, :i + 1]; s = w.sum()
                        if s <= 0:
                            continue
                        w = w / s
                        ke.append(k_eff(w)); r2.append(renyi2_entropy(w)); gp.append(grad_proxy(w))
                        d2.append(cluster_separation(w, kh[:i + 1]))
                        inner.append(float((gA[h, i, :] * A[h, i, :]).sum()))   # signed, full row
                    if ke:
                        rows.append({"layer": L, "head": h,
                                     "k_eff": np.mean(ke), "renyi2": np.mean(r2),
                                     "grad_proxy": np.mean(gp), "delta": np.mean(d2),
                                     "his_real": abs(float(np.mean(inner)))})    # token-avg then |.|
    finally:
        for hnd in handles:
            hnd.remove()
    return pd.DataFrame(rows)


def r2(df, controls, target="delta"):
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
    df.to_parquet(RESULTS / f"v1g_{short}.parquet")
    head = df.groupby(["layer", "head"]).mean(numeric_only=True).reset_index()

    print(f"== {short}: C2 re-test with REAL grad importance ({len(head)} heads) ==\n")
    print("correlations with delta (per-head):")
    for c in ["renyi2", "grad_proxy", "his_real", "k_eff"]:
        print(f"  corr(delta, {c:10s}) = {head['delta'].corr(head[c]):+.3f}")
    print(f"\n  corr(his_real, grad_proxy) = {head['his_real'].corr(head['grad_proxy']):+.3f}  (are the two grads even similar?)")
    print(f"  corr(his_real, renyi2)     = {head['his_real'].corr(head['renyi2']):+.3f}")

    print("\nR^2( delta ~ controls )  [low => delta NOT reducible => C2 holds]")
    print(f"  entropy + grad_proxy (OLD, fake) = {r2(head, ['renyi2','grad_proxy']):.3f}")
    print(f"  entropy + his_real   (NEW, real) = {r2(head, ['renyi2','his_real']):.3f}")
    print(f"  entropy + his_real + grad_proxy  = {r2(head, ['renyi2','his_real','grad_proxy']):.3f}")
    print(f"  entropy alone                    = {r2(head, ['renyi2']):.3f}")


if __name__ == "__main__":
    main()
