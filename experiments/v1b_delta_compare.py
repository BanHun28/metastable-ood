"""V1b — decide the Delta definition. Compare D1/D2/D3 on the SAME heads + on synthetic V0.

D1 proxy-cos    : cluster_separation(hidden_states, normalize=True)
D2 content-cos  : cluster_separation(real per-head keys, normalize=True)   [current]
D3 content-raw  : cluster_separation(real per-head keys, normalize=False)  [magnitude-aware]

Decision: pick the Delta that is (i) independent of entropy+grad on real models (low R^2),
(ii) structured (non-degenerate), (iii) still separates the 3 KNOWN regimes on synthetic V0.

    uv run python experiments/v1b_delta_compare.py --model EleutherAI/pythia-160m
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood import (make_regime, hopfield_step, k_eff, renyi2_entropy,  # noqa: E402
                        grad_proxy, cluster_separation)
from regime_ood.utils import RESULTS  # noqa: E402

warnings.filterwarnings("ignore")


def synthetic_check(betas=(0.5, 1.0, 2.0, 4.0), seeds=range(8)):
    """Mean Delta per known regime for cos vs raw. Want single>metastable>averaging, separated."""
    rows = []
    for kind in ("single", "metastable", "averaging"):
        for seed in seeds:
            keys, q, _ = make_regime(kind, seed=seed)
            for beta in betas:
                w = hopfield_step(q, keys, beta)
                rows.append({"intended": kind,
                             "cos": cluster_separation(w, keys, normalize=True),
                             "raw": cluster_separation(w, keys, normalize=False)})
    df = pd.DataFrame(rows)
    print("== synthetic V0: mean Delta by known regime ==")
    print(df.groupby("intended")[["cos", "raw"]].mean().round(3).to_string())
    for col in ("cos", "raw"):
        m = df.groupby("intended")[col].mean()
        ordered = m["single"] > m["metastable"] > m["averaging"]
        print(f"  {col}: single>meta>avg ordering = {ordered}")
    print()


def real_compare(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from regime_ood.extract import _key_hooks, _split_keys
    from regime_ood.data_text import SAMPLE_TEXTS

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", dtype=torch.float32).eval()
    handles, store, (H, kvH, hd, hidden, kinds, nL) = _key_hooks(model)
    rows = []
    try:
        for text in SAMPLE_TEXTS:
            store.clear()
            enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
            with torch.no_grad():
                out = model(**enc, output_attentions=True, output_hidden_states=True)
            for L, attn in enumerate(out.attentions):
                A = attn[0].numpy()
                keys = _split_keys(store[L], kinds.get(L), H, kvH, hd, hidden)
                hidn = out.hidden_states[L][0].numpy()
                Hh, N, _ = A.shape
                for h in range(Hh):
                    kh = keys[:, h, :]
                    d1, d2, d3, ke, r2, gp = [], [], [], [], [], []
                    for i in range(N):
                        if i + 1 < 3:
                            continue
                        w = A[h, i, :i + 1]; w = w / w.sum()
                        d1.append(cluster_separation(w, hidn[:i + 1], normalize=True))
                        d2.append(cluster_separation(w, kh[:i + 1], normalize=True))
                        d3.append(cluster_separation(w, kh[:i + 1], normalize=False))
                        ke.append(k_eff(w)); r2.append(renyi2_entropy(w)); gp.append(grad_proxy(w))
                    if ke:
                        rows.append({"layer": L, "head": h, "k_eff": np.mean(ke),
                                     "renyi2": np.mean(r2), "grad_norm": np.mean(gp),
                                     "D1_proxy_cos": np.mean(d1), "D2_content_cos": np.mean(d2),
                                     "D3_content_raw": np.mean(d3)})
    finally:
        for hnd in handles:
            hnd.remove()
    return pd.DataFrame(rows)


def r2_of(df, target):
    from sklearn.linear_model import LinearRegression
    X = df[["renyi2", "grad_norm"]].to_numpy(float); y = df[target].to_numpy(float)
    p = LinearRegression().fit(X, y).predict(X)
    ss = np.sum((y - p) ** 2); tot = np.sum((y - y.mean()) ** 2) or 1e-12
    return 1 - ss / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    args = ap.parse_args()
    synthetic_check()
    df = real_compare(args.model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RESULTS / "v1b_delta_compare.parquet")
    print(f"== real model ({args.model}), {len(df)} head-rows ==")
    print(f"{'Delta def':16s} {'R2~ent+grad':>12s} {'std':>8s} {'corr(k_eff)':>12s}")
    for col in ["D1_proxy_cos", "D2_content_cos", "D3_content_raw"]:
        r2 = r2_of(df, col)
        corr = np.corrcoef(df[col], df["k_eff"])[0, 1]
        print(f"{col:16s} {r2:12.3f} {df[col].std():8.3f} {corr:12.3f}")
    print("\npairwise correlation among Delta definitions:")
    print(df[["D1_proxy_cos", "D2_content_cos", "D3_content_raw"]].corr().round(2).to_string())
    print("\nlower R2 = more independent of scalars (better axis-2). Want structured + synthetic-valid.")


if __name__ == "__main__":
    main()
