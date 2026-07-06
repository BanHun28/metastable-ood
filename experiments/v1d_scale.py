"""V1d — scale check. Does the depth structure (mid=metastable, upper=single) hold across sizes?

For each model: measure D2 per head, calibrate regime via GMM+BIC on (k_eff, delta),
report regime fraction by relative depth third (early/mid/late).

    uv run python experiments/v1d_scale.py
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood.extract import measure_attention   # noqa: E402
from regime_ood.data_text import SAMPLE_TEXTS       # noqa: E402
from regime_ood.utils import RESULTS                # noqa: E402
warnings.filterwarnings("ignore")

MODELS = ["EleutherAI/pythia-160m", "EleutherAI/pythia-410m", "EleutherAI/pythia-1b"]


def calibrate(head):
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    X = head[["k_eff", "delta"]].to_numpy(float)
    Xs = StandardScaler().fit_transform(X)
    bics = {k: GaussianMixture(k, random_state=0, n_init=5).fit(Xs).bic(Xs) for k in range(1, 5)}
    best = min(bics, key=bics.get)
    gm = GaussianMixture(best, random_state=0, n_init=5).fit(Xs)
    head = head.copy()
    head["cluster"] = gm.predict(Xs)
    cents = head.groupby("cluster")[["k_eff", "delta"]].mean()
    d_med = head.delta.median()
    name = {}
    for cl, r in cents.iterrows():
        name[cl] = "averaging" if r.delta < d_med else ("single" if r.k_eff <= 1.5 else "metastable")
    head["regime"] = head["cluster"].map(name)
    return head, best


def main():
    summary = []
    for m in MODELS:
        try:
            df = measure_attention(m, SAMPLE_TEXTS)
        except Exception as e:
            print(f"[skip] {m}: {e}\n")
            continue
        head = df.groupby(["layer", "head"]).agg(
            k_eff=("k_eff", "mean"), delta=("delta", "mean")).reset_index()
        nL = int(head.layer.max()) + 1
        head["third"] = pd.cut(head.layer, bins=[-1, nL/3, 2*nL/3, nL],
                               labels=["early", "mid", "late"])
        head, best = calibrate(head)
        short = m.split("/")[-1]
        head.to_parquet(RESULTS / f"v1d_{short}.parquet")
        mix = head["regime"].value_counts(normalize=True).round(3).to_dict()
        meta_by_third = (head.assign(is_meta=head.regime.eq("metastable"))
                         .groupby("third", observed=True)["is_meta"].mean().round(2).to_dict())
        single_by_third = (head.assign(is_s=head.regime.eq("single"))
                           .groupby("third", observed=True)["is_s"].mean().round(2).to_dict())
        print(f"== {short}  ({nL} layers, modes={best}) ==")
        print(f"  mix: {mix}")
        print(f"  metastable fraction by depth: {meta_by_third}")
        print(f"  single     fraction by depth: {single_by_third}\n")
        summary.append({"model": short, "layers": nL, "modes": best,
                        "meta_early": meta_by_third.get("early"),
                        "meta_mid": meta_by_third.get("mid"),
                        "meta_late": meta_by_third.get("late"),
                        "single_late": single_by_third.get("late")})
    if summary:
        sm = pd.DataFrame(summary)
        sm.to_csv(RESULTS / "v1d_scale_summary.csv", index=False)
        print("== scale summary (metastable concentrates mid? single concentrates late?) ==")
        print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
