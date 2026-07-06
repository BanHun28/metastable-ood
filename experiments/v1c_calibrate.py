"""V1c — calibrate regime thresholds in D2 space; ask the data how many regimes exist.

Instead of transplanting synthetic thresholds, fit a Gaussian mixture on the real (k_eff, Delta)
plane and use BIC to choose the number of natural modes. Then map modes to regime names by their
centroids. This directly tests: is 'metastable' a populated mode, or rare/absent in a real model?

    uv run python experiments/v1c_calibrate.py            # uses results/v1b_delta_compare.parquet
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood.utils import RESULTS  # noqa: E402


def name_for(centroid, k_med, d_med):
    """Map a (k_eff, delta) centroid to a regime label by position on the two axes."""
    k, d = centroid
    if d < d_med:
        return "averaging"          # not separated
    return "single" if k <= 1.5 else "metastable"   # separated: split by spread


def main():
    src = RESULTS / "v1b_delta_compare.parquet"
    df = pd.read_parquet(src).rename(columns={"D2_content_cos": "delta"})
    head = df.groupby(["layer", "head"]).agg(
        k_eff=("k_eff", "mean"), delta=("delta", "mean")).reset_index()
    X = head[["k_eff", "delta"]].to_numpy(float)

    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    Xs = StandardScaler().fit_transform(X)

    print("== how many natural modes in (k_eff, delta)? BIC (lower=better) ==")
    bics = {}
    for k in range(1, 5):
        gm = GaussianMixture(k, covariance_type="full", random_state=0, n_init=5).fit(Xs)
        bics[k] = gm.bic(Xs)
        print(f"  k={k}: BIC={bics[k]:8.1f}")
    best_k = min(bics, key=bics.get)
    print(f"  -> data prefers {best_k} mode(s)\n")

    gm = GaussianMixture(best_k, covariance_type="full", random_state=0, n_init=5).fit(Xs)
    head["cluster"] = gm.predict(Xs)
    print("== cluster centroids (original units) & sizes ==")
    cents = head.groupby("cluster")[["k_eff", "delta"]].mean()
    sizes = head["cluster"].value_counts().sort_index()
    k_med, d_med = head.k_eff.median(), head.delta.median()
    cents["n"] = sizes
    cents["regime"] = [name_for((r.k_eff, r.delta), k_med, d_med) for r in cents.itertuples()]
    print(cents.round(3).to_string())

    head["regime"] = head["cluster"].map(cents["regime"].to_dict())
    print("\n== regime mix (data-calibrated) ==")
    print(head["regime"].value_counts(normalize=True).round(3).to_dict())
    print("\n== regime by layer ==")
    frac = head.groupby("layer")["regime"].value_counts(normalize=True).unstack(fill_value=0).round(2)
    for c in ["single", "metastable", "averaging"]:
        if c not in frac:
            frac[c] = 0.0
    print(frac[["single", "metastable", "averaging"]].to_string())

    thr = {"delta_sep_median": float(d_med), "k_single_max": 1.5,
           "best_k_modes": int(best_k), "bic": {str(k): float(v) for k, v in bics.items()}}
    (RESULTS / "calibrated_thresholds.json").write_text(json.dumps(thr, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        for cl in sorted(head.cluster.unique()):
            s = head[head.cluster == cl]
            ax[0].scatter(s.k_eff, s.delta, s=18, label=f"mode {cl} ({cents.loc[cl,'regime']})")
        ax[0].axhline(d_med, ls="--", c="gray", lw=.6); ax[0].axvline(1.5, ls="--", c="gray", lw=.6)
        ax[0].set_xlabel("k_eff"); ax[0].set_ylabel("delta (D2)"); ax[0].legend(fontsize=8)
        ax[0].set_title("(k_eff, delta) modes")
        sc = ax[1].scatter(head.k_eff, head.delta, c=head.layer, cmap="viridis", s=18)
        ax[1].set_xlabel("k_eff"); ax[1].set_ylabel("delta (D2)"); ax[1].set_title("colored by layer")
        plt.colorbar(sc, ax=ax[1], label="layer"); plt.tight_layout()
        fig.savefig(RESULTS / "v1c_plane.png", dpi=120)
        print(f"\nsaved scatter -> {RESULTS / 'v1c_plane.png'}")
    except Exception as e:
        print("plot skipped:", e)
    print(f"saved thresholds -> {RESULTS / 'calibrated_thresholds.json'}")


if __name__ == "__main__":
    main()
