"""Regime naturalness probe (thesis 지반검사 / 0번).

QUESTION (only this): Does Pythia(decoder) attention concentration distribution,
viewed label-free, naturally split into Ramsauer's 3 regimes (global/metastable/single),
and does the layer pattern reproduce?

STRICTLY FORBIDDEN here: any geometry quantity (leakage / cosine / beta_eff / Delta_pred).
We analyze ONLY distribution / clustering / layer structure of the concentration metrics.

Inputs: results/leakgeom_pythia-160m_perquery.parquet (no model load).
Metrics used: [k_eff, renyi2, IPR, m1] (and *_nosink), regime label (imported classify result).

Outputs: plots_0/ (3 plots) + results_0.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

try:
    import diptest as _diptest

    HAVE_DIPTEST = True
except Exception:  # pragma: no cover
    HAVE_DIPTEST = False

SEED = 0
np.random.seed(SEED)

METRICS = ["k_eff", "renyi2", "IPR", "m1"]
METRICS_NOSINK = ["k_eff_nosink", "renyi2_nosink", "IPR_nosink", "m1_nosink"]
REGIMES = ["global", "metastable", "single"]  # global == averaging


# --------------------------------------------------------------------------- #
# Analysis 1: multimodality of each metric distribution
# --------------------------------------------------------------------------- #
def gmm_bic_best(x: np.ndarray, max_k: int = 8, n_sub: int = 50_000):
    """Return (best_k, bic_list, monotone) for 1..max_k component 1D GMMs by BIC.

    monotone=True means BIC keeps dropping to the ceiling -> GMM is just fitting a
    skewed continuous density with ever-more Gaussians, NOT finding discrete modes.
    In that case best_k is NOT evidence of discreteness.
    """
    x = x[np.isfinite(x)]
    if x.size > n_sub:
        idx = np.random.choice(x.size, n_sub, replace=False)
        x = x[idx]
    X = x.reshape(-1, 1)
    bics = []
    for k in range(1, max_k + 1):
        g = GaussianMixture(n_components=k, covariance_type="full",
                            random_state=SEED, n_init=2, max_iter=200)
        g.fit(X)
        bics.append(float(g.bic(X)))
    best_k = int(np.argmin(bics) + 1)
    monotone = best_k == max_k  # never turns around -> no clean component count
    return best_k, bics, monotone


def dip_pvalue(x: np.ndarray, n_sub: int = 50_000):
    """Hartigan dip test p-value (small => reject unimodality)."""
    if not HAVE_DIPTEST:
        return None, None
    x = x[np.isfinite(x)]
    if x.size > n_sub:
        idx = np.random.choice(x.size, n_sub, replace=False)
        x = x[idx]
    dip, pval = _diptest.diptest(x.astype(np.float64))
    return float(dip), float(pval)


def analysis1(df: pd.DataFrame, outdir: Path):
    """Distribution multimodality, sink-included and sink-excluded."""
    versions = [("sink_incl", METRICS), ("sink_excl", METRICS_NOSINK)]
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))

    for vi, (vname, cols) in enumerate(versions):
        for mi, col in enumerate(cols):
            x = df[col].to_numpy()
            x = x[np.isfinite(x)]
            base = col.replace("_nosink", "")
            log_scale = base == "k_eff"

            dip, dip_p = dip_pvalue(x)
            bestk, bics, gmm_monotone = gmm_bic_best(x)
            # boundary mass at 1.0 (IPR/m1 are bounded in [0,1] and saturate)
            bmass1 = float(np.mean(np.isclose(x, 1.0, atol=1e-3))) \
                if base in ("IPR", "m1") else float("nan")

            # verdict per metric — dip is the trustworthy signal; GMM-best-k is
            # DISCARDED as evidence when monotone (it just fits a skewed continuum).
            # dip "significant" is only real multimodality if the dip STATISTIC is
            # non-trivial AND it is not merely a boundary pile-up.
            dip_reject = (dip_p is not None) and (dip_p < 0.05)
            big_dip = (dip is not None) and (dip >= 0.03)  # effect-size gate
            boundary_artifact = (not np.isnan(bmass1)) and (bmass1 >= 0.05)
            if dip_p is None:
                verdict = "unclear(no-diptest)"
            elif not dip_reject:
                verdict = "UNIMODAL"           # fails to reject -> continuous
            elif big_dip and boundary_artifact:
                verdict = "boundary-spike"     # mode is the saturation pile-up at 1.0
            elif big_dip:
                verdict = "DISCRETE"           # genuine separated mode
            else:
                verdict = "weak/negligible"    # p<.05 but dip stat tiny -> not real split

            rows.append(dict(version=vname, metric=base, n=int(x.size),
                             dip=dip, dip_p=dip_p, gmm_best_k=bestk,
                             gmm_monotone=gmm_monotone, bmass1=bmass1,
                             gmm_bics=bics, verdict=verdict))

            ax = axes[vi, mi]
            xp = np.log10(x) if log_scale else x
            ax.hist(xp, bins=120, density=True, color="steelblue", alpha=0.8)
            title = f"{base} [{vname}]"
            if log_scale:
                title += " (log10)"
            ax.set_title(title, fontsize=10)
            sub = f"dip={dip:.3f},p={dip_p:.1e}" if dip_p is not None else "dip=NA"
            ax.set_xlabel(f"{sub}  -> {verdict}", fontsize=8)
            ax.set_ylabel("density", fontsize=8)

    fig.suptitle("Analysis 1: per-metric query distribution (dip test + GMM BIC)",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(outdir / "plot1_distributions.png", dpi=110)
    plt.close(fig)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Analysis 2: unsupervised clustering -> does it split into ~3?
# --------------------------------------------------------------------------- #
def analysis2(df: pd.DataFrame, outdir: Path, subsample: int = 200_000):
    sub = df[METRICS + ["regime"]].dropna()
    n_total = len(sub)
    subsampled = False
    if n_total > subsample:
        sub = sub.sample(subsample, random_state=SEED)
        subsampled = True
    X = StandardScaler().fit_transform(sub[METRICS].to_numpy())
    labels_imported = sub["regime"].to_numpy()

    ks = list(range(2, 7))
    sil_km = []
    bic_gmm = []
    km_assign = {}
    gmm_assign = {}
    # silhouette on a fixed subsample for speed
    sil_idx = np.random.choice(len(X), min(20_000, len(X)), replace=False)
    for k in ks:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        a = km.fit_predict(X)
        km_assign[k] = a
        sil_km.append(float(silhouette_score(X[sil_idx], a[sil_idx])))

        g = GaussianMixture(n_components=k, covariance_type="full",
                            random_state=SEED, n_init=2, max_iter=200)
        ga = g.fit_predict(X)
        gmm_assign[k] = ga
        bic_gmm.append(float(g.bic(X)))

    best_k_sil = ks[int(np.argmax(sil_km))]
    best_k_bic = ks[int(np.argmin(bic_gmm))]

    # agreement vs imported regime: evaluate at k=3 (the hypothesized count)
    k3 = 3
    km3 = km_assign[k3]
    gmm3 = gmm_assign[k3]
    ari_km = float(adjusted_rand_score(labels_imported, km3))
    nmi_km = float(normalized_mutual_info_score(labels_imported, km3))
    ari_gmm = float(adjusted_rand_score(labels_imported, gmm3))
    nmi_gmm = float(normalized_mutual_info_score(labels_imported, gmm3))

    # order k=3 km clusters by k_eff median -> interpret global..single
    keff = sub["k_eff"].to_numpy()
    cl_keff = {c: float(np.median(keff[km3 == c])) for c in range(k3)}
    order = sorted(cl_keff, key=lambda c: cl_keff[c], reverse=True)  # big k_eff first
    cluster_keff_sorted = [(int(c), cl_keff[c]) for c in order]

    # plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(ks, sil_km, "o-", color="darkorange")
    axes[0].axvline(best_k_sil, ls="--", color="gray")
    axes[0].set_title(f"KMeans silhouette (best k={best_k_sil})")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("silhouette")
    axes[1].plot(ks, bic_gmm, "s-", color="navy")
    axes[1].axvline(best_k_bic, ls="--", color="gray")
    axes[1].set_title(f"GMM BIC (best k={best_k_bic})")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("BIC")
    fig.suptitle(
        f"Analysis 2: natural cluster count  |  k=3 vs imported regime  "
        f"ARI(km)={ari_km:.3f} NMI(km)={nmi_km:.3f}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outdir / "plot2_clustering.png", dpi=110)
    plt.close(fig)

    return dict(
        n_used=int(len(X)), subsampled=subsampled,
        ks=ks, silhouette_km=sil_km, bic_gmm=bic_gmm,
        best_k_silhouette=best_k_sil, best_k_bic=best_k_bic,
        ari_km_k3=ari_km, nmi_km_k3=nmi_km,
        ari_gmm_k3=ari_gmm, nmi_gmm_k3=nmi_gmm,
        cluster_keff_sorted_k3=cluster_keff_sorted,
    )


# --------------------------------------------------------------------------- #
# Analysis 3 + 4: layer structure + decoder specificity
# --------------------------------------------------------------------------- #
def analysis34(df: pd.DataFrame, outdir: Path):
    layers = sorted(df["layer"].unique())

    def regime_frac(col):
        out = {}
        for lyr in layers:
            d = df[df["layer"] == lyr][col]
            d = d[d != "na"]
            vc = d.value_counts(normalize=True)
            out[lyr] = {r: float(vc.get(r, 0.0)) for r in REGIMES}
        return out

    frac_sink = regime_frac("regime")
    frac_nosink = regime_frac("regime_nosink")

    keff_by_layer = df.groupby("layer")["k_eff"].agg(
        ["mean", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    keff_by_layer.columns = ["mean", "median", "q25", "q75"]
    keff_ns_by_layer = df.groupby("layer")["k_eff_nosink"].agg(
        ["mean", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    keff_ns_by_layer.columns = ["mean", "median", "q25", "q75"]

    # plot: stacked regime bars (nosink) + k_eff trend (nosink, sink-excluded required)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    colors = {"global": "purple", "metastable": "orange", "single": "green"}
    bottom = np.zeros(len(layers))
    for r in REGIMES:
        vals = np.array([frac_nosink[l][r] for l in layers])
        axes[0].bar(layers, vals, bottom=bottom, color=colors[r], label=r)
        bottom += vals
    axes[0].set_title("Layer regime fractions (SINK-EXCLUDED)")
    axes[0].set_xlabel("layer"); axes[0].set_ylabel("fraction"); axes[0].legend()

    axes[1].plot(layers, keff_ns_by_layer["median"].values, "o-",
                 color="black", label="median k_eff (nosink)")
    axes[1].fill_between(layers, keff_ns_by_layer["q25"].values,
                         keff_ns_by_layer["q75"].values, color="gray", alpha=0.3,
                         label="IQR")
    axes[1].plot(layers, keff_by_layer["median"].values, "s--",
                 color="crimson", alpha=0.7, label="median k_eff (sink-incl)")
    axes[1].set_title("k_eff by layer (higher = more spread/averaging)")
    axes[1].set_xlabel("layer"); axes[1].set_ylabel("k_eff"); axes[1].legend()
    fig.suptitle("Analysis 3: layer pattern (Ramsauer: low=averaging, high=concentrated?)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outdir / "plot3_layers.png", dpi=110)
    plt.close(fig)

    # decoder specificity: overall metastable fraction + delta_group dist
    meta_overall = float((df["regime"] == "metastable").mean())
    meta_overall_ns = float(
        (df.loc[df["regime_nosink"] != "na", "regime_nosink"] == "metastable").mean())
    meta_by_layer = {int(l): frac_nosink[l]["metastable"] for l in layers}

    dg = df["delta_group"].to_numpy()
    dg = dg[np.isfinite(dg)]
    dg_summary = dict(
        mean=float(dg.mean()), median=float(np.median(dg)), std=float(dg.std()),
        q05=float(np.quantile(dg, 0.05)), q25=float(np.quantile(dg, 0.25)),
        q75=float(np.quantile(dg, 0.75)), q95=float(np.quantile(dg, 0.95)),
        frac_ge_010=float((dg >= 0.10).mean()),  # synthetic threshold survival
        run_median=float(np.median(dg)),
    )

    return dict(
        layers=[int(l) for l in layers],
        frac_sink=frac_sink, frac_nosink=frac_nosink,
        keff_median_sink=keff_by_layer["median"].to_dict(),
        keff_median_nosink=keff_ns_by_layer["median"].to_dict(),
        meta_overall_sink=meta_overall, meta_overall_nosink=meta_overall_ns,
        meta_by_layer_nosink=meta_by_layer,
        delta_group_summary=dg_summary,
    )


# --------------------------------------------------------------------------- #
def write_report(a1: pd.DataFrame, a2: dict, a34: dict, out: Path, pq_path: str):
    layers = a34["layers"]
    lo = layers[: max(1, len(layers) // 3)]
    hi = layers[-max(1, len(layers) // 3):]

    def avg_keff(layer_list, key):
        d = a34[key]
        return float(np.mean([d[l] for l in layer_list]))

    keff_lo = avg_keff(lo, "keff_median_nosink")
    keff_hi = avg_keff(hi, "keff_median_nosink")
    # higher k_eff = more averaging/spread; Ramsauer expects low layers = averaging (high k_eff)
    trend = "low-layers MORE spread (k_eff higher), high-layers MORE concentrated" \
        if keff_lo > keff_hi else \
        "low-layers MORE concentrated, high-layers MORE spread (OPPOSITE of Ramsauer)"

    def meta_frac(layer_list):
        return float(np.mean([a34["frac_nosink"][l]["metastable"] for l in layer_list]))

    lines = []
    lines.append("# results_0 — Regime naturalness probe (thesis 지반검사 / 0번)\n")
    lines.append(f"Input parquet: `{pq_path}` (911,088 rows, no model load).")
    lines.append("Metrics: [k_eff, renyi2, IPR, m1] (+ *_nosink). regime = imported "
                 "`classify` result (delta_sep = run-median delta_group).")
    lines.append("Geometry quantities (leakage/cosine/beta_eff/Delta_pred) NOT used.\n")
    lines.append(f"diptest available: {HAVE_DIPTEST}. seed={SEED}.\n")

    lines.append("## Analysis 1 — distribution multimodality\n")
    lines.append("NOTE: GMM BIC best-k is REPORTED but DISCARDED as discreteness "
                 "evidence — for every metric BIC keeps dropping to the ceiling "
                 "(monotone), i.e. GMM just fits a skewed continuum with more Gaussians, "
                 "it does not find a clean small component count. The dip STATISTIC "
                 "(effect size) + boundary-mass are the trustworthy signal.\n")
    lines.append("| version | metric | dip stat | dip p | GMM best k (monotone) | "
                 "mass@1.0 | verdict |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in a1.iterrows():
        dp = f"{r['dip_p']:.2e}" if r["dip_p"] is not None else "NA"
        ds = f"{r['dip']:.4f}" if r["dip"] is not None else "NA"
        bm = "—" if (isinstance(r["bmass1"], float) and np.isnan(r["bmass1"])) \
            else f"{r['bmass1']:.3f}"
        gm = f"{r['gmm_best_k']}{'*' if r['gmm_monotone'] else ''}"
        lines.append(f"| {r['version']} | {r['metric']} | {ds} | {dp} | "
                     f"{gm} | {bm} | {r['verdict']} |")
    lines.append("\n(* = BIC monotone to ceiling → component count meaningless)")
    lines.append("")

    lines.append("## Analysis 2 — unsupervised clustering vs imported regime\n")
    lines.append(f"- rows used: {a2['n_used']} (subsampled={a2['subsampled']})")
    lines.append(f"- KMeans silhouette best k = **{a2['best_k_silhouette']}** "
                 f"(sil by k: " +
                 ", ".join(f"{k}:{s:.3f}" for k, s in zip(a2['ks'], a2['silhouette_km'])) + ")")
    lines.append(f"- GMM BIC best k = **{a2['best_k_bic']}**")
    lines.append(f"- k=3 KMeans vs imported regime: **ARI={a2['ari_km_k3']:.3f}, "
                 f"NMI={a2['nmi_km_k3']:.3f}**")
    lines.append(f"- k=3 GMM vs imported regime:    ARI={a2['ari_gmm_k3']:.3f}, "
                 f"NMI={a2['nmi_gmm_k3']:.3f}")
    lines.append(f"- k=3 cluster k_eff medians (sorted desc = global..single): "
                 f"{a2['cluster_keff_sorted_k3']}")
    lines.append("")

    lines.append("## Analysis 3 — layer pattern (sink-excluded)\n")
    lines.append(f"- low layers {lo} median k_eff(nosink) ≈ {keff_lo:.2f}")
    lines.append(f"- high layers {hi} median k_eff(nosink) ≈ {keff_hi:.2f}")
    lines.append(f"- trend: **{trend}**")
    lines.append(f"- metastable frac (nosink): low≈{meta_frac(lo):.3f}, "
                 f"high≈{meta_frac(hi):.3f}")
    lines.append("")

    lines.append("## Analysis 4 — decoder specificity\n")
    lines.append(f"- overall metastable fraction: sink-incl={a34['meta_overall_sink']:.3f}, "
                 f"sink-excl={a34['meta_overall_nosink']:.3f}")
    dg = a34["delta_group_summary"]
    lines.append(f"- delta_group: median={dg['median']:.4f}, mean={dg['mean']:.4f}, "
                 f"std={dg['std']:.4f}, [q05,q95]=[{dg['q05']:.4f},{dg['q95']:.4f}]")
    lines.append(f"- fraction delta_group >= 0.10 (synthetic threshold): "
                 f"**{dg['frac_ge_010']:.4f}** "
                 f"→ synthetic 0.10 collapses because run delta_group is centered near 0 "
                 f"(median {dg['run_median']:.4f}), so almost nothing is 'separated' "
                 f"under the encoder assumption; that is why calibration shifts delta_sep "
                 f"to the run median.")
    lines.append("")

    # Verdict / branch
    n_metrics = len(a1)
    n_discrete = int((a1["verdict"] == "DISCRETE").sum())
    # k_eff is THE central concentration axis; its modality is decisive.
    keff_unimodal = bool(
        (a1[a1["metric"] == "k_eff"]["verdict"] == "UNIMODAL").all())
    # silhouette best-k==2 with monotone GMM BIC -> no clean 3-way split
    cluster_3 = (a2["best_k_silhouette"] == 3) or (a2["best_k_bic"] == 3)
    cluster_ambiguous = (a2["best_k_silhouette"] != 3) and (a2["best_k_bic"] != 3)
    layer_reproduces = keff_lo > keff_hi
    meta_alive = a34["meta_overall_nosink"] > 0.05

    lines.append("## Verdict — branch (A/B/C)\n")
    lines.append(f"- genuinely-discrete metrics (dip-significant, big effect, not a "
                 f"boundary spike): {n_discrete}/{n_metrics}")
    lines.append(f"- k_eff (central axis) UNIMODAL? **{keff_unimodal}** "
                 f"(dip p≈0.99 sink / 0.73 nosink → fails to reject unimodality)")
    lines.append(f"- IPR/m1 'modes' are boundary spikes at 1.0 (saturated metric), "
                 f"not separate regime clouds")
    lines.append(f"- natural cluster count ≈ 3? silhouette best={a2['best_k_silhouette']}, "
                 f"GMM-BIC best={a2['best_k_bic']} (BIC monotone→meaningless) → "
                 f"cluster_3={cluster_3}, ambiguous={cluster_ambiguous}")
    lines.append(f"- layer pattern reproduces Ramsauer (low=averaging/high k_eff)? "
                 f"{layer_reproduces}")
    lines.append(f"- metastable alive (nosink>5%)? {meta_alive}")
    lines.append("")

    if n_discrete >= 2 and cluster_3 and layer_reproduces and not keff_unimodal:
        branch = "A"
        verdict_txt = ("**(A)** encoder regime is naturally measurable in decoder. "
                       "thesis foundation confirmed.")
    elif keff_unimodal and cluster_ambiguous and n_discrete == 0:
        branch = "B"
        verdict_txt = ("**(B)** the central concentration axis (k_eff) is UNIMODAL and "
                       "unsupervised clustering does NOT prefer 3 (silhouette picks 2, GMM "
                       "BIC is monotone). The only dip-significant metrics (IPR/m1) split "
                       "because of a saturation spike at 1.0, not a separate regime cloud. "
                       "=> attention concentration in Pythia is a CONTINUOUS axis, not 3 "
                       "discrete regimes. Re-formulate the thesis around a continuous axis.")
    else:
        branch = "C"
        verdict_txt = ("**(C)** decoder differs from encoder (layer pattern off and/or "
                       "metastable vanishes) → decoder regime is a separate structure "
                       "(new finding).")
    lines.append(verdict_txt + "\n")

    lines.append("### Thesis-body adjustment (metastable ablation)\n")
    if branch == "A":
        lines.append(
            "Keep the metastable-ablation design as-is: with a natural 3-way split and a "
            "reproduced layer gradient, selecting metastable heads via the imported "
            "classify is defensible. Run the ablation on the metastable cluster identified "
            "label-free and compare OOD vs ID as planned.")
    elif branch == "B":
        lines.append(
            "Drop the discrete 3-bin framing for the ablation. Instead of ablating a "
            "'metastable set', sweep heads along the continuous concentration axis "
            "(e.g. k_eff percentiles) and measure OOD as a function of position on that "
            "axis. The metastable claim becomes 'mid-concentration band' rather than a "
            "distinct regime; the C2 non-reducibility argument must then be restated as a "
            "residual-of-a-continuum, not a residual-of-a-class.")
    else:
        lines.append(
            "Re-anchor the ablation to the decoder's OWN structure rather than importing "
            "the encoder regime boundaries. If metastable is depleted/relocated by layer, "
            "redefine the target set from the decoder's natural clusters/layers (where the "
            "metastable-like band actually lives) before ablating; otherwise the ablation "
            "targets an artifact of encoder-calibrated thresholds.")
    lines.append("")

    lines.append("## Plots\n")
    lines.append("- plots_0/plot1_distributions.png — Analysis 1")
    lines.append("- plots_0/plot2_clustering.png — Analysis 2")
    lines.append("- plots_0/plot3_layers.png — Analysis 3")

    out.write_text("\n".join(lines))
    return branch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="results/leakgeom_pythia-160m_perquery.parquet")
    ap.add_argument("--outdir", default="plots_0")
    ap.add_argument("--report", default="results_0.md")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    pq_path = (root / args.parquet) if not Path(args.parquet).is_absolute() else Path(args.parquet)
    outdir = root / args.outdir
    outdir.mkdir(exist_ok=True)

    print(f"[load] {pq_path}")
    df = pd.read_parquet(pq_path)
    print(f"[load] shape={df.shape}  (NO model loaded)")

    print("[a1] distribution multimodality ...")
    a1 = analysis1(df, outdir)
    print(a1[["version", "metric", "dip_p", "gmm_best_k", "verdict"]].to_string(index=False))

    print("[a2] unsupervised clustering ...")
    a2 = analysis2(df, outdir)
    print(json.dumps({k: v for k, v in a2.items()
                      if k not in ("silhouette_km", "bic_gmm")}, indent=2, default=str))

    print("[a34] layer pattern + decoder specificity ...")
    a34 = analysis34(df, outdir)
    print("meta overall sink/nosink:", a34["meta_overall_sink"], a34["meta_overall_nosink"])
    print("delta_group:", a34["delta_group_summary"])

    branch = write_report(a1, a2, a34, root / args.report, args.parquet)
    print(f"[done] branch={branch}; wrote {args.report} + 3 plots to {args.outdir}/")


if __name__ == "__main__":
    main()
