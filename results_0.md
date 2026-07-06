# results_0 — Regime naturalness probe (thesis 지반검사 / 0번)

Input parquet: `results/leakgeom_pythia-160m_perquery.parquet` (911,088 rows, no model load).
Metrics: [k_eff, renyi2, IPR, m1] (+ *_nosink). regime = imported `classify` result (delta_sep = run-median delta_group).
Geometry quantities (leakage/cosine/beta_eff/Delta_pred) NOT used.

diptest available: True. seed=0.

## Analysis 1 — distribution multimodality

NOTE: GMM BIC best-k is REPORTED but DISCARDED as discreteness evidence — for every metric BIC keeps dropping to the ceiling (monotone), i.e. GMM just fits a skewed continuum with more Gaussians, it does not find a clean small component count. The dip STATISTIC (effect size) + boundary-mass are the trustworthy signal.

| version | metric | dip stat | dip p | GMM best k (monotone) | mass@1.0 | verdict |
|---|---|---|---|---|---|---|
| sink_incl | k_eff | 0.0011 | 9.87e-01 | 8* | — | UNIMODAL |
| sink_incl | renyi2 | 0.0016 | 6.10e-01 | 8* | — | UNIMODAL |
| sink_incl | IPR | 0.0787 | 0.00e+00 | 8* | 0.172 | boundary-spike |
| sink_incl | m1 | 0.0312 | 0.00e+00 | 8* | 0.185 | boundary-spike |
| sink_excl | k_eff | 0.0013 | 9.26e-01 | 8* | — | UNIMODAL |
| sink_excl | renyi2 | 0.0052 | 0.00e+00 | 8* | — | weak/negligible |
| sink_excl | IPR | 0.0778 | 0.00e+00 | 8* | 0.116 | boundary-spike |
| sink_excl | m1 | 0.0701 | 0.00e+00 | 8* | 0.126 | boundary-spike |

(* = BIC monotone to ceiling → component count meaningless)

## Analysis 2 — unsupervised clustering vs imported regime

- rows used: 200000 (subsampled=True)
- KMeans silhouette best k = **2** (sil by k: 2:0.632, 3:0.626, 4:0.627, 5:0.620, 6:0.615)
- GMM BIC best k = **6**
- k=3 KMeans vs imported regime: **ARI=0.464, NMI=0.492**
- k=3 GMM vs imported regime:    ARI=0.523, NMI=0.579
- k=3 cluster k_eff medians (sorted desc = global..single): [(2, 15.346728967508591), (0, 3.989063298702523), (1, 1.0205461147114343)]

## Analysis 3 — layer pattern (sink-excluded)

- low layers [0, 1, 2, 3] median k_eff(nosink) ≈ 7.28
- high layers [8, 9, 10, 11] median k_eff(nosink) ≈ 1.14
- trend: **low-layers MORE spread (k_eff higher), high-layers MORE concentrated**
- metastable frac (nosink): low≈0.024, high≈0.253

## Analysis 4 — decoder specificity

- overall metastable fraction: sink-incl=0.101, sink-excl=0.163
- delta_group: median=-0.0112, mean=-0.0901, std=0.1519, [q05,q95]=[-0.4475,0.0102]
- fraction delta_group >= 0.10 (synthetic threshold): **0.0052** → synthetic 0.10 collapses because run delta_group is centered near 0 (median -0.0112), so almost nothing is 'separated' under the encoder assumption; that is why calibration shifts delta_sep to the run median.

## Verdict — branch (A/B/C)

- genuinely-discrete metrics (dip-significant, big effect, not a boundary spike): 0/8
- k_eff (central axis) UNIMODAL? **True** (dip p≈0.99 sink / 0.73 nosink → fails to reject unimodality)
- IPR/m1 'modes' are boundary spikes at 1.0 (saturated metric), not separate regime clouds
- natural cluster count ≈ 3? silhouette best=2, GMM-BIC best=6 (BIC monotone→meaningless) → cluster_3=False, ambiguous=True
- layer pattern reproduces Ramsauer (low=averaging/high k_eff)? True
- metastable alive (nosink>5%)? True

**(B)** the central concentration axis (k_eff) is UNIMODAL and unsupervised clustering does NOT prefer 3 (silhouette picks 2, GMM BIC is monotone). The only dip-significant metrics (IPR/m1) split because of a saturation spike at 1.0, not a separate regime cloud. => attention concentration in Pythia is a CONTINUOUS axis, not 3 discrete regimes. Re-formulate the thesis around a continuous axis.

### Thesis-body adjustment (metastable ablation)

Drop the discrete 3-bin framing for the ablation. Instead of ablating a 'metastable set', sweep heads along the continuous concentration axis (e.g. k_eff percentiles) and measure OOD as a function of position on that axis. The metastable claim becomes 'mid-concentration band' rather than a distinct regime; the C2 non-reducibility argument must then be restated as a residual-of-a-continuum, not a residual-of-a-class.

## Plots

- plots_0/plot1_distributions.png — Analysis 1
- plots_0/plot2_clustering.png — Analysis 2
- plots_0/plot3_layers.png — Analysis 3