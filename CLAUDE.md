# metastable-ood — project context

Hypothesis: in a frozen transformer, attention heads sit in one of three retrieval regimes
(single / metastable / averaging); the **metastable** ones disproportionately carry OOD
generalization, and this regime is an **independent signal** not reducible to scalar metrics
(attention entropy, gradient-norm importance).

Claim chain: C1 measure -> C2 non-reducibility (LOAD-BEARING) -> C3 metastable=OOD ->
C4 label-free pruning -> C5 energy explanation (grad 0 at single, max at metastable).

Two measurement axes (the whole point):
- axis-1 `k_eff` (weight spread)  = entropy family, what existing scalars already see.
- axis-2 `delta` (key separation) = invisible to entropy/grad. C2 lives here.

Experiments are GATED: V0 (instrument) -> V1 (C2) -> V2 (C3,C4).
- V0 runs on numpy only.  V1/V2 need the `models` extra (torch+transformers+datasets).

Honest caveats (do NOT overclaim):
- C3 ("metastable is good for OOD") is OUR hypothesis, not the sources' claim.
- entropy ALREADY predicts OOD (+8.5% AUROC, 2602.13699), so C2 must be the *residual* form.
- U-Hop (2404.03827) removes metastable and improves *standard* test acc -> evaluate under
  REAL distribution shift to separate the axes.

Env: uv + python 3.11. Run: `uv run python experiments/v0_calibration.py`, `uv run pytest`.
