# Experiment design — V0 / V1 / V2 (gated)

Gate: V0 (instrument) -> V1 (C2, load-bearing) -> V2 (C3+C4).
If V0 breaks, all downstream `delta` is untrustworthy. If C2 fails at V1, redesign before V2.

## V0 — instrument calibration  (claim C1)
Goal: does `(k_eff, delta)` actually separate single/metastable/averaging, when we KNOW the answer?
- Setting: single Hopfield step on synthetic patterns with hand-controlled separation `sep` and `beta`.
  Generators: Gaussian mixture (2502.05164), manifold (2503.09518, 2505.21777).
- Procedure: sweep intended-regime x beta x seed -> measure (k_eff, delta) -> classify -> confusion vs intended.
- Metric: overall match %, confusion matrix, mean (k_eff, delta) per regime.
- Pass/fail: clean separation of 3 regimes (>=80% match). If delta uncorrelated with sep -> fix the metric.
- Cost/risk: low/low. Implemented: experiments/v0_calibration.py (numpy only).

## V1 — non-reducibility  (claim C2, LOAD-BEARING)
Goal: regime (esp. `delta`) is NOT recoverable from entropy + gradient-norm.
- Setting: pretrained LMs (pythia/llama/mistral/...), label-free text. LMs first (entropy/grad strongest there).
- Procedure:
  1. per-head (k_eff, delta, renyi2, grad_norm).
  2. residual regression delta ~ entropy + grad  -> R^2 (LOW => not reducible).
  3. partial corr (delta ; OOD | entropy, grad)  -> residual signal.
  4. matched Q1/Q2 pairs: same entropy&grad, different delta (airtight half of C2).
- Pass/fail: low R^2 AND delta keeps residual OOD signal -> support C2. High R^2 -> C2 fails -> redesign.
- Why strong form: entropy already predicts OOD +8.5% AUROC (2602.13699); weak "entropy blind" is false.
- Implemented: nonreducibility.py + experiments/v1_nonreducibility.py (--demo synthetic, --model real).

## V2 — causal / OOD  (claims C3 + C4)
Goal A (C3): metastable head removal hurts OOD disproportionately.
Goal B (C4): label-free regime pruning preserves OOD better than scalar baselines.
- Setting: real model + explicit shift. Vision first (clean OOD + oracle): ImageNet-1k vs ImageNet-C (2510.18358).
- A. matched ablation: metastable vs entropy/grad/layer-matched single/averaging; compare OOD_drop/ID_drop.
- B. pruning at equal sparsity: regime vs entropy vs grad (Greedy-Gnorm 2602.04491, HIES 2510.13832)
     vs DiverseViT oracle = label-dependent upper bound (2308.16274).
- Controls (mandatory):
  - layer position: match controls by layer (mid-layer heads unstable; deep heads matter) (2602.16740).
  - backup/suppression heads: greedy recompute + sign check (2601.04398).
  - U-Hop confound: evaluate under REAL shift, not standard test, to separate from (2404.03827).
- Pass/fail: metastable ablation OOD-asymmetry > controls; regime pruning ID-neutral, OOD>baselines, near oracle.
- Implemented: ood.py (build_ablation_matrix, ablation_asymmetry, demo) + scaffolds for the model runs.

## Where the paper lives or dies
V1 `delta`-residual + V2-A causal asymmetry. V0 makes both trustworthy; C4/C5 support them.
