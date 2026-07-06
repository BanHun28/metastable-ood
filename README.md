# metastable-ood

Do **metastable attention heads** carry out-of-distribution (OOD) generalization, and is the
retrieval *regime* an independent signal that attention-entropy and gradient-norm importance
cannot see? This repo measures head regime on two axes and runs three gated experiments.

## Idea in one picture
- A head is a one-step Hopfield retrieval. Its attention weights land in one of three regimes:
  - `single` — locks one pattern (k_eff~1, separated). gradient ~ 0. brittle OOD.
  - `metastable` — averages a *separated cluster* (k_eff few, separated). gradient max. robust OOD (hypothesis).
  - `averaging` — washed-out mean (k_eff large or not separated). uninformative.
- Two axes: `k_eff` (weight spread, = entropy family) and `delta` (key separation, the new axis).

## Install (uv + python 3.11)
```bash
uv sync                      # core deps (numpy/scipy/sklearn/pandas/matplotlib/pyyaml)
uv sync --extra models       # adds torch+transformers+datasets for V1/V2 on real models
uv sync --extra dev          # adds pytest
```

## Run the gated experiments
```bash
uv run python experiments/v0_calibration.py          # V0: instrument calibration (numpy only)
uv run python experiments/v1_nonreducibility.py --demo   # V1: C2 residual analysis (synthetic smoke)
uv run python experiments/v1_nonreducibility.py --model EleutherAI/pythia-160m   # real model (needs [models])
uv run python experiments/v2_ood.py --demo           # V2: C3 metric demo
uv run pytest                                          # core tests
```

## Gate logic
V0 must pass (the instrument separates 3 regimes) before V1; V1 must support C2
(`delta` not reducible to entropy+grad) before investing in V2. See `notes/design.md`.

## Layout
```
src/regime_ood/   metrics.py regime.py synthetic.py nonreducibility.py ood.py extract.py
experiments/      v0_calibration.py v1_nonreducibility.py v2_ood.py
configs/  tests/  notes/design.md
```
Status: scaffold. V0 + core metrics are runnable; V1/V2 model+dataset wiring is marked TODO.
