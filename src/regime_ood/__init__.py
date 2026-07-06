"""regime_ood — measure attention-head retrieval regime and test its link to OOD generalization.

Two-axis regime measurement (this is the whole point):
  axis-1  k_eff   weight spread      <- from attention weights only (= entropy family)
  axis-2  Delta   key separation     <- from key geometry (NOT visible to entropy/grad)  => C2

Experiments (gated V0 -> V1 -> V2):
  V0  synthetic calibration of the instrument        regime_ood.synthetic + experiments/v0_calibration.py
  V1  non-reducibility of regime to entropy/grad     regime_ood.nonreducibility (C2, load-bearing)
  V2  causal/OOD: metastable heads carry OOD          regime_ood.ood (C3 + C4)
"""
from __future__ import annotations

__version__ = "0.0.1"

from .metrics import (
    count_k, k_eff, renyi2_entropy, h_norm, m1, grad_proxy,
    separation, cluster_separation, attended_set,
)
from .regime import (
    Regime, Thresholds, classify, classify_arrays, regime_distribution, dominant_regime,
)
from .synthetic import gaussian_mixture_patterns, hopfield_step, make_regime

__all__ = [
    "__version__",
    "count_k", "k_eff", "renyi2_entropy", "h_norm", "m1", "grad_proxy",
    "separation", "cluster_separation", "attended_set",
    "Regime", "Thresholds", "classify", "classify_arrays",
    "regime_distribution", "dominant_regime",
    "gaussian_mixture_patterns", "hopfield_step", "make_regime",
]
