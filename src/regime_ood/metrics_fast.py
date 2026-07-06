"""Speed-optimized, numerically-equivalent variants of the V2 hot-path metrics.

The only optimization is *avoiding the full N x N gram* (metrics.py:108) per
(layer, head, position): cluster_separation needs only the attended rows
(g[idx, idx] and g[idx, out]), and |idx| is small (mass-0.90 set). Definitions,
boundary conditions, and float values are identical to metrics.cluster_separation.
"""
from __future__ import annotations
import numpy as np

_EPS = 1e-12


def normalize_keys(keys):
    """Unit-normalize key rows once (row-independent: safe to precompute per layer)."""
    x = np.asarray(keys, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), _EPS, None)


def attended_set(weights, mass: float = 0.90):
    """Identical to metrics.attended_set."""
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(w)[::-1]
    csum = np.cumsum(w[order])
    k = int((csum < mass).sum() + 1)
    return order[:k]


def cluster_separation_idx(weights, xnorm, mass: float = 0.90):
    """idx-only cluster_separation. `xnorm` must be pre-normalized rows (normalize_keys).

    within = min within-set cosine; to_out = max set-to-outside cosine.
    Equivalent to metrics.cluster_separation(weights, keys, mass, normalize=True)
    because cosine of two rows depends only on those two normalized rows.
    """
    w = np.asarray(weights, dtype=np.float64)
    n = xnorm.shape[0]
    idx = attended_set(w, mass)
    k = idx.shape[0]
    if k >= n:  # no outside tokens
        return 0.0
    xi = xnorm[idx]                       # (k, d)
    if k == 1:
        within = 1.0
    else:
        sub = xi @ xi.T                   # (k, k), k small
        within = float(np.min(sub[np.triu_indices(k, k=1)]))
    mask = np.ones(n, dtype=bool)
    mask[idx] = False
    xo = xnorm[mask]                      # (n-k, d)
    to_out = float(np.max(xi @ xo.T))     # (k, n-k)
    return within - to_out
