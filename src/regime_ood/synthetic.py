"""V0 synthetic patterns with *controlled* separation and temperature.

Build single / metastable / averaging by construction, then check the instrument recovers them.
Generators follow standard setups: Gaussian mixtures (2502.05164) and manifolds (2503.09518).
"""
from __future__ import annotations
import numpy as np


def gaussian_mixture_patterns(n_clusters, per_cluster, dim, sep, spread=1.0, seed=0):
    """Key patterns from a Gaussian mixture. `sep` = centroid spacing (controls Delta)."""
    rng = np.random.default_rng(seed)
    centroids = rng.standard_normal((n_clusters, dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids *= sep
    keys, labels = [], []
    for c in range(n_clusters):
        keys.append(centroids[c] + spread * rng.standard_normal((per_cluster, dim)))
        labels += [c] * per_cluster
    return np.concatenate(keys, axis=0), np.asarray(labels)


def hopfield_step(query, keys, beta):
    """One Modern Hopfield / attention update -> softmax(beta * keys @ query)."""
    z = beta * (keys @ query)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def make_regime(kind, dim=32, seed=0):
    """Construct a config that *should* be `kind`. Returns (keys, query, intended).

    Apply `hopfield_step(query, keys, beta)` to get the attention weights.
    """
    rng = np.random.default_rng(seed)
    if kind == "single":
        keys, _ = gaussian_mixture_patterns(8, 1, dim, sep=8.0, spread=0.15, seed=seed)
        return keys, keys[0].copy(), "single"
    if kind == "metastable":
        keys, lab = gaussian_mixture_patterns(4, 3, dim, sep=8.0, spread=0.03, seed=seed)
        query = keys[lab == 0].mean(0)          # aim at one cluster's centroid
        return keys, query, "metastable"
    if kind == "averaging":
        keys = rng.standard_normal((24, dim)) * 0.5    # no clusters -> low separation
        return keys, rng.standard_normal(dim) * 0.1, "averaging"
    raise ValueError(f"unknown kind: {kind}")
