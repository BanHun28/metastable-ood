"""Per-head regime metrics. Pure NumPy (no torch).

Two axes, by design:
  axis-1  weight spread   : k_eff, renyi2, h_norm, m1, count_k   (from weights only)
  axis-2  key separation  : separation (Ramsauer Delta), cluster_separation (from key geometry)

The non-reducibility claim (C2) rests on axis-2 being invisible to axis-1 scalars.

weights : attention probabilities, shape (N,) or (B, N), summing to 1 over last axis.
keys    : key vectors, shape (N, d).
"""
from __future__ import annotations
import numpy as np

_EPS = 1e-12


def _as2d(w):
    w = np.asarray(w, dtype=np.float64)
    return w[None, :] if w.ndim == 1 else w


def k_eff(weights):
    """Participation ratio 1 / sum(p^2). ~1 single, ->N uniform. (axis-1)"""
    w = _as2d(weights)
    out = 1.0 / np.clip(np.sum(w * w, axis=-1), _EPS, None)
    return float(out[0]) if np.ndim(weights) == 1 else out


def renyi2_entropy(weights):
    """2-Renyi entropy H2 = -log sum(p^2). Schatten-2 Jacobian norm == this (2602.13699)."""
    w = _as2d(weights)
    out = -np.log(np.clip(np.sum(w * w, axis=-1), _EPS, None))
    return float(out[0]) if np.ndim(weights) == 1 else out


def h_norm(weights):
    """Shannon entropy / log N -> [0,1]."""
    w = _as2d(weights)
    n = w.shape[-1]
    h = -np.sum(w * np.log(np.clip(w, _EPS, None)), axis=-1)
    out = h / np.log(n)
    return float(out[0]) if np.ndim(weights) == 1 else out


def m1(weights):
    """Top-1 attention mass."""
    w = _as2d(weights)
    out = np.max(w, axis=-1)
    return float(out[0]) if np.ndim(weights) == 1 else out


def count_k(weights, mass: float = 0.90):
    """Ramsauer k: min #tokens whose cumulative mass reaches `mass` (2008.02217)."""
    w = _as2d(weights)
    s = np.sort(w, axis=-1)[:, ::-1]
    csum = np.cumsum(s, axis=-1)
    out = (csum < mass).sum(axis=-1) + 1
    out = np.minimum(out, w.shape[-1])
    return int(out[0]) if np.ndim(weights) == 1 else out


def grad_proxy(weights):
    """max_i p_i(1-p_i): softmax-Jacobian spread. 0 at single, max at metastable (C5)."""
    w = _as2d(weights)
    out = np.max(w * (1.0 - w), axis=-1)
    return float(out[0]) if np.ndim(weights) == 1 else out


def separation(keys, normalize: bool = True):
    """Ramsauer per-pattern Delta_i = x_i.x_i - max_{j!=i} x_i.x_j (key geometry, axis-2).

    Returns array shape (N,). Larger => pattern i is better separated.
    """
    x = np.asarray(keys, dtype=np.float64)
    if normalize:
        x = x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), _EPS, None)
    g = x @ x.T
    self_term = np.diag(g).copy()
    np.fill_diagonal(g, -np.inf)
    nearest = np.max(g, axis=-1)
    return self_term - nearest


def attended_set(weights, mass: float = 0.90):
    """Indices of top tokens covering `mass` of probability (single query, 1D)."""
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(w)[::-1]
    csum = np.cumsum(w[order])
    k = int((csum < mass).sum() + 1)
    return order[:k]


def cluster_separation(weights, keys, mass: float = 0.90, normalize: bool = True):
    """Delta_group: is the *attended set* a coherent cluster isolated from the rest? (axis-2)

    = min within-set similarity  -  max set-to-outside similarity.
    Large  => attended tokens form an isolated cluster (single or metastable).
    0      => attends to everything (no outside) => washed-out averaging.
    """
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(keys, dtype=np.float64)
    if normalize:
        x = x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), _EPS, None)
    idx = attended_set(w, mass)
    inside = set(idx.tolist())
    out = np.array([j for j in range(x.shape[0]) if j not in inside], dtype=int)
    g = x @ x.T
    if len(idx) == 1:
        within = 1.0
    else:
        sub = g[np.ix_(idx, idx)]
        within = float(np.min(sub[np.triu_indices(len(idx), k=1)]))
    if out.size == 0:
        return 0.0
    to_out = float(np.max(g[np.ix_(idx, out)]))
    return within - to_out
