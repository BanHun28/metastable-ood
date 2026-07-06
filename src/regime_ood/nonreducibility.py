"""V1 (C2, load-bearing): is regime reducible to entropy + gradient-norm?

Strong residual form (the only one that survives, since entropy already predicts OOD +8.5%, 2602.13699):
  regress  Delta ~ entropy + grad_norm  ; if residual variance is large AND Delta still
  predicts the target after controlling, regime carries independent signal.

Input: a per-head DataFrame with columns at least: delta, renyi2, grad_norm (+ optional target).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def residual_regression(df: pd.DataFrame, target: str = "delta",
                        controls=("renyi2", "grad_norm")):
    """Regress target ~ controls. Low R^2 => target (Delta) not recoverable from scalars."""
    from sklearn.linear_model import LinearRegression
    X = df[list(controls)].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    reg = LinearRegression().fit(X, y)
    pred = reg.predict(X)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {"r2": r2, "residuals": y - pred, "coef": dict(zip(controls, reg.coef_))}


def partial_correlation(df: pd.DataFrame, x: str, y: str, controls):
    """Partial corr of x and y controlling for `controls` (regress out, corr residuals)."""
    from sklearn.linear_model import LinearRegression
    from scipy.stats import pearsonr
    C = df[list(controls)].to_numpy(dtype=float)
    rx = df[x].to_numpy(float) - LinearRegression().fit(C, df[x]).predict(C)
    ry = df[y].to_numpy(float) - LinearRegression().fit(C, df[y]).predict(C)
    r, p = pearsonr(rx, ry)
    return {"partial_r": float(r), "p": float(p)}


def find_matched_pairs(df: pd.DataFrame, eps_entropy=0.02, eps_grad=0.02,
                       min_delta_gap=0.3, entropy_col="renyi2",
                       grad_col="grad_norm", delta_col="delta", max_pairs=50):
    """Q1/Q2 design: heads with near-equal entropy & grad but very different Delta.

    Their existence is the airtight half of C2 (entropy/grad cannot tell them apart).
    """
    e = df[entropy_col].to_numpy(float)
    g = df[grad_col].to_numpy(float)
    d = df[delta_col].to_numpy(float)
    pairs = []
    n = len(df)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(e[i] - e[j]) <= eps_entropy and abs(g[i] - g[j]) <= eps_grad \
               and abs(d[i] - d[j]) >= min_delta_gap:
                pairs.append((int(df.index[i]), int(df.index[j]), float(abs(d[i] - d[j]))))
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs
