"""Map (k_eff, Delta_group) -> retrieval regime. Two axes by design (C1/C2).

k_eff distinguishes single (~1) vs metastable (few) vs averaging (many).
Delta_group distinguishes a *separated cluster* (single/metastable) vs washed-out (averaging).
Neither axis alone separates all three -> both are needed (this is the C2 argument).
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import numpy as np


class Regime(str, Enum):
    SINGLE = "single"
    METASTABLE = "metastable"
    AVERAGING = "averaging"


@dataclass
class Thresholds:
    k_single_max: float = 1.5   # k_eff <= this  -> single-ish
    k_meta_max: float = 6.0     # < k_meta_max   -> few (metastable candidate)
    delta_sep: float = 0.10     # Delta_group >= this -> separated cluster


def classify(k_eff_val: float, delta_group: float, th: "Thresholds | None" = None) -> Regime:
    """Single query -> regime.

    single     : k_eff ~ 1   and separated   (locks one pattern)
    metastable : k_eff few    and separated   (separated *cluster*, averaged)
    averaging  : k_eff large   or not separated (washed-out mean)
    """
    th = th or Thresholds()
    separated = delta_group >= th.delta_sep
    if k_eff_val <= th.k_single_max and separated:
        return Regime.SINGLE
    if k_eff_val <= th.k_meta_max and separated:
        return Regime.METASTABLE
    return Regime.AVERAGING


def classify_arrays(k_eff_arr, delta_arr, th: "Thresholds | None" = None):
    """Vectorized classify over many queries -> np.array of regime strings."""
    k = np.asarray(k_eff_arr, dtype=np.float64).ravel()
    d = np.asarray(delta_arr, dtype=np.float64).ravel()
    return np.array([classify(float(ki), float(di), th).value for ki, di in zip(k, d)])


def regime_distribution(labels):
    """Counts per regime over a head's query cloud (the *distribution*, not a point)."""
    labels = np.asarray(labels)
    return {r.value: int(np.sum(labels == r.value)) for r in Regime}


def dominant_regime(labels) -> Regime:
    dist = regime_distribution(labels)
    return Regime(max(dist, key=dist.get))
