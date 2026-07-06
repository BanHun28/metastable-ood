"""V2 (C3 + C4): metastable heads carry OOD generalization.

A. matched ablation (C3 causal): ablate metastable head vs entropy/grad/layer-matched control;
   metastable removal should hurt OOD disproportionately:  Delta_OOD/Delta_ID larger.
B. pruning compare (C4 label-free): regime-based vs entropy/grad vs DiverseViT oracle (2308.16274),
   at equal sparsity; regime should preserve OOD better with NO target labels.

Model/dataset wiring needs the `models` extra (torch+transformers+datasets) and OOD sets
(ImageNet-C 2510.18358, or domain-transfer QA). Those hooks raise NotImplementedError with a
pointer to notes/design.md so the protocol stays explicit. demo() runs the *metric* on synthetic.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def ablation_asymmetry(id_drop: float, ood_drop: float) -> float:
    """C3 statistic: how much more a head's removal hurts OOD than ID."""
    return ood_drop / (id_drop + 1e-9)


def build_ablation_matrix(head_df: pd.DataFrame, n_per_group=20, seed=0,
                          layer_col="layer", regime_col="regime",
                          entropy_col="renyi2", grad_col="grad_norm"):
    """Pick metastable heads and entropy/grad/layer-matched single+averaging controls."""
    rng = np.random.default_rng(seed)
    meta = head_df[head_df[regime_col] == "metastable"]
    chosen = meta.sample(min(n_per_group, len(meta)), random_state=seed)
    controls = []
    pool = head_df[head_df[regime_col] != "metastable"]
    for _, row in chosen.iterrows():
        cand = pool[pool[layer_col] == row[layer_col]].copy()
        if cand.empty:
            cand = pool.copy()
        cand["dist"] = (cand[entropy_col] - row[entropy_col]).abs() + \
                       (cand[grad_col] - row[grad_col]).abs()
        controls.append(cand.nsmallest(1, "dist"))
    control_df = pd.concat(controls) if controls else pool.head(0)
    return {"metastable": chosen, "matched_control": control_df}


def matched_ablation(model, id_loader, ood_loader, ablation_matrix):
    raise NotImplementedError(
        "Wire a torch model + ID/OOD loaders, ablate heads in each group, "
        "measure ID/OOD drop, compare ablation_asymmetry. See notes/design.md (V2-A)."
    )


def pruning_compare(model, ood_loader, sparsity, methods=("regime", "entropy", "grad", "oracle")):
    raise NotImplementedError(
        "Rank heads by each method, prune to `sparsity`, eval OOD; oracle = DiverseViT "
        "label-dependent upper bound (2308.16274). See notes/design.md (V2-B)."
    )


def demo(seed=0):
    """Illustrate the C3 statistic on a synthetic head table (no model needed)."""
    rng = np.random.default_rng(seed)
    n = 60
    regime = rng.choice(["single", "metastable", "averaging"], size=n)
    # hypothesis baked in only for demo: metastable -> higher OOD/ID asymmetry
    base = {"single": 0.6, "metastable": 2.2, "averaging": 0.9}
    rows = []
    for r in regime:
        idd = abs(rng.normal(0.05, 0.02))
        oodd = idd * (base[r] + rng.normal(0, 0.3))
        rows.append({"regime": r, "id_drop": idd, "ood_drop": oodd,
                     "asym": ablation_asymmetry(idd, oodd)})
    df = pd.DataFrame(rows)
    return df.groupby("regime")["asym"].mean().sort_values(ascending=False)
