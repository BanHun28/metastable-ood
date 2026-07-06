# DECISION: Delta = content-key cosine (D2). 2026-06-05

## Comparison (same heads, pythia-160m, 12 texts, aggregated over all query positions)
| Delta def        | synthetic V0 ordering | R^2(~entropy+grad) | structured? | verdict |
|------------------|-----------------------|--------------------|-------------|---------|
| D1 proxy-cos     | (n/a; = D2 on synth)  | 0.83  (REDUNDANT)  | yes         | REJECT  |
| D2 content-cos   | single>meta>avg  OK   | 0.44  (independent)| yes (std .07)| **PICK**|
| D3 content-raw   | ordering FAILS        | 0.64               | pathological (std 2e4) | REJECT |

## Why
- D3 (raw dot, magnitude-aware): fails to separate the KNOWN synthetic regimes
  (single has lower raw Delta than metastable; magnitude dominates) + pathological scale. Out.
- D1 (hidden-state proxy): R^2=0.83 -> Delta is mostly RECOVERABLE from entropy+grad,
  i.e. NOT an independent axis. Using the proxy would falsely sink C2. Out.
- D2 (real per-head content keys, cosine): only definition that (i) separates synthetic regimes,
  (ii) is structured, (iii) is most independent of scalars (R^2=0.44). PICK.

## Important sub-finding (corrects earlier number)
The earlier proxy R^2=0.28 was a LAST-TOKEN-ONLY artifact. With robust aggregation over all
query positions, the proxy Delta becomes redundant (0.83). => measuring Delta on REAL content
keys (not hidden states) is NECESSARY for C2 to mean anything. The pipeline (extract.py) already
defaults to D2 (cluster_separation on real per-head keys, normalize=True).

## Resolved (V1c)
Thresholds calibrated in D2 space (GMM+BIC). metastable NOT rare (~30%, mid-layer);
single dominates upper layers. See notes/v1_findings.md RESOLUTION. Labels are model-relative.

## Still open (next)
Threshold calibration in D2 space: synthetic cosine Delta ~0.6-0.7, real content-key cosine
Delta std ~0.07 (different scale). The 3-way LABELS need data-driven thresholds on real Delta.
Under a provisional q66 split, clean metastable looked rare and depth increased single-peaked
heads -- must confirm with calibrated thresholds before reading this as evidence about C3.
