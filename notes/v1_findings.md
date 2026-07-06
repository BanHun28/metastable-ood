# V1 findings & open decision (pythia-160m, 12 texts)

## What changed (this round)
- Delta now uses REAL per-head key vectors (pre-rotary content keys, captured via hooks on
  query_key_value / c_attn / k_proj), not hidden-state proxy.
- Metrics aggregated over ALL query positions per head (regime distribution, not last-token point).

## Results
| Delta source            | R^2(delta ~ entropy+grad) | non-reducible? |
|-------------------------|---------------------------|----------------|
| hidden-state proxy      | 0.28                      | yes (72% indep)|
| real per-head keys      | 0.44                      | yes (56% indep)|

C2 non-reducibility HOLDS in both, but is weaker (and measure-dependent) with real keys.
Per-head delta is structured (range -0.27..0.04, std 0.07), not degenerate.

## Pivotal finding: the regime picture is sensitive to the Delta definition
- proxy keys  -> mid layers look heavily metastable (matches Ramsauer's BERT qualitative picture).
- real content keys -> clean metastable is RARE (~1%); depth increases SINGLE/peaked heads
  (layer 11 ~ 100% single). This contradicts the proxy picture.
- Absolute thresholds do NOT transfer synthetic->real (synthetic single delta~0.7; real max delta~0.04).
  Labeling collapses to all-averaging unless thresholds are recalibrated per model (data-driven q66).

## Open decision (gates C2/C3 validity) — must resolve before V2
Which key geometry defines Delta on real models?
  (a) pre-rotary content keys (current)   - position-invariant, but barely cosine-separated.
  (b) post-rotary logit-space (q.k)       - exactly what softmax uses; mixes query+position.
  (c) hidden-state proxy                  - general but not the actual key space.
Action: re-run V0 calibration IN THE SAME Delta-space chosen for V1/V2 (instrument must be
calibrated where it is used), then re-decide thresholds data-drivenly. Do not trust the
3-way labels until this is fixed; the CONTINUOUS delta + R^2 are the trustworthy V1 outputs.

---
## RESOLUTION (V1c, data-calibrated thresholds in D2 space)
"metastable rare ~1%" was a THRESHOLD ARTIFACT (transplanted synthetic absolute threshold).
Calibrating in D2 space via GMM+BIC on the real (k_eff, delta) plane:
- BIC prefers 3-4 modes (not 1) -> real structure exists.
- regime mix: averaging 38% / single 32% / metastable 30%  => metastable is NOT rare.
- depth structure: layers 0-2 averaging; layers 5-7 metastable (L7 ~83%); layers 8-11 single (~75-83%).
  i.e. metastable concentrates in MIDDLE layers, single in UPPER layers.
Artifacts: results/calibrated_thresholds.json, results/v1c_plane.png

Caveats (honest):
- thresholds are model-relative (calibrated on this model's distribution).
- single vs metastable centroids have nearly identical delta (~0); they differ mainly in k_eff.
  Absolute separation is weak everywhere -> not the crisp clusters of idealized Hopfield.
- 4-mode BIC + twin averaging modes hint the structure may be continuum-ish, not 3 crisp classes.

Implication for C3: metastable heads DO exist (~30%, mid-layer) -> testable in V2.
Open: is regime 3 discrete classes or a continuum? (revisit if V2 needs hard labels)

---
## SCALE CHECK (V1d: pythia-160m / 410m / 1b) — discrete regime is NOT robust
metastable fraction: 160m=30% , 410m=0% , 1b=22%  -> NO stable pattern across scale.
Mechanism: single-vs-metastable hinges on an arbitrary k_eff=1.5 cut applied to "separated"
modes whose delta are all near-zero or negative and model-relative (median). The separated-mode
k_eff values are [1.86,1.12] / [1.29,1.19] / [5.05,1.34] -> metastable label flips on noise.
"Separated" itself uses each model's median delta, which is often NEGATIVE (real content keys are
barely cosine-clustered). So absolute separation is weak everywhere.

ROBUST facts that survive: (a) two continuous axes (k_eff, delta) carry real structure;
(b) heads PEAK with depth (k_eff falls: early=spread/averaging, late=concentrated) consistently.
FRAGILE: the discrete 3-class carving, and "metastable as a populated class" specifically.

IMPLICATION (important for C3): the DISCRETE "metastable head" category — central to C3 as
written — is not scale-robust. Recommended reframe BEFORE V2:
  - treat regime CONTINUOUSLY: a metastability score m(head) from (k_eff, delta), not 3 boxes;
  - test C3 as "does higher metastability score predict larger OOD contribution?" (continuous),
    which avoids arbitrary thresholds and is robust to the labeling fragility found here.
Alternatively reconsider whether cosine-delta on content keys captures 'separation' at all,
given it is ~0/negative everywhere.

---
## UNRESOLVED methodology items (verified against papers, 2026-06-05)
1. grad proxy is NOT the literature gradient-importance.
   - ours: grad_proxy = max_i p_i(1-p_i)  (forward-only; max diagonal of softmax Jacobian).
   - literature (HIES 2510.13832): HIS_h = E[|<grad_{A_h} L, A_h>|]  (needs BACKPROP on loss).
   - impact: C2 controls for a homemade proxy, not the real gradient-importance.
     STRICT C2 must re-run with true HIS (backprop). OPEN.
2. per-head aggregation = OUR choice, not from papers.
   - entropy paper (2602.13699) averages over TOKENS/positions within a section (eq 5) -> we match.
   - BUT it keeps per-EXAMPLE values for the classifier; it does NOT average over texts into one
     head value. Our "per-head mean over texts" is our analysis choice (justified by reliability
     ICC~0.88), to be stated explicitly in the paper. Alternative: summarize by DISTRIBUTION, not mean.
3. confirmed OK: 2-Renyi entropy formula = eq (4) exactly; position-averaging is paper-backed.

---
## C2 CLOSED with real gradient importance (V1g, pythia-160m, 144 heads)
HIS_real = |token-averaged <dL/dA_h, A_h>|  (LM CE loss, backprop; retain_grad on out.attentions works).
R2(delta ~ controls):  entropy=0.499 | +grad_proxy(old)=0.503 | +HIS_real(real)=0.535 | +both=0.545
=> Delta stays ~46% INDEPENDENT even controlling for entropy + REAL gradient importance.
   "Delta is just gradient-importance in disguise" -> REFUTED. C2 has real substance.
Notes: (a) entropy is the dominant control; gradient (real or proxy) adds ~+0.04 only, so C2 is
effectively "delta not reducible to ENTROPY". (b) corr(his_real, grad_proxy)=+0.58 (my old proxy
was a rough stand-in but the conclusion is robust to using either). (c) still pythia-160m only;
confirm on 410m/1b. (d) delta still small/often-negative -> independence (C2) holds, but the
discrete "separated cluster / metastable class" geometry (C3 framing) remains weak.
STATUS: C2 = reliable, ~half-independent continuous feature -> safe foundation for V2 (continuous).

---
## C2 confirmed ACROSS SCALE (V1h, pythia 160m/410m/1b; real HIS control)
R2(delta ~ entropy + HIS_real):  160m=0.535 | 410m=0.368 | 1b=0.175  -> C2 STRENGTHENS with scale
(at 1b, delta is ~82% independent of entropy + real gradient importance).
Critical: at 1b the OLD proxy gives R2=0.609 (looks reducible) while REAL HIS gives 0.175 ->
the forward proxy was actively MISLEADING; switching to true HIS (backprop) was essential.
delta_mean more negative with scale (-0.10, -0.23): C3 "separated-cluster" geometry stays weak
even as C2 independence grows.
CAVEAT: reliability (ICC) was checked only at 160m (0.88). The growing independence at scale is
trustworthy only if delta stays SIGNAL at 1b -> reliability-at-scale UNCHECKED.
TODO(running, bg): cross-FAMILY confirm on SmolLM2-1.7B (Llama arch) + Qwen2.5-1.5B (Qwen arch, GQA),
since the entropy/HIS papers used Qwen3/Llama/BERT, not pythia. v1h_crossmodel_summary.csv.

---
## Cross-FAMILY confirm (V1h, SmolLM2-1.7B = Llama arch; Qwen2.5 pending download)
SmolLM2-1.7B: R2(delta~entropy)=0.516, +REAL HIS=0.518 (adds ~0), +proxy=0.853 (misleading), delta_mean=-0.40.
=> C2 holds on a LLAMA-architecture model too (the entropy paper's own family): delta ~48% independent
   of entropy + real gradient importance; the forward proxy again inflates R2 (0.85) and would mislead.
CONSOLIDATED C2 (4 models, 2 architectures GPTNeoX+Llama):
  R2(delta~ent+realHIS): 160m .535 | 410m .368 | 1b .175 | SmolLM2-1.7B .518  -> 46-82% INDEPENDENT, always.
  proxy ALWAYS inflates R2 (.50/.43/.61/.85) -> real HIS (backprop) was essential everywhere.
CORRECTION: independence does NOT cleanly track scale across families (pythia-1b .175 but SmolLM-1.7B .518);
  better stated as "robustly substantial (46-82%) across models", not "monotonically grows with scale".
  delta_mean negative across ALL models -> C3 "separated-cluster" geometry weak everywhere (unchanged).

---
## C2 FINAL: 5 models, 3 architectures (V1h complete; Qwen2.5-1.5B added)
Qwen2.5-1.5B (GQA): R2(delta~entropy)=0.333, +REAL HIS=0.350, +proxy=0.695, delta_mean=-0.484. GQA hook OK.
FULL TABLE R2(delta~ent+realHIS) [independence]:
  pythia-160m .535 [46%] | pythia-410m .368 [63%] | pythia-1b .175 [82%]
  SmolLM2-1.7B(Llama) .518 [48%] | Qwen2.5-1.5B(Qwen/GQA) .350 [65%]
VERDICT: C2 holds across GPTNeoX + Llama + Qwen (the entropy/HIS papers' own families). delta is a
reliable, 46-82%-independent continuous feature; the forward proxy ALWAYS inflates R2 (0.50-0.85) and
would mislead -> real HIS (backprop) essential. delta_mean negative in ALL models -> C3 discrete
"separated-cluster" framing weak everywhere. C2 = CLOSED. Remaining: reliability checked at 160m only.
NEXT: V2 must test the CONTINUOUS delta-score vs OOD (not a discrete metastable class).
