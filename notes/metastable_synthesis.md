# Metastable: unified definition across papers + measurement decision

## Three papers, three faces of the SAME phenomenon
1. Ramsauer 2008.02217 (SPATIAL): metastable = fixed point at the MEAN of a few mutually-similar,
   well-separated patterns. Three cases by separation: (a) not separated -> global average; (b) well
   separated -> single pattern; (c) some similar + separated -> metastable (average of the subset).
   - size of metastable = k = min #softmax values summing to 0.90  (== our count_k; ~ top-p idea).
   - beta controls HOW MANY patterns are averaged (small beta -> larger metastable).
   - KEY: Ramsauer says real BERT heads are PREDOMINANTLY metastable, graded into 4 size-classes
     (I-IV by k). => metastable is a CONTINUUM of averaging-size, not a clean discrete class.
     (This vindicates our "discrete label is fuzzy/unstable" finding — matches the paper's own view.)

2. Intrinsic Forgetting 2605.27975 (ENERGY/SHAPE): metastable = broad, low-energy basin (cluster);
   single/outlier = sharp, high-energy basin. Broad basin = robust to task shift (less forgetting),
   linked to flat-minima -> OOD generalization. BUT robustness needs within-cluster cosine 0<c<1;
   at c=0 it vanishes, c<0 it reverses. (Our measured delta ~ 0/negative sits in this dead zone.)

3. Dynamic Metastability 2410.06833 (TEMPORAL): layers = time; tokens collapse to ONE cluster only
   in infinite time, but stay TRAPPED near several clusters for exponentially long. metastable =
   "stuck on a flat (gradient ~ 0) plateau for a long time" (Otto-Reznikoff). Single cluster =
   over-smoothing = BAD (loss of expressivity); staying multi-cluster = GOOD (desideratum).

## Unification
metastable = "average of a few similar things" (Ramsauer, shape)
           = "broad flat low-energy basin" (Forgetting, energy)
           = "trapped on a flat plateau for long" (Dynamic, time)
All three = the SAME object: a flat, stable, multi-element intermediate state.

## Implication for our project (resolves earlier worries)
- "delta is weak so metastable is fuzzy" was measuring only ONE face (Ramsauer separation, c~0 dead
  zone). The energy/time face says: measure FLATNESS, not cluster-separation delta.
- Discrete metastable class is NOT how the papers see it either (Ramsauer: continuum of k). So our
  CONTINUOUS reframe is faithful, not a compromise.

## MEASUREMENT DECISION (for V2-style test)
Measure per-head "flatness" = how little the output changes under a small input perturbation.
  - method 1 (perturbation): jitter query/key, measure output change. SAFER (captures key geometry
    beyond mere spread). Forgetting paper uses this (their eq 84).
  - method 2 (Jacobian/variance): Ramsauer J = beta * Var_p[x]; but variance ~ k_eff ~ entropy ->
    RISK of just re-measuring entropy (our "unfavorable point B").
THE TEST: flatness(perturbation) MINUS the part explained by entropy -> does the RESIDUAL predict OOD?
  residual predicts OOD -> flatness is real signal beyond entropy (hypothesis revived).
  no residual -> flatness == entropy (point B confirmed; C3 in trouble).

## Two "unfavorable points" restated
A. our delta (cluster cohesion) sits at c~0 dead zone -> can't discriminate robust heads. (measurement)
B. the OOD-carrying quantity (broad basin) may reduce to entropy/spread (axis-1), not our delta. (core)
=> the perturbation-flatness + entropy-residual test is designed to settle B.

---
## V1i RESULT: flatness (basin curvature) is a BETTER axis-2 than delta (pythia-160m, 144 heads)
Measured per-head sharpness = curvature of Hopfield energy under small query perturbation.
- reliability (split-half SB): entropy 0.995 | delta 0.991 | sharpness 0.985  -> all SIGNAL.
- R2(sharpness ~ entropy) = 0.093  -> flatness is ~91% INDEPENDENT of entropy (vs delta ~50%).
- corr(sharpness, delta)=+0.28 (related but distinct); delta alone explains only 8% of sharpness.
KEY: sharpness ~ 1 - beta*Var_p[Kx] = the softmax-weighted KEY COVARIANCE = exactly Ramsauer's
Jacobian J = beta*Var_p[x], the theory-central quantity governing metastability. So flatness is
(i) reliable, (ii) ~independent of entropy, (iii) theory-central, (iv) defined even at c~0 (avoids
the delta dead-zone / unfavorable point A).
=> Adopt FLATNESS (basin curvature / weighted key covariance) as the primary axis-2 feature for V2,
   keep delta as secondary. Strong pushback against unfavorable point B (OOD != just entropy).
STILL OPEN (the decisive C3 test): does flatness predict OOD BEYOND entropy? needs V2 (OOD data).
Caveats: pythia-160m only; sharpness range narrow (0.84-1.0, dominated by 0.5||x||^2 term) but the
reliable variation is the signal. Confirm reliability+independence on 410m/1b/Llama/Qwen next.

---
## V1j: flatness confirmed across 5 models / 3 architectures
rel_sharp (split-half): 160m .985 | 410m .987 | 1b .99 | SmolLM2 .986 | Qwen2.5 .99  -> SIGNAL everywhere.
R2(sharpness~entropy):  .09 | .29 | .19 | .24 | .49  -> 51-91% INDEPENDENT of entropy, always substantial.
corr(sharpness, delta): .28 | .57 | .76 | .81 | .66  -> flatness & delta converge at scale (same axis-2).
flatness vs delta independence: flatness more independent in 160m/410m/SmolLM, ~tied at 1b, delta more at Qwen.
DECISION: flatness = primary axis-2 feature for V2 (reliable, entropy-independent, theory-central
[Ramsauer J=beta*Var_p], avoids c~0 dead zone); delta = secondary/corroborating.
ALL of C1/C2 groundwork now done. The ONE remaining decisive question = C3 (V2):
does axis-2 (flatness/delta) predict OOD contribution BEYOND entropy? Needs real OOD + ablation.
