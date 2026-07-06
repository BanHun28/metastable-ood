# V2 Design — does axis-2 (flatness/Δ) predict OOD BEYOND entropy?

THE one decisive test for C3. C1 (instrument) and C2 (non-reducibility) are closed:
flatness and Δ are reliable (split-half ~0.99) and 46-91% independent of entropy + real gradient
importance across 5 models / 3 architectures. What remains: does this independent axis-2 signal
actually carry OOD generalization, OVER AND ABOVE what entropy already provides (+8.5% AUROC,
Head-Entropy paper 2602.13699 Table 4)?

## Framing (follows Head-Entropy 2602.13699, NOT ablation)
Predict per-EXAMPLE answer correctness from per-head features via a small logistic regression;
test cross-dataset (train on one, eval on others) = the paper's OOD protocol. Our contribution is
the ENTROPY-RESIDUAL: does adding flatness/Δ to entropy raise OOD AUROC?

## 1. Models  (3B feasible: 48GB, MPS confirmed; fwd 3.1s, gen 10tok 2.8s, no NaN, q/k hook OK)
- Primary:   Qwen2.5-3B  (open, Qwen family = paper's family; GQA 16h/2kv, 36 layers)
- Secondary: Qwen2.5-1.5B (already cached) for a scale point
- Optional:  Llama-3.2-3B if HF token available (paper's exact model)
- Device: mps, dtype float32, attn_implementation="eager", output_attentions=True.

## 2. Benchmark / OOD setting  (cross-dataset, paper-aligned)
Use MULTIPLE-CHOICE QA so correctness is trivial to grade (argmax over option log-probs; no
generation parsing). Candidate datasets (3 domains => real shift):
  - MMLU subsets (e.g. high_school_* vs college_* vs professional_*) — domain shift within MCQA
  - or ARC-easy / OpenBookQA / MedMCQA-style — different sources
Decision: start with MMLU 3 distinct subject-clusters (STEM / humanities / medical) as the three
"datasets". Train correctness-predictor on one cluster, evaluate on the other two (OOD), like the
paper's TriviaQA/HotpotQA/MedMCQA cross-eval.
Scoring (label): for each question, score = logprob of each option continuation; predicted = argmax;
label = (predicted == gold). Gives a clean binary correctness label per example WITHOUT free
generation. (Keeps it fast and unambiguous.)
N per dataset: start ~300-500 questions (feasible on MPS); scale up if signal is borderline.

## 3. Per-head features (per EXAMPLE, aggregated over question/context tokens — paper does this)
For each (layer, head): entropy (renyi2), flatness (basin curvature = 1 - beta*Var_p[Kx]),
Δ (cluster_separation), and as controls k_eff, grad (real HIS optional/expensive).
Aggregation: mean over question/context token positions (paper uses question tokens; supports
"pre-generation" prediction). Feature vector per example = concat over all heads (like the paper's
H vector), or a reduced set; use L1-regularized logistic regression (paper's choice).

## 4. The test (entropy-residual)
Compare OOD AUROC of correctness predictors built from:
  (a) entropy alone            <- the baseline to beat (paper's +8.5% lives here)
  (b) flatness alone
  (c) Δ alone
  (d) entropy + flatness       <- KEY: does flatness ADD over entropy?
  (e) entropy + flatness + Δ
Same train/eval splits, same regularization, multiple seeds. Report ID and OOD AUROC for each.

## 5. Pass / fail criteria (DEFINED IN ADVANCE)
- STRONG PASS (C3 supported): (d) OOD AUROC > (a) by a margin that holds across >=2 cross-dataset
  splits and >=2 models, with the flatness coefficient stable/nonzero under L1. i.e. flatness gives
  a real entropy-residual OOD gain.
- WEAK/PARTIAL: (d) > (a) on some splits/models but not robustly -> axis-2 helps conditionally.
- FAIL (point B confirmed): (d) ~ (a) (flatness adds ~0 over entropy) AND (b)/(c) alone <= (a).
  -> flatness is independent (C2) but OOD-irrelevant; honest negative result for C3.
Decide the numeric margin after seeing (a)'s variance across seeds (don't hand-pick post hoc).

## 6. Controls / threats
- Entropy must be the SAME renyi2 we validated (paper eq 4); aggregate over question tokens.
- Reliability of flatness at 3B: confirm split-half ~0.99 holds before trusting residual.
- U-Hop separation: our shift is REAL cross-domain (not synthetic), so a flatness gain can't be
  dismissed as the synthetic memory-confusion U-Hop removes.
- Backup/suppression heads (2601.04398): ablation-style confounds avoided by using PREDICTION
  (no head removal) — a plus of the paper-aligned framing.
- Multiple-choice scoring removes generation/parsing noise from the label.

## Feasibility checkpoints (do BEFORE full run)
F1. small model can actually answer some MCQA above chance (else labels degenerate) — verify on
    Qwen2.5-3B with ~50 MMLU questions; need accuracy meaningfully > 25% (4-way chance).
F2. flatness reliable at 3B (split-half on a few texts).
F3. one full mini-pipeline (1 train cluster -> 1 OOD cluster, ~200 q) end-to-end before scaling.

## Status: DESIGN DRAFT. Next = F1 feasibility (does Qwen2.5-3B beat chance on MMLU MCQA?).

---
## ALIGNMENT TO HEAD-ENTROPY PAPER (2602.13699) — verified procedure
Their Method 1 (the skeleton we replicate, ADDING flatness/Δ as extra features):
  for each example: generate answer y_hat + get attention A (m heads x T x T);
  per head k, token t: entropy H (renyi2, their eq4); average over SECTION tokens (eq5) -> H_bar_k;
  feature vector H_bar_i in R^m; label z_i = 1[answer correct]; train L1 logistic regression.
Datasets (their exact 3): TriviaQA (general, answer NOT in context), HotpotQA (multi-hop, answer in
  long context), MedMCQA (biomedical multiple-choice). Train 50k, eval on validation split.
Label: after GENERATION, binary via exact-match AND F1>0.5 (TriviaQA/HotpotQA); MedMCQA is MCQA.
Hyperparams (their ablation-confirmed): L1 logistic, regularization c=0.1, lambda default 1,
  near-greedy decoding temp<0.001. Metrics: AUROC (+ ECE 30 bins, bootstrap CI B=1000).
Sections: features averaged separately over QUESTION vs ANSWER tokens; pre-generation = question only.
KEY accuracy facts (their Table 1) that DE-RISK our label-degeneracy worry:
  at 3B, exact-match accuracy is ~0.17-0.43 (Qwen3-1.7B TriviaQA .33, Llama-3.2-3B .34, MedMCQA .43)
  => both correct & incorrect classes well-populated at 3B. The small-model worry is resolved at 3B.

## REVISED DECISIONS (supersede earlier draft where conflicting)
- Models: keep Qwen2.5-3B primary (open). Note paper used Qwen3 (not 2.5) + Llama-3.2-3B; if HF token
  available, add Llama-3.2-3B to match exactly. Qwen2.5-3B is the closest open stand-in.
- Datasets: ADOPT the paper's 3 (TriviaQA/HotpotQA/MedMCQA) for maximal comparability, IF generation+
  grading is feasible on MPS. Fallback if too slow: MedMCQA + 1-2 other MCQA (argmax-logprob grading,
  no free generation) — lighter but weaker cross-domain story. DECIDE after F-checks below.
- Label: follow paper (generate; exact-match/F1>0.5). For MCQA also allow argmax-logprob.
- Classifier: L1 logistic, c=0.1, to match paper exactly.
- Feature sections: aggregate over QUESTION tokens (enables pre-generation comparison to their Table 5/6).
- The test (unchanged): OOD AUROC of entropy vs entropy+flatness(+Δ), cross-dataset (train 1, eval others).

## REVISED FEASIBILITY CHECKS (MPS, do when GPU free)
F1. Generation throughput: time to generate+grade ~50 questions on Qwen2.5-3B (decide gen vs MCQA-only).
F2. Label balance: accuracy not at 0/1 extreme on each dataset (paper sees .17-.43 at 3B -> expect OK).
F3. flatness reliable at 3B (split-half ~0.99).
F4. mini end-to-end: train on 1 dataset (~300 ex), eval OOD on another; entropy AUROC sane (~paper).

---
## F1 RESULT (Qwen2.5-3B, MPS) — PASS
load 8s; forward+attn short/long/mcqa = 0.87/1.49/0.29s (no NaN); gen 8tok = 0.18/1.21/0.16s
(answers 'paris'/'north'/'B' all correct); MCQA argmax-logprob grading 0.79s/4opts (picks Heart, correct).
=> per-example forward+gen ~1-3s -> a few hundred Q per dataset = ~10-30 min. Generation grading is
   feasible. DECISION: paper-style generation grading for TriviaQA/HotpotQA + argmax-logprob for MedMCQA.
Next: F2 label balance on small real samples.

## F2 RESULT (Qwen2.5-3B label balance) — PASS
TriviaQA acc 0.23 (9/40), HotpotQA 0.45 (18/40), MedMCQA 0.28 (11/40). All in [0.1,0.9] => both
correct/incorrect classes well-populated (matches paper's 3B accuracy .17-.43). Label degeneracy
worry fully resolved at 3B. Grading: substring-match for gen datasets, argmax-logprob for MedMCQA.

## F3 RESULT (flatness reliable at 3B, real QA question tokens) — PASS
20 TriviaQA prompts x 576 heads in 89s. split-half SB: sharpness 0.994, delta 0.996, entropy 0.996.
R2(sharpness~entropy)=0.374 (63% independent). corr(sharp,delta)=+0.747 (axis-2 convergence at scale).
=> flatness is reliable + entropy-independent at 3B on real QA inputs. Ready as V2 feature.

## F4 RESULT (mini pipeline, N=120/dataset) — PIPELINE PASS, signal INCONCLUSIVE
trivia acc .23 (530s), medmcqa acc .25 (676s) -> ~5s/example.
trivia->medmcqa OOD AUROC: entropy .536 | flatness .604 | delta .508 | ent+flat .617 | ent+flat+delta .575
medmcqa->trivia: entropy .465 | ent+flat .472
READING:
- pipeline works end-to-end (gen+grade+features+L1+cross-dataset AUROC). V2 = scale up only.
- ENCOURAGING: in trivia->medmcqa, flatness (.604) and ent+flat (.617) BEAT entropy-alone (.536) =
  the hypothesis direction (flatness adds OOD signal beyond entropy).
- BUT INCONCLUSIVE: all AUROCs ~0.5 (paper's entropy OOD is .76); reverse direction ~chance (.47);
  N=120, single seed, no bootstrap CI. .617 vs .536 may be noise. Asymmetry = not yet robust.
CAVEAT for full V2: ~5s/example -> thousands of examples = several hours; budget accordingly.
NEXT (full V2): larger N (>=500-1000/dataset), all 3 datasets, both directions, multiple seeds +
bootstrap CI, also Qwen2.5-1.5B for a 2nd model. Pre-set margin from entropy's seed variance.

---
## B (pre-V2 tuning) — DECISIONS LOCKED
### B1 profile: sharpness perturbation loop = 80% of cost (3.21s/example of ~4s).
### B2: ANALYTIC sharpness replaces it. flatness = 1 - (beta/d)*tr(weighted key covariance)
    = 1 - (beta/d) * sum_i p_i ||k_i - kbar_p||^2  (exact mean directional curvature; kbar_p=weighted mean key).
  - 9x faster (20 prompts: 89s->10s), reliability HIGHER (SB 0.997 vs 0.994), R2(~entropy)=0.375 (same),
    corr(sharp,delta)=+0.747 (same). => adopt analytic for full V2. Per-example now ~0.8s.
### Full V2 protocol (locked):
  - Models: Qwen2.5-3B (primary) + Qwen2.5-1.5B (2nd).
  - Datasets: TriviaQA / HotpotQA / MedMCQA, N=600 each. Grading: substring (gen) / argmax-logprob (MedMCQA).
  - Features: per-head entropy(renyi2) + flatness(analytic) + delta, averaged over QUESTION tokens.
  - Classifier: L1 logistic, C=0.1, StandardScaler. 5 train-seeds.
  - Eval: ALL 6 cross-dataset directions (report ID too). AUROC + bootstrap CI (B=1000).
  - Compare: entropy | flatness | delta | ent+flat | ent+flat+delta.
  - PASS rule (pre-registered): (ent+flat) - (ent) > entropy's seed std AND bootstrap CI excludes 0,
    holding in >=2 directions AND >=2 models, with stable nonzero flatness L1 coef. Else FAIL/partial.
  - Budget: ~0.8s/example x 600 x 3 x 2 ~= 1.4h compute (plus dataset downloads).

---
## V2 RESULT @N=600 = INCONCLUSIVE (underpowered), and RERUN PLAN (cross-reviewed 2026-06-08)

### What happened
Ran full N=600 x 6 jobs. entropy OOD AUROC ~0.54 (paper 2602.13699 = 0.76) -> "flatness residual"
test had no power. Pre-registered verdict: STRONG PASS NOT met (3B 1/6 dirs, 1.5B 0/6).
NOT a clean point-B confirmation -> baseline was dead, so a ~0 residual is not evidence.

### Free diagnostics on the N=600 parquets (the reason it's underpowered, not negative)
- ID (within-dataset, 70/30) entropy AUROC: trivia 0.74, hotpot 0.63, medmcqa 0.50 (both models).
  => features DO carry correctness signal (trivia ~= paper's 0.76). OOD collapse = GENERALIZATION GAP
     (p=576 head-feats >> n=600 -> overfit), not absent signal. N is the lever.
- CI-bug fix (v2_analyze.py) revealed 2 directions (1.5B) with SIGNIFICANT HARM (ent+flat < entropy,
  CI fully negative) -> overfitting confirmed.
- Signal is HEAD-SPECIFIC (key finding, supports the thesis): layer-pooling drops even ID AUROC
  (trivia 0.74->0.64, hotpot 0.63->0.59), and L1 selects only 9-43 of 576 heads (layers 7,12,14,19,29,34).
  Averaging heads within a layer cancels the few discriminative ones -> pooling is the WRONG knob.

### GATE (philosophy unchanged): recover entropy OOD to ~0.65-0.76 FIRST. Don't judge flatness until baseline lives.

### FIXES (apply in order; one effect at a time on the ANALYSIS side)
0. [DONE] v2_analyze.py CI label: negative-only CI mislabeled "includes 0". Now PASS=lo>0, HARM=hi<0.
1. N: 600 -> ~5000 (>=5-10x p). PRIMARY lever. (analysis can subsample to show the N-curve.)
2. Grading: trivia/hotpot substring -> exact-match + F1>0.5 (paper). medmcqa keeps argmax-logprob.
   To isolate the grading effect for free, store BOTH labels (old substring + new exact/F1) as columns.
3. medmcqa = INVESTIGATED -> EXCLUDE from headline. (scratch_medmcqa_probe.py, results/scratch_medmcqa_probe_1.5B.txt)
   ROOT CAUSE (v2_extract.py:122-131): scores each option as MEAN logprob of the option text appended to
   an independent prompt -> the model never sees the 4 choices together, not lettered MMLU format.
   acc=0.31 (~chance 0.25) => labels are near-random; f2_label_balance.py shares the same flaw.
   RE-SCORE TEST (1.5B, validation[:600], features row-matched, agree=1.000): 
     v0 mean-logprob acc .310 / entropy ID AUROC .557 ; v1 sum-logprob .297 / .518 ;
     v2 lettered A/B/C/D (MMLU) acc .453 / entropy ID AUROC .503 (chance).
   => v0's .557 was a spurious stat on garbage labels; proper scoring (v2) answers better but entropy
      carries NO correctness signal for medmcqa (.503 vs trivia .735 / hotpot .618).
   CAVEAT: v2 AUROC is a PROXY (features from non-lettered prompt, labels from lettered) -> a true test
   needs RE-EXTRACTING features under the lettered prompt; no evidence it would pay off.
   DECISION: drop medmcqa; HEADLINE OOD = trivia<->hotpot (2 dirs x 2 models = 4 tests, both endpoints
   have real ID signal). Revisit medmcqa only with full lettered re-extraction if ever justified.
4. DROP layer-pooling: reason (b) head-specific signal CONFIRMED VIA MECHANISM (not impl bug, not just
   "AUROC dropped"). Evidence (trivia 3B, per-head Pearson corr(entropy_head, correctness)):
   - 231/576 heads significant (p<0.05), split +81 / -150 -> heads genuinely disagree in SIGN.
   - 22 of 36 layers contain BOTH significant +heads AND -heads; in ALL 22, the layer-mean |r| is well
     below the layer's best single head |r| (e.g. L14 pooled .141 vs best .252; L7 .035 vs .194;
     L34 .051 vs .227) -> averaging within a layer CANCELS opposite-sign heads. This is raw per-head
     correlation (no pooling code involved), so it rules out (a) an implementation bug.
   - SCIENTIFIC UPSHOT (supports the thesis): some heads' high entropy -> correct, others' -> wrong;
     the signal is head-localized, which is exactly why a per-head representation is required.
   Instead of pooling: keep per-head, regularize with smaller L1 C (~0.03), and RECORD nonzero heads
   (count + layer locations) as the "which heads carry OOD" evidence = regularization-as-discovery-tool.
5. answer-token features: NOT this run (isolate baseline recovery; if added later, do a SEPARATE run).

### EXTRACTION OPTIMIZATION (makes large-N feasible: ~31h -> ~11h; do BEFORE the big run)
- vectorize the per-head feature loop (layers x heads x positions); cluster_separation gram = idx-only
  (rows of the attended set, not full NxN) - this is the hotpot cost (12s/ex) and the GPU-starve cause.
- VALIDATE before trusting: re-extract a few N=600 prompts with optimized code; require
  corr(old_feature, new_feature) >= 0.999 (NOT bit-equality - float reorder is normal) AND split-half
  SB still ~0.99 (F3/B2). Only then run full N~5000.
- COMPUTE: hotpot dominates (12s/ex even optimized ~3s). Budget overnight; consider asymmetric N
  (trivia 5000 cheap @1s/ex, hotpot 2500-3000).

### point-B confirmation condition (unchanged)
Confirm "axis-2 is OOD-useless (B)" ONLY IF entropy OOD ~0.76 is reproduced AND flatness still adds ~0.
A ~0 residual on a dead baseline is NOT evidence.

### PASS RULE redefined for the 2-dataset (trivia<->hotpot) setup -- pre-registered, lock BEFORE N=5000
With medmcqa dropped there are only 2 directions x 2 models = 4 tests, so the old ">=2 directions x 2
models" would demand 4/4 (brittle: one noisy direction kills it). Replace with a tiered rule:
- STRONG PASS: Δ(ent+flat-ent)>0 with 95% CI excluding 0 in BOTH directions AND BOTH models (4/4).
- PASS (model-replicated): the SAME direction passes (Δ>0, CI excl 0) in BOTH models, and the OTHER
  direction shows no significant HARM (CI not fully negative). i.e. a real effect that replicates across
  models in at least one transfer direction. THIS is the intended bar (4/4 is too strict for 2 dirs).
- PARTIAL: >=1 test passes, none show significant HARM.
- FAIL/point-B: mean Δ ~0 across tests (and baseline healthy), OR any consistent significant HARM.

### REVISED EXECUTION ORDER (cheap-before-expensive; user-added step 1)
STEP 1 [~30-50min, CHEAP]: keep N=600, change ONLY grading substring -> exact-match+F1 (paper) for
  trivia/hotpot, re-test entropy ID + trivia<->hotpot OOD AUROC. (Features are grading-independent;
  but generated text was NOT saved -> must RE-GENERATE deterministically, then re-grade.)
  DECISION: baseline stays ~0.55 -> N is the real bottleneck (big-N justified);
            baseline jumps to ~0.65+ -> grading was the culprit (expensive N less urgent).
  If baseline does NOT move at all under correct grading -> RECONSIDER the premise (feature/method
  problem), do NOT proceed to optimization + big-N.
  RESULT (DONE, both models; scratch_grading_probe.py, SANITY agree=1.0000):
    OOD entropy AUROC  3B: substring .527 -> exact+F1 .532 (+.005); 1.5B: .564 -> .573 (+.009).
    ID stays strong (trivia ~.74, hotpot ~.63) >> OOD ~.53-.57 -> grading is NOT the lever; the
    ID->OOD gap (overfit, p>>n) is -> N IS THE BOTTLENECK. big-N justified. Proceed STEP2->STEP3.
    ADOPT exact+F1 anyway (paper-comparable, slightly cleaner labels; lowers acc, no AUROC harm).
STEP 2 [code]: extraction optimization (vectorize + idx-only gram) + validate corr>=0.999 & SB~0.99.
  DONE/PASS: src/regime_ood/metrics_fast.py (cluster_separation_idx, idx-only gram) + experiments/
  v2_extract_fast.py. Validation (scratch_optim_validate.py, 1.5B, 30 prompts): corr(old,new) e/f/d all
  1.000000 (max diff ~1e-15), SB e .992/f .995/d .993. Speedup feature-extract trivia 1.60x, hotpot 2.56x
  (end-to-end hotpot ~1.94x; remaining floor = flatness sharp_an, intrinsic O(N) per position, not reducible
  w/o changing the definition). Production v2_extract.py untouched. -> use v2_extract_fast for STEP3.
  GATE re-validated per-kind x both-models (closed 2 review holes: hotpot-d hidden by trivia majority; 3B
  GQA path): hotpot d corr=1.000000 on BOTH 1.5B (max diff 1.11e-15) and 3B (9.99e-16); all kind x model x
  e/f/d = 1.000000; SB ~0.99. idx-only optimization APPROVED.
STEP 3 [heavy, only if STEP 1/2 green]: large-N re-extraction, trivia<->hotpot only, exact+F1 grading,
  fast path. Budget (fast): N=3000 ~13h, N=5000 ~21h (hotpot generation+forward dominate, not sped up).
  Analysis: small-C L1 (~0.03), record nonzero heads; report a subsample learning-curve (N=1k/2k/3k/5k)
  to see if N is still binding. PASS rule = the tiered 2-direction rule above.
