# STATUS — metastable-ood

## Claim chain
C1 instrument -> C2 non-reducibility -> C3 metastable=OOD.
Hypothesis: metastable heads (broad flat basin = avg of a few similar patterns) disproportionately
carry OOD generalization, via an axis-2 signal NOT reducible to entropy / gradient importance.

## State
- C1 (instrument)        DONE  (V0 gate pass; single/metastable/averaging separate cleanly).
- C2 (non-reducibility)  DONE  across 5 models / 3 architectures (GPTNeoX, Llama, Qwen).
    * axis-2 features: Delta (cosine cluster separation) AND flatness (basin curvature).
    * both reliable (split-half ~0.97-0.99) and 46-91% INDEPENDENT of entropy + REAL gradient (HIS).
    * forward proxy ALWAYS inflates R2 -> real backprop HIS essential.
    * PRIMARY axis-2 = flatness = 1 - beta*Var_p[Kx] = Ramsauer J (theory-central, avoids c~0 dead zone);
      Delta = secondary/corroborating. flatness & Delta converge (corr->0.8) at scale = same axis-2.
- C3 (metastable=OOD)    NOT STARTED = V2. Design complete (notes/v2_design.md).

## V2 design (aligned to Head-Entropy paper 2602.13699 Method 1)
Predict per-example answer correctness from per-head features (entropy + flatness + Delta), train
L1 logistic (c=0.1) on one QA dataset, evaluate cross-dataset OOD AUROC. THE test: does entropy+flatness
beat entropy-alone OOD AUROC (entropy already gives +8.5%)? 
Datasets: TriviaQA / HotpotQA / MedMCQA. Models: Qwen2.5-3B primary (MPS ok), 1.5B scale point.
Pass = entropy+flatness > entropy robustly across >=2 splits & models. Fail = adds ~0 (point B confirmed).

## Two unfavorable points
A (measurement): Delta sits at c~0 dead zone -> can't discriminate; fixed by using flatness.
B (core): OOD signal may reduce to entropy/spread, not axis-2 -> settled by V2 entropy-residual test.

## Next (MPS): F1 gen throughput -> F2 label balance -> F3 flatness reliable@3B -> F4 mini pipeline -> full V2.

## Files
notes/: v2_design.md, metastable_synthesis.md, v1_findings.md, STATUS.md
results/: v1h_crossmodel_summary.csv, v1j_flatness_scale.csv, v1i_*.parquet, v1g_*.parquet, ...
experiments/: v0..v1j ; src/regime_ood/: metrics, regime, extract, nonreducibility, ood, ...

## RESUME POINT (V2 running)
- v2_extract.py FIXED: aggregates features over QUESTION-section tokens only (q_start = len(tok(prefix))),
  paper-aligned + makes long-context hotpot tractable. Syntax OK.
- v2_run_extract.py: runs 6 jobs (Qwen2.5-3B & 1.5B x trivia/hotpot/medmcqa, N=600), resumable (skips
  existing v2_feat_*.parquet). LAUNCHED in background -> writes results/v2_feat_{model}_{ds}.parquet.
  Speeds: trivia/medmcqa ~10min each; hotpot ~10s/example (long ctx) ~100min each. Total ~4h.
- v2_analyze.py READY (not yet run): reads the parquets, 6 cross-dataset directions, 5 seeds,
  bootstrap CI; compares entropy/flatness/delta/ent+flat/ent+flat+delta; writes results/v2_results.txt.
- flatness now uses ANALYTIC formula 1-(beta/d)*tr(weighted key cov) [v2_extract sharp_an], validated
  in B2 (SB 0.997, faster).
NEXT SESSION: (1) check results/v2_extract_all.log + that all 6 v2_feat_*.parquet exist;
  re-run v2_run_extract.py if any missing (resumable). (2) run v2_analyze.py. (3) read v2_results.txt,
  apply pre-registered PASS rule (ent+flat - entropy > 0 robustly across dirs & both models, CI excludes 0).

## V2 @N=600 DONE = INCONCLUSIVE (underpowered). See v2_design.md "V2 RESULT @N=600" for full plan.
- entropy OOD AUROC ~0.54 (paper 0.76) -> residual test had no power. STRONG PASS not met (3B 1/6, 1.5B 0/6),
  but NOT clean point-B (dead baseline). 
- DIAGNOSIS (free, on N=600): ID entropy AUROC trivia 0.74 / hotpot 0.63 / medmcqa 0.50 -> signal real
  (trivia~=paper), OOD collapse = overfit gap (p=576 >> n=600). N is the lever. Signal is HEAD-SPECIFIC
  (L1 picks 9-43/576 heads; pooling loses signal even ID -> pooling DROPPED).
- v2_analyze.py: CI bug FIXED (PASS=lo>0, HARM=hi<0) + added --pool (shown harmful, kept for the record).
- RERUN (gated): recover entropy OOD ~0.65-0.76 FIRST. Fixes: N->~5000, grading exact+F1,
  keep per-head + small-C L1 (record selected heads), optimize extraction (vectorize + idx-only gram,
  validate corr>=0.999) before the ~11h run. NO answer-token feats this run.
- medmcqa RESOLVED = EXCLUDE: root cause v2_extract.py:122-131 mean-logprob, non-lettered -> labels
  near-random (acc .31). Re-score test: even correct lettered scoring gives entropy ID AUROC .503 (chance)
  vs trivia .735 / hotpot .618. HEADLINE OOD now = trivia<->hotpot (2 dirs x 2 models). (scratch_medmcqa_probe.py)
- pooling DROP = (b) head-specific CONFIRMED via mechanism: 22/36 layers have both +/- significant heads,
  layer-mean |r| << best-head |r| everywhere -> averaging cancels opposite-sign heads (not an impl bug).
- STEP1 DONE (scratch_grading_probe.py, agree=1.0000): grading substring->exact+F1 moves OOD by +.005 (3B)/
  +.009 (1.5B) = ~0. ID ~.63-.74 >> OOD ~.53-.57 -> N is the bottleneck, not grading. big-N justified.
  exact+F1 adopted for paper-parity (no harm). NEXT: STEP2 extraction optimization (validate corr>=.999) -> STEP3 big-N.
- STEP2 DONE/PASS: v2_extract_fast (idx-only gram) corr=1.0 e/f/d both models per-kind, hotpot 2.6x. 
- STEP3 PARTIAL (1.5B done; 3B running ~19:30): big-N did NOT recover baseline. PREMISE FALSIFIED.
  Learning-curve (v2_analyze_step3.py, C-robust over 0.1/0.03/0.5): entropy OOD trivia->hotpot DECREASES
  with N (~.52@600 -> ~.47@5000), hotpot->trivia flat ~.51-.58. Baseline stuck ~.47-.59, far from paper .76.
  => ID->OOD gap is cross-domain SHIFT (negative transfer), NOT finite-sample overfit -> N was the WRONG
  lever (STEP1 inference falsified by the direct learning-curve). C3 still untestable on a dead baseline.
  NEXT (not more N): find why entropy OOD ~.5 vs paper .76 -> suspect FEATURE SECTION (we use question
  tokens; paper may use answer/other) or deeper setup mismatch. Await 3B to confirm the negative.
- STEP3 COMPLETE (4/4, N=trivia5000/hotpot3000, exact+F1; 3B hotpot took 8h w/ memory thrashing, no crash).
  FINAL C3 = FAIL: ent+flat vs ent  1.5B 1/2 dirs (PASS +.023 / HARM -.106), 3B 0/2 (ns +.005 / HARM -.034).
  flatness gives no robust OOD residual; net ~0/negative. 
  PREMISE CONFIRMED FALSIFIED on BOTH models (v2_idood_curve_{model}.txt): entropy OOD stuck ~.5-.6 even at
  N=5000 (trivia->hotpot 1.5B .55->.48, 3B .55->.53), while ID RISES with N (3B trivia .69->.75, 1.5B .65->.73,
  ~= paper .76). => measurement fine, N not the lever; the ID->OOD gap is cross-domain SHIFT / negative transfer
  between trivia<->hotpot. C3 UNTESTABLE on this dead OOD baseline (NOT clean point-B; underpowered by shift,
  not by N). head-specific reconfirmed: L1 picks 110/576 (3B trivia), 75/576 (hotpot).
  NEXT (gated, NOT more N): (a) why trivia<->hotpot OOD ~chance vs paper .76 -> feature SECTION (question vs
  answer tokens) is prime suspect; (b) reconsider dataset pair (paper's TriviaQA/HotpotQA/MedMCQA cross-eval
  numbers) -- our pair may be more heterogeneous than the paper's. artifacts: v2_idood_curve_*.txt, v2_results_step3.txt.
- MODEL-GENERATION GATE (Qwen3-1.7B, N=600, same pipeline): entropy OOD trivia->hotpot .568 / hotpot->trivia
  .563 (ID .685/.692, healthy). NOT 0.7s -> per pre-registered branch, culprit = PIPELINE, not model generation.
  VERDICT WORDING (softened per review): NOT "model-generation rejected" but "model generation alone does
  not explain; re-judgeable only after the format confound is resolved".
  CORRECTION (10-sample decode @12tok AND @40tok, gold-in-gen 1/10 BOTH): earlier claim "knows answer but
  verbose -> grading failure" is REFUTED. Qwen3-1.7B in raw-completion mode gives CONFIDENT WRONG answers
  (Phantom for Sunset Blvd, Lloyd George for Campbell-Bannerman, GoldenEye for Octopussy, ...). acc .13 is
  mostly FAITHFUL labels (label=0 true), i.e. class imbalance not label corruption -> ID .69/OOD .56 valid
  for THIS setup. BUT the setup differs from the paper's regime: same model hits ~.33 in their setup ->
  their prompting (chat template / thinking) changes model BEHAVIOR (and attention patterns), not just
  grading. NEXT GATE (cheap, unchanged): Qwen3-1.7B N=600 with chat template + concise-answer instruction;
  success criterion = acc recovers ~.3 AND watch where OOD goes. artifacts: v2_idood_curve_Qwen3-1.7B.txt,
  v2featfastN_Qwen3-1.7B_{trivia,hotpot}.parquet. ("Qwen2.5 raw-completion cross-domain transfer fails"
  kept as a recorded observation, not discarded.)
- PAPER-REGIME REPRODUCED (smoke N=20, scripts/v2_regate_probe.py): post-trained Qwen3-1.7B + thinking
  (max_new 1024; think median ~331 tok ~= paper 310) + "Answer:/Certainty:" system prompt + Answer-line
  parsing + ALIAS-normalized EM -> TriviaQA acc 0.45 CI[.26,.66] (contains paper .33). Strict-single-gold
  .40. Parse-fail 5%, truncation 5%. Earlier 0.10-0.20 probes failed because: thinking budget too small
  (400 tok truncated mid-think), no format-forcing system prompt, no alias EM. Intermediate probes for the
  record: raw .13 / chat no-think .10 / think@400 .15 / 5-shot .20.
  N=600 GATE PASS (2026-06-10, code-review-fixed probe: token-id think split, Certainty-safe regex, bf16,
  3-way acc decomposition): acc_alias_em=.335 CI95[.298,.374] (contains .33 AND lo>=.28 -> PASS on both).
  Decomposition raw_strict .198 -> +normalize .290 -> +alias .335 = old-probe-vs-paper gap fully explained
  (thinking regime largest, then normalize +.09, alias +.045). parse_fail 9% = ALL truncation (excl-trunc
  0%); truncated 9% (greedy+thinking loops, spec'd); think median 324 / excl-trunc mean 362 ~= paper 310.
  artifacts: results/v2_regate_probe_n600{_summary.json,.jsonl}, scripts/v2_regate_probe.py.
  NEXT: port paper regime into feature extraction (labels from thinking-mode generation, max_new 1024;
  features unchanged = question-section pre-generation) -> re-run trivia<->hotpot OOD; THE question:
  does entropy OOD recover toward .74 under the correct regime? Budget note: ~12s/ex labels (thinking)
  + feature pass -> trivia 600 ~2.5h; hotpot longer (ctx + thinking).
- QSEC ID GATE PASS (scripts/v2_qsec_entropy_trivia.py, labels reused from regate jsonl, forward-only
  0.09s/ex): user-turn-token per-head renyi2 entropy (448d) -> L1-LR 5-fold ID AUROC .680+-.017 (C=.1 .693;
  paper 50k anchor .79). Scalar-mean baseline .568 (+.11 for per-head = head-specific signal again).
  C=.01 kills (.50); truncated-excl .666 ~= incl. Boundary logic verified (spans decode to exactly
  "Question: {q}"; sampling assert 600/600). artifacts: v2_qsec_entropy_trivia.npz/_summary.json.
  NEXT: hotpot under same regime (thinking labels = cost body, long-ctx ~20-30s/ex -> 3-5h; features cheap)
  -> trivia<->hotpot OOD re-test = the real C3 stage gate.
- HOTPOT LABELS DONE (scripts/v2_regate_hotpot.py, paper A.3 prompt verbatim, full ctx one-sentence-per-line,
  N=600 seed0, ~21s/ex 3.5h): acc_em .492 CI[.452,.532] | em_f1 .588 | raw_strict .407.
  GATE formally PASS via 2nd clause (lo>=.33) BUT anchor-containment FAILED -- acc is +0.11 ABOVE paper's
  .38 (CI excludes it). Regime-consistency indicators MATCH paper (think excl-trunc mean 334 ~ anchor 316;
  prompt mean 1405 ~ 1243+13%; format compliance: parse_fail_excl_trunc 1.8%); yes/no (7%, acc .86) adds
  only ~.03 -> remaining suspects: grading-method difference vs paper, or Table-1 aggregation slice.
  Labels themselves ideal for OOD training (balance .49). truncated 15%.
  artifacts: v2_regate_hotpot_n600.jsonl/_summary.json.
  PENDING USER DECISION (do NOT auto-start): (1) acc-gap handling (re-grade w/ paper's exact scoring vs
  record-and-proceed); (2) hotpot feature-section design (question-tokens-only for symmetry w/ trivia vs
  paper Table 6 definition -- needs paper check); (3) then trivia<->hotpot OOD re-test.
- OOD TRANSFER RE-TEST DONE (scripts/v2_qsec_entropy_hotpot.py + v2_ood_transfer.py; section = FULL
  user turn ctx+question per paper Q=1243; prompt identical to label run, token counts cross-checked):
  trivia ID .680 | hotpot ID .589+-.044 (PAPER ANCHOR .60 REPRODUCED) | transfer t->h .531 | reverse .464.
  GATE (pre-reg: transfer >= .9 x hotpot ID): PASS by 0.0011 -- formally pass, knife-edge. Sensitivity:
  C=.1 would FAIL (.463); excl-truncated ratio .92; excl-parse_fail ratio 1.00 (transfer hits ceiling).
  REFRAME (key): old Qwen2.5 "transfer collapse" -> in the correct regime hotpot's OWN ceiling is low
  (.59, paper .60) and transfer reaches 90-100% of it. "Entropy doesn't transfer" was wrong; "hotpot is
  barely predictable, transfer attains that limit" is right. Reverse anti-transfer (.46) remains open.
  C3 IMPLICATION: a live (if low-ceiling) transfer baseline now exists -> flatness-residual test stage
  can be re-erected. artifacts: v2_qsec_entropy_hotpot.npz, v2_ood_transfer_summary.json.
- C3 RESIDUAL TEST = FAIL (pre-registered docs/c3_preregistration.md + A1 post-QK-Norm/pre-RoPE keys +
  A2 gray-zone adjudication; scripts/v2_c3_residual_test.py, paired DeLong):
  MAIN p=.765 one-sided, dAUC=-.020 (B=ent+flat .511 vs A=ent .531 on t->h transfer). All sensitivities
  same direction (C grid, B' 803d -.014, excl-trunc/-parsefail). Sub-1: flatness-alone transfer .462
  (p vs .5 = .95). KEY DIAGNOSIS: flatness IS a real in-domain signal on trivia (ID .673 ~ entropy .680;
  hand-calc + distribution checks passed) but has NO in-domain signal on hotpot (ID .512 = chance) ->
  its correctness signal is DOMAIN-SPECIFIC, not OOD-portable. Unlike earlier runs this negative sits on
  a reproduced paper regime, healthy labels, live entropy baseline, pre-registered paired test ->
  the CLEANEST point-B evidence so far (scoped: Qwen3-1.7B, trivia->hotpot, N=600).
  C2 (in-domain non-reducibility) remains intact -- what died is the OOD-transport claim (C3).
  artifacts: v2_c3_residual_summary.json, v2_qsec_flatness_{trivia,hotpot}.npz, c3_heads93_rgt09.txt.
- C3 CLOSED (docs/c3_conclusion.md, 2026-06-11). C3b dilution check (pre-reg'd rule, fixed before
  observation): flatness-qonly hotpot ID .549 < .60 -> dilution REJECTED (CI [.465,.633] includes .60 =
  rejection under limited power; fold-4 jackknife .576 < .60 robust). Comparative core: hotpot chance
  vicinity regardless of aggregation (.512 full / .549 q-only) vs trivia .673. Exploratory (marked):
  reverse h->t flat helps ns (d+.040 p=.069); SYMMETRIC q-only t->h strengthens the negative
  (d-.053 p=.96, entropy alone .563). Chain: C2 alive (trivia flat ID .673 = extra evidence),
  C3 rejected (scoped), C4 OOD-pruning motivation lost -> ID-pruning or future work.
  All artifacts + CSVs mirrored to iCloud metastable-ood-transfer-검증/.
