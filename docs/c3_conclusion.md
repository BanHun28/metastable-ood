# C3 결론 — flatness의 OOD 잔차 기여 검정 (최종, 2026-06-11)

## 1. 판정

**C3-FAIL.** 사전등록 주 검정(paired DeLong 단측, B=entropy+flatness > A=entropy):
**p = 0.7648, ΔAUROC = −0.0204** (A=0.531, B=0.511; trivia 600 학습 → hotpot 600 평가).
게이트(PASS: p<0.05 ∧ Δ≥+0.02) 미충족. 사전등록 문서: `docs/c3_preregistration.md`
(Amendment 1: post-QK-Norm pre-RoPE key 소스 / Amendment 2: 회색지대 판정·B′ 민감도).

## 2. 검증 사슬 (이 음성이 신뢰 가능한 이유)

1. **체제 재현**: 논문(2602.13699) 프롬프트(A.1/A.3 원문)·thinking 모드·alias-EM 채점.
   trivia acc 0.335 ↔ 논문 0.33 (CI 포함, PASS). hotpot ID 0.589 ↔ 논문 앵커 0.60.
   think 토큰(trivia 362, hotpot 334 ↔ 앵커 ~310/316), prompt 토큰(1405 ↔ ~1243) 정합.
2. **라벨 건강**: 클래스 균형 trivia 0.335 / hotpot 0.492, 포맷 불복종(trunc 제외
   parse_fail) trivia 0% / hotpot 1.8%.
3. **측정 검증**: flatness 단일-head 손계산 4자리 재현(음수/양수 head 각 1), GQA 매핑
   확인, 분포 진단(음수 비율·head 집중) 및 사용자 측 원시 CSV 독립 재계산 일치.
4. **사전등록**: 가설·게이트·분류기·시드를 데이터 관측 전 고정 (A1·A2 포함, 연대기 기록).
5. **통계**: 같은 평가셋의 paired DeLong (점추정 비교 금지 원칙 준수).

## 3. 핵심 진단

| | trivia ID | hotpot ID | 전이 t→h |
|---|---|---|---|
| A = entropy (448d) | 0.680 | 0.589 | 0.531 |
| B = entropy+flatness (896d) | 0.668 | 0.545 | 0.511 |
| flatness 단독 (448d) | **0.673** | **0.512** | 0.462 |

flatness는 **trivia에서는 entropy급의 실재 in-domain 신호**(0.673 ≈ 0.680)를 가지나,
**hotpot에서는 in-domain조차 chance**(0.512). 더할 신호가 평가 도메인에 없으므로
전이 기여도 없다(부검정 1: flatness 단독 전이 0.462, vs 0.5 단측 p=0.95).

## 4. C3b — 섹션 희석 체크 (사전등록 부속 검정)

**판정: 사전등록 규칙대로 희석 가설 기각** — flatness-qonly hotpot ID = 0.549 < 임계 0.60.
단, **평균의 95% CI [0.465, 0.633]가 임계 0.60을 포함**함을 명기한다
(**제한된 검정력 하의 기각**; fold std 0.068, n=600·5-fold).

주 논거는 비교 구조다: **집계 방식과 무관하게 hotpot flatness는 chance 근방**
(전체섹션 0.512 / 질문-행만 0.549)인 반면 **trivia는 0.673** — 이 갭은 행-평균
희석으로 설명되지 않는다. 참고치로 entropy-qonly도 0.589→0.553으로 하락해,
질문-행 집계 자체가 hotpot에서 이득이 아님도 확인됐다.

사전 기록 각주(관측 전)를 인용한다: *질문-행 재집계는 '행 평균 희석'만 분리하며,
질문-행도 causal attention상 ~1,100토큰 context를 key로 보므로 'attention 기하
자체의 도메인 차이'는 잔여 교란으로 남는다 — 이는 '신호 부재' 결론을 바꾸지
않으나(측정 대상이 원래 그 기하), '짧은 섹션이면 어디서든 신호가 산다'는 강한
주장은 배제된다.*

견고성: fold 4(0.441) 잭나이프 — 제외 평균 0.576 < 0.60으로 **판정 견고**.

## 5. 역방향·대칭 분석 (탐색적 — 사전등록 외, 게이트 없음, C3 판정에 불사용)

- **역방향 h→t**: A=0.465, B=0.505, Δ=+0.040, p=0.069 (ns) — 역방향에서는 flatness가
  점추정상 도움(유의 미달). flatness 단독 역전이 0.531 (vs 0.5 p=0.114).
  해석: 역방향에서 A(entropy)는 **chance 아래**(0.465)이므로, B의 +0.040은 양의
  flatness 신호라기보다 **entropy의 음의 전이(anti-transfer)를 희석해 chance로 복원한
  것**에 가깝다 — flatness 단독 역전이 0.531(ns)과 정합.
- **대칭-섹션 전이 t→h(q-only 특성)**: A=0.563, B=0.510, **Δ=−0.053, p=0.96** —
  대칭 집계에서도 flatness는 기여 없음(오히려 악화), entropy 전이는 소폭 개선(0.531→0.563).
  대칭 설정의 flatness 단독 전이는 **점수 포화(전 예제 동일 확률 1.0)로 퇴화 — AUROC
  보고 불가** (summary JSON에 DEGENERATE 표기). 포화 자체는 flatness의 도메인 이동이
  분류기를 포화시킬 만큼 크다는 메커니즘적 방증.

| 전이 t→h | A=entropy | B=ent+flat | Δ | p(단측) |
|---|---|---|---|---|
| 전체-섹션 (C3 주, 사전등록) | 0.531 | 0.511 | −0.020 | 0.765 |
| 대칭 q-only (탐색적) | 0.563 | 0.510 | −0.053 | 0.960 |

→ 탐색 결과는 주 결론을 약화시키지 않으며, 대칭 설정에서 오히려 같은 방향으로 강화된다.

## 6. 범위와 한계

- 단일 모델(Qwen3-1.7B), 단일 데이터쌍(trivia→hotpot), N=600/600.
- hotpot 예측 천장 자체가 낮음(entropy ID 0.589; 논문 앵커 0.60와 일치).
- C3b CI가 임계를 포함(§4) — 희석 기각은 제한된 검정력 하의 판정.
- **상관적 조작화**: 정오답 예측 AUROC 기반이며, 절제(ablation) 기반 인과 검정과
  동일하지 않다. C4(pruning) 함의는 별도 검정 사안.
- 역방향·대칭 분석은 탐색적(§5) — 확증에 사용 불가.

## 7. 가설 사슬에의 영향

- **C2 (in-domain 비환원성): 생존.** trivia에서 flatness ID 0.673(≈entropy 0.680)은
  C2의 추가 증거 — flatness는 실재하는, entropy와 구별되는 in-domain 신호다.
- **C3 (flatness=OOD 운반): 기각** — *"flatness의 정답 신호는 도메인 특화이며 OOD로
  운반되지 않는다 (범위: Qwen3-1.7B, trivia→hotpot, N=600)"* (C3b 희석-기각에 따른
  (ii)형 문구; §4의 검정력 한계 명기와 함께 읽을 것).
- **C4 (label-free pruning)**: OOD-pruning 동기 상실 → ID-pruning으로 축소되거나
  향후 과제로 이관.

## 8. 민감도 전체 표 (주 검정 설정 변형)

| 설정 | aucA | aucB | ΔAUROC | p(단측) |
|---|---|---|---|---|
| C=1.0 (주) | 0.531 | 0.511 | −0.020 | 0.765 |
| C=0.1 | 0.463 | 0.477 | +0.013 | 0.267 |
| C=0.01 | 0.500 | 0.500 | 0 (전멸) | 0.500 |
| B′ = ent+flat355 (803d, A2) | 0.531 | 0.517 | −0.014 | 0.687 |
| truncated 제외 (n=510) | 0.540 | 0.515 | −0.025 | 0.787 |
| parse_fail 제외 (n=499) | 0.546 | 0.513 | −0.032 | 0.843 |

## 산출물

`results/v2_c3_residual_summary.json`(주 검정), `results/v2_c3b_dilution_summary.json`(C3b),
`results/v2_c3_reverse_summary.json`(탐색), `docs/c3_preregistration.md`(A1·A2·C3b·각주),
특성: `results/v2_qsec_{entropy,flatness}_{trivia,hotpot}[_qonly].npz`,
라벨: `results/v2_regate_{probe,hotpot}_n600.jsonl`.
