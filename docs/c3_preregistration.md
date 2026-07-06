# C3 사전 등록 — flatness 잔차 검정 (trivia→hotpot 전이)

**등록일: 2026-06-10. 본 문서는 실험(단계 2 flatness 추출) 시작 전에 고정되었으며,
이후 수정하지 않는다.** 사용자와 합의된 확정 사양임.

## 가설

**H1 (주)**: trivia→hotpot 전이 설정에서, question-섹션 per-head flatness를 entropy
특성에 추가하면 hotpot 정오답 예측 AUROC가 entropy 단독 대비 유의하게 개선된다.
(= flatness가 entropy로 환원되지 않는 OOD 신호를 가진다)

## 배경 수치 (확정된 베이스라인, 변경 불가)

entropy 단독 (Qwen3-1.7B, 논문 2602.13699 체제, thinking 라벨, N=600/600):

| 평가 | AUROC |
|---|---|
| trivia ID | 0.680 ± 0.017 |
| hotpot ID | 0.589 ± 0.044 |
| 전이 t→h | 0.531 [0.485, 0.577] (우연과 구분 불가) |

## 특성

- **entropy**: 기존 npz 그대로 사용 — `results/v2_qsec_entropy_{trivia,hotpot}.npz`
  (448차원 = 28L × 16H). 재추출 금지.
- **flatness**: 해석적 공식 **1 − (β/d)·tr(가중 key 공분산)**, 기존 구현(C1/C2
  파이프라인)의 β·d 정의 그대로. 동일 프롬프트, 동일 섹션(기존 npz의 `spans` 재사용),
  동일 행 평균, 동일 448차원, float32 계산.

## 검정 (분류기 공통: StandardScaler + L1-LR liblinear C=1.0, seed=0)

- **주 검정**: trivia 600 전체 학습 → hotpot 600 전체 평가.
  - 모델 A = entropy 448차원
  - 모델 B = entropy + flatness 896차원 (열 결합)
  - 같은 테스트셋의 두 AUROC를 **paired DeLong 단측 검정 (B > A)**.
- **부 검정 1**: flatness 단독(448차원) 전이 t→h AUROC, DeLong 분산으로 vs 0.5 단측 검정.
- **부 검정 2 (참고, 게이트 아님)**: trivia ID와 hotpot ID에서 A vs B (5-fold, fold별 paired).

## 게이트 (사전 등록)

| 판정 | 조건 |
|---|---|
| **C3-PASS** | 주 검정 p < 0.05 **그리고** ΔAUROC(B−A) ≥ +0.02 |
| **C3-WEAK** | p < 0.05 이지만 ΔAUROC < +0.02 |
| **C3-FAIL** | p ≥ 0.05 |

**점추정 비교만으로 판정하지 않는다** (이전 게이트의 교훈: N=600 raw 비교에서
방향별 점추정 차이가 bootstrap CI 없이는 노이즈와 구분 불가했음).

## 민감도 (보고용, 게이트 무관)

- C ∈ {0.01, 0.1, 1.0}
- truncated 제외 버전
- parse_fail 제외 버전

## 변경 금지 목록

- 기존 npz/jsonl 일체 (덮어쓰기 금지), entropy 특성 재추출 금지
- flatness 공식/β/d 정의, 분류기 설정, 시드(0), 본 게이트 기준
- 단계 3(검정)은 단계 2(추출) 검증 확인 전에 실행하지 않는다

## Amendment 1 (2026-06-10, 단계 2 시작 전 — flatness 추출 미개시 상태에서 추가)

**결정**: Qwen3의 QK-Norm 구조에서 flatness의 key/query 소스는
`model.layers[i].self_attn.q_norm` / `.k_norm`의 **출력** (post-QK-Norm, **pre-RoPE**)으로 한다.
구현에서 RoPE 적용 전 값임을 확인할 것.

**근거**:
1. Ramsauer Jacobian의 패턴 분산은 유사도 계산에 들어가는 패턴 표현 기준 — QK-Norm 출력이 해당.
2. pre-RoPE는 C1/C2의 기존 관례 유지 (RoPE는 저장 패턴이 아닌 채점 연산으로 해석).
3. RMSNorm 후 key는 크기 분산이 제거된 방향 분산을 재므로 유계 노름 패턴 가정과 정합.

**한계 조항**: 이 결정으로 Qwen3 flatness 절대값은 QK-Norm 없는 모델(pythia/Qwen2.5)의
C1/C2 측정값과 직접 비교 불가. C3는 Qwen3 내부 비교이므로 영향 없음.

## Amendment 2 (2026-06-11, 단계 2 검증 완료·단계 3 실행 전 — 회색 지대 판정 확정)

**경위**: 단계 2 검증에서 head별 corr(flatness, entropy)의 |r|>0.9 비율이 trivia 20.8%
(93/448), hotpot 1.1% (5/448)로, 사전 합의 룰("<10% 진행 / 대다수 STOP")의 회색 지대 발생.
독립 손계산 재현(확인 1, 4자리 일치 + GQA 정합) 통과. 사용자 측 원시 CSV 재계산으로
20.8%/1.1%, 음수율, 메타 정합 전부 독립 검증됨. **판정: 단계 3 진행 + 민감도 B' 추가.**

**93개 head 목록 (고정 기준)**: `head_corr_flat_ent.csv`에서 |r_trivia| > 0.9.
- 목록 파일: `results/c3_heads93_rgt09.txt`
- 기준 CSV sha256: `2453e55c87b1f2dc5adf90393b87e60dac52264959beddbe5c7003f2429c4b29`

**검증된 진단 수치 (사용자 재계산으로 확인, 파이프라인 재현 일치)**:
- 진단 c (부분 확인): 93개 head의 |r_hotpot| median **0.740**, >0.9는 **5개** —
  임계 아래로 분산되나 **상대적 고상관 유지** (완전 분산 아님).
- 진단 a: 도메인 이동(head별 |mean 차|/SD_trivia) — entropy median **4.03 SD** /
  flatness median **4.46 SD**, 두 특성 블록 대등. 해석 주의: 평탄 이동은 AUROC(순위)
  불변이며, 전이 위험은 관계 **부호 반전** 쪽.
- 관찰 기록: head별 corr(flat,ent) median이 trivia **−0.61** → hotpot **+0.25**로
  부호 반전 — 두 특성의 도메인별 독립성 근거.

**모델 B′ (민감도, 게이트 무관)**: B에서 위 93개 head의 flatness 열만 제거
(entropy 448 + flatness 355 = 803차원). 주 검정(A vs B)·게이트 기준은 불변.

---

# C3b 사전등록 — 섹션 희석 체크 (2026-06-11, C3-FAIL 확인 후 / C3b 데이터 관측 전 등록)

## 동기

C3 주 검정에서 flatness는 trivia ID 0.673이나 hotpot ID 0.512(chance).
trivia 섹션은 ~15토큰, hotpot 섹션은 ctx 포함 ~1100토큰 — hotpot의 무신호가
"신호 부재"가 아니라 "긴 섹션 행 평균에 의한 희석"일 가능성을 검정한다.

**반증 단서 (기록)**: entropy는 같은 1100토큰 평균에서 ID 0.589로 생존 —
희석 가설은 "flatness 신호가 entropy보다 국소적"이라는 추가 가정이 필요하다.

## 검정

- hotpot flatness를 **"Question: {q}" 토큰 구간만**으로 행 평균 재집계
  (Context 토큰 제외). 같은 forward, 같은 공식(Amendment 1의 post-QK-Norm
  pre-RoPE 포함), 같은 448 head — **행 선택만 변경**.
- 동일 분류기(StandardScaler + L1-LR liblinear C=1.0), 5-fold stratified
  (seed 0)으로 hotpot ID AUROC 측정.

## 판정 규칙 (결과 관측 전 고정)

| flatness-qonly hotpot ID | 판정 |
|---|---|
| **≥ 0.60** | 희석 가설 **채택** → C3의 (ii)형 일반화 결론("flatness 신호는 도메인 특화") **보류**. C3 재검정(대칭 섹션, 별도 사전등록)을 향후 과제로 기재. **C3 원판정(논문 정합 섹션 기준 FAIL)은 불변.** |
| **< 0.60** | 희석 가설 **기각** → (ii)형 결론 사용 가능: "flatness의 정답 신호는 도메인 특화이며 OOD로 운반되지 않는다 (범위: Qwen3-1.7B, trivia→hotpot, N=600)" |

비교 참고치(게이트 무관): 같은 질문-토큰 집계의 entropy ID도 병기.

**해석 각주 (2026-06-11, C3b 결과 관측 전 기록)**: 질문-토큰 재집계는 '행(row) 평균에
의한 희석'만을 분리한다. hotpot의 질문-행들은 causal attention상 여전히 ~1,100토큰
context 전체를 key로 보므로, key-집합 크기/attention 지지대는 trivia(~60토큰)와 여전히
다르다. 따라서 C3b가 <0.60으로 희석을 기각해도, 잔여 교란으로 'attention 기하 자체의
도메인 차이'가 남는다 — 이는 '신호 부재' 결론을 바꾸지 않으나(측정 대상이 원래 그
기하이므로), '짧은 섹션이면 어디서든 신호가 산다'는 강한 주장은 배제됨을 기록한다.

---

# 부록 R: Llama-3.1-8B 재현 (등록일 2026-06-11)

**목적**: C3 기각(Qwen3-1.7B, trivia→hotpot, N=600)의 **모델 일반성** 확인.
동일 절차를 meta-llama/Llama-3.1-8B-Instruct (**non-thinking**)에서 반복한다.

## 가설

Qwen3-1.7B에서 관측된 패턴이 Llama-3.1-8B에서도 재현된다:
(i) trivia ID에서 flatness 단독 신호 생존,
(ii) hotpot ID 천장 근처(우연 수준),
(iii) ent+flat의 t→h 전이 증분 ≤ 0.

## 게이트 (등록 후 변경 금지)

| Stage | 검정 | PASS | CONDITIONAL PASS | STOP |
|---|---|---|---|---|
| Stage 1 | TriviaQA 라벨 acc_alias_em | CI95가 anchor **0.45** 포함 | lo ≥ 0.40 (기록 후 진행) | lo < 0.40 (원인 진단 우선) |
| Stage 2 | HotpotQA 라벨 acc_em | CI95가 anchor **0.38** 포함 | lo ≥ 0.33 | 미만 STOP |
| Stage 4 | 본검정 | Qwen3-1.7B와 동일: paired DeLong 단측, B(ent+flat) vs A(ent), t→h 전이 AUROC. 민감도 동일 세트(C grid, excl-trunc, excl-parsefail) | | |

- 평가 문항: Qwen3 실행과 **동일한 600문항** (모델 간 문항 고정; 자체 재샘플링 금지).
- 역방향(h→t)은 **탐색적으로만** 기록.
- 게이트·임계값은 본 문서 등록 후 변경하지 않는다.

### Amendment R-1 (등록 2026-06-11, smoke 5예제 관측 후 / full N=600 관측 전)

관측: Llama-3.1-8B는 A.1 프롬프트 하에서 'Answer:' 접두를 높은 비율로 생략 (smoke 4/5),
정답 내용은 생성함. 프롬프트 변경 없이(금지사항 유지) 파서에 단계적 fallback을 도입한다.

파싱 우선순위: (1) 'Answer:' 라인 → (2) 'Certainty:' 라인 이전 텍스트 → (3) 첫 비공백 라인.
(2)(3)에서 끝에 붙은 ':<공백>숫자1-3자리' 패턴은 제거. 각 행에 parse_method를 기록하고,
summary에 엄격 파서 기준 acc와 fallback 기준 acc를 병기한다. 게이트 판정은 fallback acc
기준이되 두 값의 괴리를 리뷰에서 감안한다. 게이트 임계값 자체는 불변.

**적용 범위 (Stage 2 관측 전 등록)**: R-1 fallback 파서는 Llama-8B의 모든 라벨 생성
단계(Stage 1, 2)에 동일 적용한다.

### Amendment R-2 (등록 2026-06-11, smoke 20 관측 후 / full 600 관측 전)

관측: Llama-8B는 hotpot에서 문장형 답변 경향 ('[1-5 words]' 부분 무시) — 내용 정답이
EM/F1>0.5에서 깎이는 위음성 발생 (smoke에서 다수 확인). 주 라벨(acc_em, em_f1)은 Qwen3
hotpot run과 동일 경로로 불변. 라벨 노이즈 규모 정량화를 위한 민감도 채점 2종을 사후 계산용으로
정의·고정한다 (jsonl 저장 필드만 사용, 주 라벨·게이트에 불개입):

- **S1 substring**: normalize(gold)가 normalize(parsed)에 부분문자열로 포함되면 1.
  yes/no 문항은 parsed의 첫 단어가 normalize(gold)와 일치하면 1.
- **S2 f1_any**: f1 > 0 이면 1 (겹침 존재의 상한 추정).

용도: (a) 게이트 STOP 시 스타일 기인 위음성 규모 진단, (b) Stage 4 해석 시 라벨 노이즈
상한 참조. em_f1(주 라벨)과 S1의 괴리 = 스타일 기인 위음성 추정치로 기록.

### Stage 1 결과 (2026-06-11)

acc_alias_em .550 CI[.513,.588] — 1조(anchor .45 포함) 불충족(위로 초과), 2조(lo≥.40) 충족
→ **CONDITIONAL PASS, record-and-proceed**. 초과 원인 추정: fallback 파서의 포맷 불복종 구제
(strict_single_gold .477은 anchor 근접) + alias 채점 (+.07). Qwen3 hotpot의 +.11 초과와 동형
패턴 = 파이프라인이 논문 대비 체계적으로 관대함을 기록. 레짐 일관성 지표(ans_tokens 10.2 ~
anchor 9, certainty .735, trunc .007) 일치. 라벨 균형 .55 양호.

### Stage 2 결과 (2026-06-11)

acc_em .367 CI[.330,.407] — 1조(anchor .38 포함) 충족 → **PASS**.
fallback율 .965, em_strict_parser .013 (R-1 없이는 측정 불성립 재확인). 라벨 균형 em_f1 .538.
Caveat 기록: 스타일 위음성 em=0∧S1=1 148건(~25%, em_f1 기준 ~7.5%); yes/no subset Llama .238
vs Qwen3 .857 (7% 문항에 집중된 모델 간 비대칭). 채점 동결 유지, Stage 4 해석 시 참조.

### Stage 3 적응 사항 (A1의 Llama 적용)

A1은 "post-QK-Norm, pre-RoPE keys"를 규정하나 **Llama-3.1-8B는 QK-Norm이 없음** —
따라서 Llama에서는 **"pre-RoPE raw keys"** (k_proj 출력, RoPE 적용 전)로 적용된다.
(transformers LlamaAttention.forward: k_proj→view→RoPE 순서 — norm 단계 부재 확인.)
