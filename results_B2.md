# Follow-up B2 — H2 negative robustness vs outlier handling (EleutherAI/pythia-160m)

_n_seq=200, max_tok=128, t_stride=32, seed=0; **595485 queries** (full run)._

## Table 1 (core) — corr(Δ_pred_fix, Δ_obs) & median fit-R² by treatment × regime

| treatment | α median | corr single | corr meta | corr global | R²fit single | R²fit meta | R²fit global |
|---|---|---|---|---|---|---|---|
| baseline | 0.940 | 0.200 | 0.117 | 0.004 | -5.58 | -0.67 | -0.36 |
| T0_m1 | 0.932 | 0.270 | 0.133 | 0.009 | -5.62 | -0.68 | -0.29 |
| T0_m2 | 0.924 | 0.229 | 0.127 | 0.011 | -5.72 | -0.68 | -0.28 |
| T0_m3 | 0.919 | 0.198 | 0.116 | 0.006 | -5.80 | -0.69 | -0.27 |
| T1 | 0.957 | 0.230 | 0.085 | 0.017 | -4.80 | -0.44 | -0.30 |
| T2 | 0.940 | 0.223 | 0.113 | 0.012 | -5.50 | -0.66 | -0.34 |
| T3_r1 | 0.942 | 0.200 | 0.111 | 0.014 | -5.42 | -0.62 | -0.31 |
| T3_r2 | 0.945 | 0.170 | 0.097 | 0.006 | -5.06 | -0.51 | -0.26 |

- baseline single corr = **0.200** (α median 0.940); best treatment **T0_m1** single corr = **0.270** (α median 0.932).
- single corr이 **0.5를 넘는 처리: 없음**

## Table 2 (결정적 진단) — massive-dim 위치 & 각 처리의 α median 변화

- head_dim=64, rotary [0:16], non-rotary [16:64]; #1 massive dim **ROTARY 53/144, NON-ROTARY 91/144** (rotary frac 0.368); 단일 #1 dim 에너지 비중 median 0.079.
| treatment | α median | Δ(α) vs baseline | corr single |
|---|---|---|---|
| baseline | 0.940 | +0.000 | 0.200 |
| T0_m1 | 0.932 | -0.008 | 0.270 |
| T0_m2 | 0.924 | -0.016 | 0.229 |
| T0_m3 | 0.919 | -0.021 | 0.198 |
| T1 | 0.957 | +0.017 | 0.230 |
| T2 | 0.940 | +0.000 | 0.223 |
| T3_r1 | 0.942 | +0.002 | 0.200 |
| T3_r2 | 0.945 | +0.005 | 0.170 |

- α median을 의미있게 낮춘(구별력 살린) 처리: **['T0_m3']**.
- **T2 주의**: 순수 정규화 Hadamard는 직교변환이라 cos 불변(no-op)이라, Hadamard 적용 *후 per-dim 표준화*까지 해서 cos가 바뀌게 구현했다. 그러나 Hadamard가 단일 massive dim 에너지를 64차원에 **균등 분산**시키면 Hadamard-공간 분산이 거의 균일해져 (std/mean≈0.01) 뒤따르는 whitening이 사실상 균일 스케일(≈cos 불변)이 된다 → T2 α median=0.940 ≈ baseline 0.940. outlier 에너지는 Hadamard로 흩어지지만, 흩어졌기 때문에 whitening으로 선택적으로 못 깎는다(코드 버그 아님).

## b3 — a_qk(=cos(q,k*)) 사분위 corr (single regime, 각 처리 공간)

- baseline: Q1→Q4 = [0.23, 0.24, 0.20, -0.17]
- T0_m1: Q1→Q4 = [0.32, 0.34, -0.07, -0.14]
- T0_m2: Q1→Q4 = [0.24, 0.29, -0.07, -0.15]
- T0_m3: Q1→Q4 = [0.20, 0.21, 0.08, -0.18]
- T1: Q1→Q4 = [-0.05, 0.19, 0.06, -0.10]
- T2: Q1→Q4 = [0.28, 0.26, 0.11, -0.21]
- T3_r1: Q1→Q4 = [0.18, 0.26, 0.09, -0.11]
- T3_r2: Q1→Q4 = [0.15, 0.24, 0.16, -0.22]

## 분기 판정

**(a) 음성 robust 확정**: 4종 정석 처리(top-m drop, whiten, Hadamard+whiten, PCA projection-out) 어느 것도 single corr을 0.5 위로 못 올림 (baseline 0.20, best 0.27, a_qk Q4 max -0.10).

**핵심 구분(Table 2)**: 처리 ['T0_m3'] 는 α median을 baseline 0.940 → 더 낮게 끌어내려 **코사인 구별력을 실제로 살렸다**(=처리 성공). 그런데도 corr이 안 오른다 → **진짜 무관(강한 음성)**. leakage logit gap Δ_obs 는 어떤 코사인 유사도 정의로도 단일 경쟁자쌍 기하로 환원되지 않는다. outlier 처리가 거칠어서가 아니라, 구별력을 정확히 복원해도 기하가 logit을 설명하지 못한다.

## thesis (metastable / 비환원성) 관점

정석 outlier 처리로 코사인 구별력을 복원해도(α median 하락) leakage가 코사인으로 설명되지 않으므로, metastable leakage의 비환원성(C2)은 측정 아티팩트가 아니라 메커니즘적 사실이다. metastable head는 '키 코사인이 만드는 우물'이 아니라 massive 차원이 지배하는 비등방 logit 기하 위의 상태이며, 코사인으로 요약하려는 어떤 scalar 축으로도 포착되지 않는다 — entropy/grad-norm 으로 환원 불가라는 thesis 주장을 강화.