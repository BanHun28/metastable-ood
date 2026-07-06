# Leakage·Geometry Probe — EleutherAI/pythia-160m

_n_seq=200, max_tok=128, t_stride=32, seed=0; 911088 per-query rows._

## Accuracy gate (extraction correctness)

- Δ_obs ≡ log(p_j/p_k*) : max abs diff = **3.445e-07** (atol 1e-3) → **PASS**

## H1 (sanity: 지표가 L을 본다)

- low-L (L<0.3) regression `k_eff ≈ 1 + a·L`: a = **2.770**, R² = **0.982** (gate R²>0.9)
- entropy(renyi2) monotone in L: spearman ρ = **0.996** (gate ρ>0)
- **H1: PASS** — low-L에서 k_eff가 L에 선형이고 엔트로피가 단조.

## H2 (기하 예측: 핵심)

- corr(Δ_pred_fix, Δ_obs) by regime: single = **0.241**, metastable = **0.152**, global = **0.024** (denominator-free; 1이면 형태 정확)
- median relerr(L_pred_fix vs L_obs) by regime: single = **2.852**, metastable = **1.000**, global = **0.235** (single gate <0.2; single은 L_obs≈0 라 분모 작아 relerr 과대평가됨)
- median R²_fit (query별 fit β) by regime: single = **-4.704**, metastable = **-0.584** (음수 = 평균보다도 못함)
- metastable이 single보다 relerr 악화: **False** (Δrelerr = -1.852)
- **H2: FAIL**

## Regime 분포

- regime은 imported `classify`/`Thresholds` 로 라벨링하되, delta_sep을 이 run의 delta_group median = **-0.0112** 로 보정 (project v1c: 합성 0.10은 실제 post-rotary 키에서 전부 averaging으로 붕괴).
- query 단위 (sink 포함): {'global': 464474, 'single': 354687, 'metastable': 91927}
## Sink 민감도

- sink 포함/제외가 classify 라벨을 뒤집는 query 비율: **0.204**
- sink 포함/제외가 head의 dominant regime을 뒤집는 head 비율: **0.160** (23/144)

## 해석 (thesis metastable 관점) — 공식이 어디까지 맞고 어디서 깨지나

**형태 문제 (전역)**: 코사인-선형 공식 Δ = β(α−1) 이 single에서조차 깨진다. corr(Δ_pred_fix,Δ_obs)이 single=0.24, metastable=0.15, global=0.02 로 0 근처고, query별 fit β R²도 음수(single=-4.70, meta=-0.58) — 평균 예측보다 못하다. 원인: Pythia post-rotary 키의 **massive activation** 때문에 (a) 경쟁자 코사인 α가 거의 1(median≈0.940)로 (α−1) 레버가 소실되고 (b) β_fix=scaling·(q·k*)가 ±수천으로 폭주·부호 불안정해 Δ_pred가 Δ_obs(order −1.5~−2.3)와 무관해진다. 즉 leakage는 단일 경쟁자 코사인 기하로 환원되지 않는다 — 이는 스케일(β)이 아니라 **함수 형태** 자체의 실패다. thesis 관점: metastable head의 leakage를 '키 코사인 한 축'으로 요약하려는 시도가 이 모델에선 single 구간에서부터 부적합하며, 기하 예측의 *어긋남 시작점*은 metastable이 아니라 massive-activation이 지배하는 retrieval 전반에 걸쳐 있다.
