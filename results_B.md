# Follow-up B — leakage geometry: cosine-definition vs geometry-irrelevance (EleutherAI/pythia-160m)

_n_seq=200, max_tok=128, t_stride=32, seed=0; 595485 queries._

## Table 2 — massive-dim location & regime flip

- head_dim=64, rotary [0:16], non-rotary [16:64].
- #1 massive dim (max mean k_d²) is **ROTARY in 53/144 heads, NON-ROTARY in 91/144** (rotary fraction 0.368).
- median fraction of key energy in the single #1 dim: **0.079** (high => one massive dim dominates the dot product).
- regime label flip (classify with b0 keys vs b1 outlier-dropped keys): **0.022** (delta_sep b0=-0.0654, b1=-0.0696).

## Table 1 (core) — corr(Δ_pred_fix, Δ_obs) & median fit-R² by α-variant × regime

| variant | corr single | corr meta | corr global | R²fit single | R²fit meta | R²fit global |
|---|---|---|---|---|---|---|
| b0 | 0.212 | 0.122 | 0.015 | -5.578 | -0.674 | -0.355 |
| b1_m1 | 0.219 | 0.115 | 0.004 | -5.624 | -0.680 | -0.291 |
| b1_m2 | 0.211 | 0.124 | 0.006 | -5.719 | -0.681 | -0.279 |
| b1_m3 | 0.187 | 0.136 | 0.006 | -5.798 | -0.688 | -0.265 |
| b2 | 0.235 | 0.115 | 0.002 | -8.226 | -0.866 | -0.682 |

- baseline b0 single corr = **0.212**; best variant **b2** single corr = **0.235**.

## b3 — a_qk (=cos(q,k*)) quartile trend within single regime

- b0: corr by a_qk quartile Q1→Q4 = [0.18, 0.28, 0.06, -0.18]
- b1_m1: corr by a_qk quartile Q1→Q4 = [0.21, 0.27, 0.04, -0.13]
- b2: corr by a_qk quartile Q1→Q4 = [0.41, 0.39, -0.13, -0.23]

## 분기 판정

**(iii) 강한 음성 — 코사인으로 환원 불가**: b1(지배차원 드롭)·b2(회전부만)·b3(a_qk 층화) 어느 것도 single corr을 0.5 위로 못 올림(b0=0.21, best=0.24, a_qk Q4=-0.13). leakage는 단일 경쟁자 코사인 유사도로 환원되지 않는다.

## thesis (metastable / fixed-point) 관점

기하가 single 구간에서조차 코사인으로 환원되지 않으면, metastable leakage는 단일 경쟁자-쌍 기하가 아니라 다중 경쟁자 분포·massive-activation 지배 logit의 산물이다. fixed-point 관점에서 metastable은 '키 코사인이 만드는 얕은 우물'이 아니라 massive 차원이 만드는 비등방 에너지면 위의 상태이며, 이는 코사인 유사도로 요약하려는 어떤 scalar로도 포착되지 않는다 — thesis의 비환원성(C2)을 메커니즘 수준에서 강화한다.
