# 검증 패키지 안내 (metastable-ood C3 마감, 2026-06-11)

원본 저장소: `/Users/banhun/banhun28/lab/metastable-ood` (이 폴더는 복사본; 원본 불변).

## 파일 ↔ 검토 항목 대응

| 파일 | 용도 (V 항목) |
|---|---|
| `c3_preregistration.md` | 사전등록 무결성·연대기 (A1 post-QK-Norm pre-RoPE, A2 회색지대, C3b 규칙·각주) |
| `c3_conclusion.md` | 최종 결론 (§5 DEGENERATE 표기·역방향 해석 반영 확정본) |
| `v2_c3_residual_summary.json` | C3 주 검정 raw (paired DeLong, 민감도 전체) — V5 |
| `v2_c3b_dilution_summary.json` | C3b 희석 체크 판정 raw — V6 |
| `v2_c3_reverse_summary.json` | 탐색 분석 raw (`status: DEGENERATE` 필드 포함) — V6 |
| `v2_regate_probe_n600.jsonl` / `v2_regate_hotpot_n600.jsonl` | per-example 라벨 원천 (thinking 생성 전문 포함) — V2 |
| `v2_regate_probe_n600_summary.json` / `v2_regate_hotpot_n600_summary.json` | acc 게이트 (trivia 0.335 / hotpot 0.492) — V3 |
| `v2_qsec_{entropy,flatness}_{trivia,hotpot}[,_hotpot_qonly].csv` (6종) | 특성 행렬 — V1·V5 |
| 동명 `.npz` (6종) | 특성 원본 (CSV와 allclose 검증됨) |
| `head_corr_flat_ent.csv`, `c3_heads93_rgt09.txt` | A2의 93-head 기준 (csv sha256 `2453e55c…` prereg에 기록) |
| `v2_regate_probe.py`, `v2_regate_hotpot.py` | 라벨 생성 재현 — V3 |
| `v2_qsec_entropy_{trivia,hotpot}.py`, `v2_qsec_flatness_{trivia,hotpot}.py`, `v2_qsec_flatness_hotpot_qonly.py` | 특성 추출 재현 — V1 |
| `v2_c3_residual_test.py` (DeLong 구현 포함), `v2_c3b_dilution_test.py`, `v2_c3_reverse_exploratory.py` | 검정 재현 — V5·V6 |
| `scratch_flatness_handcheck.py` | flatness 단일-head 손계산 재현 (4자리 일치) |
| `v2_ood_transfer{_summary.json,.py}`, `v2_qsec_entropy_trivia_summary.json`, `STATUS.md` | 배경 (entropy 전이 게이트·ID 게이트·진행 로그) |

## CSV 변환 컨벤션

- 열: `i, y, truncated, parse_fail, span_lo, span_hi` (qonly 파일은 `qspan_lo, qspan_hi`) + 특성 448개.
- 특성 열 이름: entropy = `e_{layer}_{head}`, flatness = `f_{layer}_{head}` (layer 0–27, head 0–15).
- 값은 `%.6f` 고정 소수 (절단 오차 ≤ 5e-7).
- **검증 통과 기록 (2026-06-11)**: 6종 전부 CSV read-back vs 원본 npz —
  `X allclose(atol=1e-6) = True, y 완전 일치, i 완전 일치`.

## 재현 환경

- python 3.11, **sklearn 1.9.0**, numpy/scipy/torch(MPS)/transformers 5.10.2.
- L1-LR(liblinear)은 결정론적이나 BLAS/플랫폼 차이로 AUROC 소수 3–4자리에서
  재현 차이가 날 수 있음 — 판정 기준 대비 마진으로 해석할 것.
- 분류기 공통: StandardScaler(train-only fit) + LogisticRegression(penalty=l1,
  solver=liblinear, C=1.0, max_iter=5000), StratifiedKFold(5, shuffle, random_state=0).
- 라벨 재생성(greedy, thinking)은 동일 하드웨어(MPS bf16)에서 결정론적이지만
  타 플랫폼에서는 생성이 달라질 수 있음 — jsonl의 `raw_output`으로 채점만 재검증 권장.
