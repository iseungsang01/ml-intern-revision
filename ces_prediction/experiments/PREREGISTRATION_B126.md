# B126 — 인과 GP 커널 비교 (Matern 3/2 vs 5/2 vs 3/2+5/2 합) 사전등록 (v1, 2026-11-30)

**지위.** AGENTS.md "register before running"에 따라 **어떤 채점 실행보다 먼저** 커밋으로
고정한다. 이 문서의 TEST 수치를 본 뒤의 변경은 금지된다 — 그 시점 이후의 대안은
`PREREGISTRATION_B126_ADDENDUM1.md`에 민감도/추가 행으로만 기록한다. 공통 데이터 처리와
채점·유의성 규칙은 `PREREGISTRATION_W2.md` §1·§2를 그대로 상속한다(아래 §7에 이 실행의
고정값을 다시 못박는다). 실행은 **CPU 전용**이다(B125가 GPU를 점유 중이며 이 실험은 GPU가
필요 없다 — 세 arm 모두 model-free, scipy Cholesky 국소 fit).

---

## 1. 서술(Statements) — 사전등록 가설

동일 모집단(§7)에서 채점된 세 인과 GP 커널(Matern 3/2[현행], Matern 5/2, 3/2+5/2 합)에 대해:

- **S1 (CES_TI).** Matern 5/2 arm과 3/2+5/2 합 arm의 **CES_TI skill(3/2 대비)** 점추정 각각에
  대한 95% shot-clustered paired bootstrap 구간이 **0을 배제**한다.
- **S2 (CES_VT).** 같은 명제를 **CES_VT**에 대해 세운다.

**방향 기대.** 더 매끄러운 5/2(및 더 매끄러운 성분을 더하는 합)는 신호가 매끄러운 구간에서
오차를 낮출 수 있으므로, 구간이 0을 배제한다면 **variant(5/2 또는 합)의 오차가 더 낮은**
방향(skill > 0)을 기대한다. 다만 **구간이 0을 포함하는 null은 허용 가능한 결과**이며, 그
경우 현행 3/2 대비 측정 가능한 차이가 없다고 보고한다. "wins/beats/first/novel" 표현은 쓰지
않는다.

## 2. 타겟 가정(Target assumption)

저자가 타겟을 좁히지 않았으므로 **CES_TI와 CES_VT를 모두** 평가한다. 두 타겟은 각각 독립적인
명제(S1, S2)로 보고하며, 한 타겟에서만 성립하는 결과는 해당 타겟을 명시한 조건부 서술로만
보고한다. 이 가정을 명시적으로 기록한다.

## 3. 적용 범위(Scope)

**인과 GP(`gp_causal`)만** 대상이다. 세 arm은 커널만 다르고 나머지 국소-fit 계약
(과거 16 이웃만, in-set 표준화, per-sample 정확 LML 선택, scipy Cholesky, jitter 가드, 결정성)은
`baselines_interpolation.predict_gp_causal`과 동일하다. **acausal `gp`(오프라인 양방향 GP),
PCHIP, linear, persistence, ar_local 등 다른 기준선·사다리 arm은 손대지 않는다.**

## 4. 판정 규칙(Rule of judgement)

- 지표: 물리 단위(원 CSV 단위) 역정규화 후 타겟별 RMSE(보고용)와, **쌍별 대비의 skill +
  95% shot-clustered paired bootstrap 구간**(B = 10000, seed 12345; `bootstrap_compare._bootstrap`
  재사용, 군집 = shot).
- 쌍별 대비 3개(타겟별): **5/2 vs 3/2**, **합 vs 3/2**, **합 vs 5/2**.
  skill = 1 − sum(SE_variant)/sum(SE_base); 구간 하한 > 0이면 variant의 오차가 더 낮음,
  상한 < 0이면 base의 오차가 더 낮음.
- 어떤 arm이 3/2와 **다르다고 보고하는 것은 그 3/2 대비 구간이 0을 배제할 때뿐**이다.
- 세 arm은 **byte-identical 행**에서 채점한다. 통계 산출 **전에** 타겟별 shot·dt_ms·SE 배열의
  정합(pairing)을 검증하고, 불일치 시 loud하게 실패한다(`run126.py`).
- matern32 arm은 `predict_gp_causal`을 수치적으로 재현해야 한다(내부 정합 검사; 전 채점 행에서
  max abs diff ≤ 1e-9, 위반 시 실패).

## 5. 기대(Expectation) — 정직한 사전 서술

- 5/2 커널은 3/2보다 한 번 더 미분 가능해 **매끄러운 구간에서 과거 추세를 약간 더 잘 외삽**할
  수 있다. 다만 pedestal-top 신호의 국소 변동과 작은 이웃 수(≤16)에서는 두 커널의 사후 평균이
  크게 다르지 않을 수 있다.
- 합 커널은 성분별 길이척도·신호분산을 따로 가져 **표현력이 더 크나**, per-sample 정확 LML로
  작은 격자에서 선택하므로 과적합 여지는 제한된다(격자가 데이터에 맞춰 커지지 않음).
- **가장 그럴듯한 결과 중 하나는 세 arm의 쌍별 구간이 모두 0을 포함하는 것**이다(현행 3/2가
  이미 국소 추세를 충분히 잡고 있을 수 있음). 이는 실패가 아니라 "이 커널 선택이 인과 GP
  기준선의 오차를 움직이지 않는다"는 측정 결과다.

## 6. 양쪽 결과의 원고 문장(Paper sentences for BOTH outcomes)

아래 문장은 `PAPER_DESIGN.md` §1의 다섯 질문 틀 안, **배치 가능한 인과 기준선을 규정하는
질문**(인과 GP가 그 사다리의 최강 후보) 아래에 놓는다. 스토리라인은 재구성하지 않는다.
수치는 `docs/paper/b126_kernel.json`에서만 생성해 채우며 손으로 타이핑하지 않는다.

- **양성(한 구간이라도 0을 배제).** "동일 모집단에서 과거 전용 인과 GP의 커널을 Matern 3/2에서
  {Matern 5/2 / 3/2+5/2 합}으로 바꾸면 {CES_TI / CES_VT}의 skill은 3/2 대비 {점추정}
  (95% 구간 [{하한}, {상한}], 0 배제)만큼 {낮아/높아}진다; 인과 GP 기준선의 커널 선택이 이
  타겟의 오차를 움직인다."
- **음성(모든 구간이 0을 포함).** "동일 모집단에서 과거 전용 인과 GP의 커널을 Matern 5/2 또는
  3/2+5/2 합으로 바꾸어도 CES_TI·CES_VT의 skill은 현행 Matern 3/2 대비 95% 구간이 모두 0을
  포함했다(최대 |점추정| {값}); 따라서 인과 GP 기준선의 강도는 이 커널 선택에 둔감하다. 이
  결론을 뒤집는 측정은, 동일 모집단·동일 paired bootstrap에서 5/2 또는 합 arm의 3/2 대비 skill
  구간이 0을 배제하는 것이다(예: 더 긴 이웃 집합이나 더 넓은 신호-분산 격자에서의 재채점)."

## 7. 실행 방법(Exact run method) — CPU 전용

### 7.1 고정 env (`CES_*`) — 기본값에 의존하지 않고 명시 핀 (W2 데이터 처리 정합)

| env | 고정값 | 근거 |
|---|---|---|
| `CES_WINDOW_SIZE` | `2` | W2 §1 (plateau-최소) |
| `CES_DROP_STUCK_TARGETS` | `1` | W2 §1 (held 제거, genuine) |
| `CES_TI_SPIKE_CUT_EV` | `3000` | W2 §1 (fit-실패 컷, 헤드라인 모집단) |
| `CES_MAX_SAMPLES_PER_FILE` | `500` | W2 §1 (shot당 상한) |
| `CES_PER_SHOT_NORM` | `0` | W2 §1 (윈도우 계열 기본 OFF; 인과 GP 선례 정합) |
| `CES_SEED` | `42` | 표본 추출 seed |
| `CES_MAX_VAL_SAMPLES` | `40000` | 채점 표본 상한 |
| `CES_SPLIT_TAG` | `val` | §7.3 참조 (선택-VAL 폴백이 사전등록 기본) |
| `CES_DATA_DIR` | `data` (리포 루트 기준) | 원시 shot 자료 |
| `CES_SPLIT_DIR` | `data/splits` | `split_manifest.json` |
| `CES_STATS_DIR` | `data/.b1_w2cut_s42` | 정규화 통계 `metrics.json` 출처 (W2 처리 일치, FEAT-001 확정) |
| `CES_OUTPUT_DIR` | `data/.b126` | per-sample SE npz 출력 |

- 정규화 통계는 `CES_STATS_DIR/metrics.json`에서만 읽는다(모델 가중치는 읽지 않는다 — 세 arm은
  model-free). 자료/통계/split이 없으면 **loud 실패**(합성·mock 자료 금지).
- 유의성: `bootstrap_compare`의 `B = 10000`, `BOOTSTRAP_SEED = 12345`, shot 군집. 세 쌍별 대비는
  동일 rng 스트림을 순서대로 소비한다(결정성).
- 물리-타겟 규약: arm 예측과 타겟 모두 원 CSV 물리 단위. 타겟 물리값은 파일 배열의 원시값을
  직접 쓴다(모델 채점의 `denorm(norm(raw))`과 float32 왕복 수준에서만 다르며, GP 예측도 원시
  단위이므로 이 쌍이 더 정확하다).

### 7.2 합 커널(arm C) 하이퍼파라미터 격자 — verbatim

`kernels126.py`의 모듈 상수와 **글자 그대로 일치**한다(개방 격자 선택은 readout이 아니라
등록에 둔다). 성분별 길이척도·신호분산을 따로 두고, 백색잡음 분산은 공유한다.

```python
# ces_prediction/experiments/b126_kernel/kernels126.py
_SUM_LS32_GRID = (0.005, 0.01, 0.02)        # Matern-3/2 component length scales [s]
_SUM_LS52_GRID = (0.02, 0.04, 0.08)         # Matern-5/2 component length scales [s]
_SUM_SV32_GRID = (0.5, 1.0)                 # Matern-3/2 component signal variance
_SUM_SV52_GRID = (0.5, 1.0)                 # Matern-5/2 component signal variance
_SUM_NOISE_GRID = _GP_NOISE_GRID            # white-noise variance = (1e-4, 1e-3, 1e-2, 1e-1)
# per-sample exact-LML points = 3 * 3 * 2 * 2 * 4 = 144
```

단일 성분 arm(3/2, 5/2)은 동결 격자 `_GP_LS_GRID x _GP_NOISE_GRID`
(= (0.005, 0.01, 0.02, 0.04, 0.08) x (1e-4, 1e-3, 1e-2, 1e-1))를 신호분산 1 고정으로 쓴다.
Matern 5/2 상관함수는 `k = (1 + a + a^2/3) exp(-a)`, `a = sqrt(5)/ls * dist`.

### 7.3 TEST 동결

`CES_SPLIT_TAG=val`이 **사전등록 선택-VAL 폴백**(optimism caveat)이자 기본값이다. TEST
(`CES_SPLIT_TAG=test`)는 저자가 헤드라인 readout을 승인할 때, 이 문서의 판정 규칙(§4)을
사전 고정한 상태로 **후보당 최대 1회**만 채점한다.

### 7.4 정확한 명령줄

리포 루트에서 (PowerShell, env는 세션에 설정하거나 러너 기본값 사용):

```
py ces_prediction/experiments/b126_kernel/run126.py
```

러너는 `CES_*`를 읽어(기본값은 위 표와 동일) `build_clean_val_subset`로 모집단을 만들고, 세
arm을 동일 행에서 채점한 뒤 `docs/paper/b126_kernel.json`과 `data/.b126/kernel_errors_<split>.npz`를
쓴다. GPU/torch.cuda 호출·모델 가중치 로드는 없다.

## 8. 등록 불변 규칙

이 문서는 **커밋 후 편집하지 않는다**. 실행 과정에서 드러나는 개방 선택(예: 추가 격자, 이웃 수
변형, 민감도 분석)은 `PREREGISTRATION_B126_ADDENDUM1.md`에 readout **전에** 추가한다.
