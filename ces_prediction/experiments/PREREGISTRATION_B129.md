# B129 — 인과 GP 평균의 해부와 커널 대비의 dt bin별 판독 사전등록 (v1, 2026-11-30; 커밋 전 개정 2026-12-01)

## 0. 지위

- AGENTS.md "register before running"에 따라 **어떤 B129 실행보다 먼저** 커밋하고 푸시한다. 커밋 뒤에는
  이 문서를 고치지 않는다. 실행 중에 드러나는 열린 선택은 판독 **전에**
  `PREREGISTRATION_B129_ADDENDUM1.md`에 적어 커밋한다.
- **CPU 전용**이다(`CUDA_VISIBLE_DEVICES=-1`). torch를 import하지 않는다. GPU에서 도는 B125와 대기 중인 B128의
  프로세스·파일은 건드리지 않는다.
- **새 fit이 없다.** 저장된 결과만 읽는다: B126의 표본별 제곱오차, B105의 저장된 GP+fast(TX) VAL 예측, B75의
  저장된 인과 GP 배열 `G`, 그리고 `V1_r2_k0`에서 B119 anchor LSTM과 B117 direct LSTM이 저장한 VAL 예측(4.2절의 서술 표).
  인과 GP는 동결 코드(`baselines_interpolation.predict_gp_causal`)를 같은 이웃 집합에서
  다시 계산해 저장값과 대조할 뿐, 새 hyperparameter를 맞추거나 고르지 않는다. 3.4절의 평균 변형은 동결 GP가 이미 고른
  (ls, noise)와 가중치에서 결정적으로 계산하는 서술용 arm이며, 어느 것도 VAL에서 고르지 않고 estimator로 부르지 않는다.
- **탐색적(exploratory)이다.** Part K의 행은 B126이 이미 읽은 W2 선택-VAL이고, Part A의 행은 B105/B116 이후 선택에
  이미 쓰인 VAL이다. LSTM 서술 표의 VAL 행은 B117과 B119가 체크포인트(가장 낮은 VAL MSE의 epoch)를 고를 때 이미 썼다.
  결과는 원고에서 사후 진단으로 표시한다(`PAPER_DESIGN.md` 7절 8항).
- **TEST는 만들지도 채점하지도 않는다.** 이름에 `test`가 들어간 파일은 열지 않는다(`common129.no_test`).
- 실자료만 쓴다. 입력이 없거나 hash·재현 점검이 어긋나면 `SystemExit('FATAL: ...')`로 멈춘다.

## 1. 왜 하는가

**저자의 물음(2026-11-30).** LSTM 같은 다른 모델이 왜 같은 행에서 GP+fast(TX, 한국어 원고 표시명 GP-Boost-Multi)의
평균 오차 아래로 내려가지 못하는가. 인과 GP의 사후 평균이 어떻게 만들어지는지(평균을 구하는 방식)에서 그 까닭을
보고, 적어도 그것보다 나은 것이 가능한지 확인한다.

**알려진 것(수치는 파일로만 인용한다).**

- 모델 간 비교 기록: `docs/paper/b119_comparison.md`(LSTM 대 TX), `docs/paper/b117_training.md`,
  `PROJECT_KNOWLEDGE.md` 4.48절(D1에서 읽은 신경망과 2단계 estimator).
- B126(`docs/paper/b126_kernel.md`, `docs/paper/b126_kernel.json`): 같은 W2 선택-VAL 행에서 Matern 5/2와 3/2+5/2 합
  커널의 Matern 3/2 대비 skill 구간. B126 등록 5절은 5/2가 매끄러운 구간에서 추세를 더 잘 외삽하리라 기대했다.
  결과 방향에 대한 **시험되지 않은 설명**은 "인과 GP는 마지막 관측 뒤로 외삽하며, 더 매끄러운 5/2는 기울기를 더
  오래 끌고 간다"이다. 이 설명이 맞다면 5/2의 손실은 마지막 관측에서 멀어질수록(dt가 클수록) 커져야 한다.

**모르는 것.** (i) B126의 커널 차이가 dt에 따라 어떻게 나뉘는가. (ii) 인과 GP 평균이 실제 행에서 마지막 값,
기울기, 16점 평균에 얼마씩 무게를 두는가. (iii) TX의 트리 보정이 GP 평균의 어느 성분이 틀린 행에서 오차를
줄이는가. (iv) 행마다 고르는 (ls, noise) 격자 안에서 사후에 가장 좋은 점을 골랐다면 TX보다 낮았을까(상한).
(v) 평균을 구하는 방식만 바꾸면, 곧 이웃이 받지 않은 가중치 (1 − sumw)를 16점 평균 대신 마지막 값이나 GLS 평균에
주면 인과 GP의 오차가 달라지는가, 그리고 TX와의 차이가 줄어드는가. (vi) 같은 행에서 LSTM의 오차는 어느 입력 상태에서
TX보다 커지는가, 그리고 GP 평균의 되돌림(C1 행)과 기울기 외삽(C3 행)에서 LSTM의 오차는 GP, TX와 어떤 부호를 갖는가.

**LSTM 쪽 판독의 범위.** 저자의 물음은 LSTM 쪽을 포함하므로 (vi)를 판정 없는 서술 표로 잰다(4.2절 "진술 밖의 보고",
json 키 `lstm`). 저장된 LSTM VAL 예측은 설계 `V1_r2_k0` 하나에만 있다: B119 anchor LSTM
(`data/.b119/val/V1_r2_k0_{rule}.npz`)과 B117 direct LSTM(`data/.b117_focused/val/V1_r2_k0_{rule}.npz`), 각각 fit
하나(seed 1701)다. 그래서 이 표는 V1_r2_k0에서만 실행하고 `V2_s1_k0`, `V3_q3`, `V4a`는 `NOT RUN`으로 적는다. 두 모델의
체크포인트는 이 VAL 행으로 골랐으므로 표는 탐색적이며, 새 fit도 판정도 없다. 이 표가 답하는 것은 "같은 행, 같은
입력 층에서 LSTM의 오차가 TX보다 어디서 큰가"까지이고, 왜 그런지(학습량, 구조, 표본 크기)는 재지 않는다(B128의 몫).

**"GP 평균보다 나은 것이 가능한가"에 B129가 답하는 범위.** 세 갈래로만 답한다. (a) C4의 사후 격자 oracle: 채점값을
읽는 상한이라 도달 가능성을 말하지 않는다. (b) C5, C6: fit 없이 결정적으로 계산하는 두 인과 변형(3.4절)이 같은
행에서 인과 GP와 TX에 견주어 어떤 skill을 갖는가. 판정은 D10과 묵은 규칙 D300 두 곳에서 한다(`VARIANT_RULES`, 4.2절).
(c) 고정 격자점 표: 20개 격자점 각각을 모든 행에 고정해 쓴 예측의
skill을 **모두** 보고하고, 하나를 고르지 않는다. 이 셋은 모두 선택에 이미 쓰인 VAL에서 읽으므로 탐색적이다. 어느
변형의 구간이 0 위에 있어도 그것은 별도 등록과 TEST 판독이 필요한 후보일 뿐이고, B129는 새 estimator를 내놓지
않는다. TRAIN에서 맞추는 선택기나 다른 likelihood처럼 fit이 필요한 개선은 B129의 범위 밖이다
(`docs/paper/b129_plan.md` 4절).

**C5, C6이 잴 수 있는 것의 한계.** 두 변형은 동결 GP가 16점 평균 중심의 likelihood로 고른 (ls, noise)와 가중치 w를
그대로 쓰고, 이웃이 받지 않은 몫 (1 − sumw)을 받는 상수만 바꾼다. 그래서 답하는 물음은 "같은 가중치에서 되돌림의
목표만 바꾸면 오차가 달라지는가"까지다. 사전 평균을 바꾼 GP가 자기 likelihood로 다시 고를 (ls, noise)와 그에 따른 w는
재지 않는다. 변형의 효과는 (1 − sumw)에 비례하므로 sumw가 1에 가까운 D10은 지렛대가 가장 작은 규칙이다. 그래서
묵은 규칙 가운데 가장 짧은 D300을 둘째 판정 규칙으로 실행 전에 고정했다(VAL에서 고르지 않음). D10이나 D300의 판독을
다른 규칙으로 일반화하지 않는다. D50, D100, D650, D1000, S의 변형 skill은 판정 없이 표에만 싣는다.

**`PAPER_DESIGN.md` 1절 안의 자리.** 질문 1(어느 estimator의 오차가 가장 낮은가; 기준은 hold, 인과 GP, 보간)과
2026-11-26 저자 명시의 모델 비교 기준("오차가 커지는 구간은 당시 관측할 수 있는 입력 상태의 특성으로 설명한다").
성립하지 않는 곳은 질문 5에 둔다. 줄거리는 다시 짜지 않는다.

## 2. 자료와 행

### Part K (커널 대비의 dt bin별 판독)

- `data/.b126/kernel_errors_val.npz`: 표적 T ∈ {`CES_TI`, `CES_VT`}마다 키 `{T}_shot`, `{T}_dt_ms`, `{T}_y_true`,
  `{T}_se_matern32`, `{T}_se_matern52`, `{T}_se_matern32_plus_matern52`.
- `docs/paper/b126_kernel.json`: `split`, `env`, `consistency_matern32_vs_predict_gp_causal`, `per_target[T].n`,
  `per_target[T].contrasts[...].skill_point`.
- 모집단: B126의 W2 선택-VAL(`CES_SPLIT_TAG=val`), 두 표적. `dt_ms`는 B126이 기록한, 행의 시각과 그 앞의 가장
  가까운 관측 시각의 차(ms)다. `{T}_shot`은 파일(방전) 번호다.

### Part A (인과 GP 평균의 해부)

- 행: `data/.b73/rows.npz`(`common75.rows_lean()`; 키 `fidx`, `grow`, `gi`, `y`, `shot`, `clus`, `blk`, `tstep`,
  `tg_F`, `tg_L5`). 표적 F(`tg_F`), 군집 `clus`, 방전 `fidx`.
- 격자: `data/.b73/grid.npz`(`common75.grid_lean()`; `off`, `time`, `ti`, `seg`, `fidx`, `grow`, `names`).
- 저장된 인과 GP: `data/.b75/inputs/{rule}.npz`의 `G`(R행 순서).
- 저장된 TX VAL: `data/.b105/trees/{unit}/{rule}__F__val.npz`(키 `idx` = R행 번호, `est` = TX, 2차원이면 0열),
  SHA-256은 같은 폴더 `complete.json['files'][name]`과 같아야 한다.
- 설계 단위 넷: `V1_r2_k0`, `V2_s1_k0`, `V3_q3`, `V4a`. 가용 규칙 일곱: `D10`, `D50`, `D100`, `D300`, `D650`,
  `D1000`, `S`. 표적 F, **VAL만**.
- 각 설계는 B105 전문 트리의 저장 단위 하나다(V1은 재분할 r2의 fold k0 하나). `PAPER_DESIGN.md` 7절 1항의 "네
  설계의 표 전체"(모든 fold)가 아니며, 무작위·묶음 차단 설계에서 재분할이나 배정을 먼저 뽑는 구간도 아니다.
  이 한계를 표 제목에 적는다.

### Part A의 LSTM 서술 표 (V1_r2_k0만)

- `data/.b119/val/V1_r2_k0_{rule}.npz`(B119 anchor LSTM)와 `data/.b117_focused/val/V1_r2_k0_{rule}.npz`(B117 direct
  LSTM), 일곱 규칙. 키는 `data116.common_row_support(unit, rule, 'val')`의 `idx`, `cluster`, `discharge`, `truth`, `gp`와
  `prediction`(eV)이다(`b119_resume/resume119.py`, `b117_lstm_focus/train117.py`의 `{**support, 'prediction': ...}`).
  VAL 파일에는 `GP_fast_boost`가 없다(그 키는 TEST 파일에만 있고, B129는 TEST 파일을 열지 않는다). SHA-256은 각 폴더
  `fit_complete.json['files']['val/V1_r2_k0_{rule}.npz']`와 같아야 하고, `fit_complete.json`은 `all_pass`가 참이고
  `TEST_accessed`가 거짓이어야 한다.
- `idx`는 B112의 익명 행 번호다. R행 r의 익명 번호는 `data/colab_b111/private_map.json`의 `row_codes[r]`이고, R행은
  `row_inverse[idx]`다. 이 파일의 SHA-256은 `data/colab_b112/private_map.json['mapping_source_sha256']`과 같아야 한다
  (`data116._row_mapping`과 같은 묶음).

Part K와 Part A는 모집단(W2 선택-VAL 대 D1 VAL)과 표적(CES_TI/CES_VT 대 F)이 다르다. 두 부분의 수치를 합치거나
서로 견주지 않는다.

## 3. 정의

### 3.1 인과 GP의 사후 평균을 가중치로 쓰기 (`gpw129.py`)

`predict_gp_causal`은 행의 시각 t*보다 앞선 관측 가운데 t*에 가장 가까운 최대 16개 (t_i, v_i)를 남기고,
그 집합 안에서 mu = mean(v), sd = std(v)로 표준화한 뒤, Matern-3/2 상관 K(ls)와 백색잡음 noise를 격자
`_GP_LS_GRID = (0.005, 0.01, 0.02, 0.04, 0.08)` s × `_GP_NOISE_GRID = (1e-4, 1e-3, 1e-2, 1e-1)`(20점, ls 바깥 루프,
noise 안쪽 루프)에서 행마다 정확한 log marginal likelihood로 고른다(엄격한 `>`; 같은 값이면 앞선 격자점이
남는다; jitter `_GP_JITTER = 1e-8`). 사후 평균은

    pred = mu + sd * k*^T (K + (noise + jitter) I)^-1 (v - mu) / sd
         = mu + sum_i w_i (v_i - mu),          w = (K + (noise + jitter) I)^-1 k*
         = (1 - sumw) mu + sum_i w_i v_i,      sumw = sum_i w_i

이다. 가중치 w는 시각과 고른 (ls, noise)에만 달려 있고 값에는 달려 있지 않다(값은 (ls, noise)의 선택과 mu를
통해서만 들어온다). sd는 상쇄된다.

**분해.** 이웃을 시각 순으로 놓고, H = 가장 최근 값, v2 = 그 앞의 값, w1, w2 = 그 가중치라 하면

    a   = w1 + w2,   b = -w2
    R_c = -(1 - a)(H - mu)                 수준이 16점 평균 쪽으로 되돌아가는 몫
    S_c = b (H - v2)                       마지막 두 값의 기울기를 이어 가는 몫
    Q_c = sum_{i>=3} w_i (v_i - mu)        나머지 이웃의 몫
    pred = H + R_c + S_c + Q_c

이다(항등식; 가중치 형태 pred_w = mu + w @ (v - mu)에서 성립한다).

**성분의 방향.** a < 1이면 R_c는 H에서 mu 쪽을 가리키고(평균 쪽 되돌림), a > 1이면 mu에서 멀어지는 쪽을 가리킨다.
b > 0이면 S_c는 마지막 두 값의 기울기 방향이고(기울기를 이어 감), b < 0이면 그 반대다. C1–C3(4.2절)은 해석이
성립하는 행(C1/C2는 a < 1, C3은 b > 0)만 쓰고, 빠진 행의 수와 몫을 json에 적는다.

**경우(case).** `gp`(위 식), `constant`(sd <= 0, pred = mu; w1 = 1, 다른 가중치 0, 성분 0, sumw = NaN),
`fallback_single`(앞선 관측 1개, pred = 지속값; w1 = 1, 성분 0, sumw = 1), `fallback_nonfinite`(어느 격자점도 유한한
예측을 주지 않음, pred = 지속값; fallback_single과 같이 다룬다), `no_past`(앞선 관측 없음, pred = NaN), 저장 부호
`no_visible`(가용 규칙에서 보이는 값이 없는 행).

### 3.2 사후 격자 oracle

`gp` 행마다 20개 격자점의 예측 pred_g = mu + sd * k*^T alpha(물리 단위)를 모두 저장하고,
SE_oracle = min_g (pred_g - y)^2로 둔다(`gp`가 아닌 행은 SE_oracle = G의 SE). **oracle은 채점값 y를 읽으므로
estimator가 아니라 서술적 상한이다.** "행마다 격자 안의 (ls, noise)를 사후에 가장 잘 골랐다면"의 오차이며,
인과적으로 도달 가능한 값이 아니다.

### 3.3 오차와 층

y = `tg_F[idx]`, e_GP = G - y(저장된 G), e_TX = TX - y, e_H = H - y, e_LSTM = (저장된 LSTM 예측) - y(V1_r2_k0만).
층은 **입력과 추정에서만** 정한다: 보이는 값의
나이 age_ms = (t* - 마지막 보이는 관측 시각) × 1000, sumw, |R_c|, |S_c|, 고른 ls, 고른 noise. 채점값이나 그 뒤의
값으로 층을 정하지 않는다(`PAPER_DESIGN.md` 7절 4항). oracle은 층이 아니라 행별 SE로만 쓴다.

bin은 모두 오른쪽 닫힘 (lo, ub]과 마지막 열린 bin (last, inf)이며 이름표는 `compare_baselines.py`의 꼴이다
(`common129.bin_index`):

| 층 | 경계 | 가장 낮은 bin | 열린 bin |
|---|---|---|---|
| dt (Part K) | `K_BIN_EDGES_MS = (15.0, 25.0, 35.0, 55.0, 105.0)` | (0,15] | (105,inf) |
| age_ms (Part A) | `AGE_EDGES_MS = (15.0, 25.0, 35.0, 55.0, 105.0, 305.0, 655.0, 1005.0)` | (0,15] | (1005,inf) |
| sumw | `SUMW_EDGES = (0.25, 0.5, 0.75, 0.9, 1.0)` | (-inf,0.25] | (1,inf) |
| \|R_c\|, \|S_c\| (eV) | `COMP_EDGES_EV = (10.0, 30.0, 100.0)` | [0,10] (왼쪽 닫힘) | (100,inf) |
| ls | 격자 다섯 값 + `not gp` | | |
| noise | 격자 네 값 + `not gp` | | |

어느 bin에도 들지 않는 값(NaN 등)은 -1을 받는다: age는 `undefined` 층(있을 때만), sumw는 `undefined (constant)` 층.

### 3.4 평균을 구하는 방식의 결정적 인과 변형 (`gpw129.mean_variants`)

인과 GP의 평균은 이웃이 받지 않은 가중치 (1 − sumw)를 16점 평균 mu에 준다. 같은 행에서 동결 GP가 고른 (ls, noise)와
같은 w를 그대로 쓰고, 그 몫을 받는 상수만 바꾼 두 변형을 계산한다(A = K + (noise + jitter) I, 고른 격자점):

    pred_hprior = H + sum_i w_i (v_i - H)          = (1 - sumw) H     + sum_i w_i v_i    사전 평균 = 마지막 보이는 값
    pred_ok     = m_gls + sum_i w_i (v_i - m_gls)  = (1 - sumw) m_gls + sum_i w_i v_i    ordinary kriging
    m_gls       = 1^T A^-1 v / 1^T A^-1 1                                                 GLS 평균

두 변형의 가중치는 합이 1이다. 둘 다 결정적이고 행의 시각 앞의 보이는 값만 쓰며(인과), 새 hyperparameter를 맞추거나
고르지 않는다. `gp`가 아닌 행(fallback, constant)에서는 두 변형 모두 저장된 G다.

**고정 격자점.** 규칙 D10에서, 20개 격자점 각각을 모든 `gp` 행에 고정해 쓴 예측 pred_g(3.2절에서 이미 저장)를 하나의
arm으로 보고, `gp`가 아닌 행이나 pred_g가 유한하지 않은 행은 저장된 G를 쓴다. **20개를 모두** 보고하며, 가장 낮은 것을
고르거나 표시하지 않고, 어떤 격자점도 estimator로 부르지 않는다. 한 설계에서 고른 점을 다른 설계에 옮기는 판독도 하지
않는다.

이 변형들은 VAL에서 서술용 arm이다. 판정은 C5, C6에서 `VARIANT_RULES = ('D10', 'D300')`의 두 규칙 각각 4절의 구간
규칙 그대로 읽고, 다른 규칙의 변형 skill과 고정 격자점 표에는 판정을 두지 않는다. 변형이 답하는 범위는 1절 끝 문단과 같다:
(ls, noise)와 w는 동결 GP의 것이며, 사전 평균을 바꾼 GP의 likelihood 재선택은 재지 않는다.

## 4. 진술, 판정 규칙, 예상

결과는 점추정, 95 % 구간, 구간이 0을 배제하는지로 적는다. 판정 이름: `HOLDS`(구간이 예측한 쪽), `DOES NOT HOLD`
(구간이 반대쪽), `NULL`(구간이 0을 포함), `NOT READ`(읽을 수 없음). C4는 `TX_BEYOND_GRID`, `GRID_BEYOND_TX`,
`NULL`을 쓴다. C5, C6 곁의 TX 대비 판독은 `LOWER_MSE_THAN_TX`(하한 > 0), `HIGHER_MSE_THAN_TX`(상한 < 0), `NULL`을
쓴다.

### 4.1 Part K: K1–K4 (`kernel_dt129.py`)

- **bin별 표.** 표적 → 대비 → bin의 고정 순서로, 행 수, 방전 수, 세 arm의 RMSE, 판독 가능 여부
  (행 >= `K_MIN_ROWS = 200`이고 방전 >= `K_MIN_SHOTS = 20`). 판독 가능한 bin에서만
  `bootstrap_compare._bootstrap(shot, se_variant, se_base, rng)`(B = `bootstrap_compare.B` = 10000)를 부르고,
  rng는 **하나** `np.random.default_rng(12345)`(`bootstrap_compare.BOOTSTRAP_SEED`)를 그 순서대로 소비한다.
  표적 순서 `CES_TI`, `CES_VT`; 대비 순서 `matern52_vs_matern32`, `matern32_plus_matern52_vs_matern32`; bin은
  짧은 쪽부터. skill = 1 − ΣSE_variant / ΣSE_base(방전별 합).
- **진술량 D.** D = skill(판독 가능한 bin 가운데 dt가 가장 긴 bin, (0,15] 제외) − skill((0,15]). 두 bin의 방전을
  **함께** 다시 뽑는다(한 bin에 없는 방전은 그 bin에 0의 합을 더한다; `common129.paired_bin_diff`). B = 10000,
  rng = `np.random.default_rng([12346, zlib.crc32((T + contrast_key).encode())])`(`K_DIFF_SEED = 12346`;
  `contrast_key`는 `matern52_vs_matern32` 또는 `matern32_plus_matern52_vs_matern32`, 구분자 없이 이어 붙임).
  쓰인 bin을 json에 적는다. (0,15]가 판독 불가이거나 그 뒤에 판독 가능한 bin이 없으면 `NOT READ`.
- **군집.** B126 npz에는 파일(방전) 번호만 있으므로 Part K는 B126과 똑같이 **방전**을 다시 뽑는다. Part A와 다른
  점이며, `PAPER_DESIGN.md` 7절 3항의 shot 군집 구간이 아니다.

| 진술 | 표적 | 대비 | 예측 | 판정 |
|---|---|---|---|---|
| K1 | CES_TI | Matern 5/2 vs 3/2 | D < 0 | 상한 < 0 → HOLDS; 하한 > 0 → DOES NOT HOLD; 0 포함 → NULL |
| K2 | CES_VT | Matern 5/2 vs 3/2 | D < 0 | 같음 |
| K3 | CES_TI | 3/2+5/2 합 vs 3/2 | D < 0 | 같음 |
| K4 | CES_VT | 3/2+5/2 합 vs 3/2 | D < 0 | 같음 |

**예상.** K1/K2: 1절의 설명이 맞다면 5/2의 3/2 대비 손실은 dt와 함께 커지고 D < 0이다. 이 설명을 뒤집는 결과는
D의 구간이 0 위에 있거나 0을 포함하는 것이다. 손실이 짧은 dt에 몰려 있다면(가장 짧은 bin의 skill이 가장 낮다면)
외삽 길이가 아니라 가까운 잡음을 따라가는 성질(noise-chasing)을 가리킨다. K3/K4: 합 커널은 5/2 성분을 가지므로
같은 방향일 수 있으나, B126의 합 격자에서 3/2 성분의 ls는 (0.005, 0.01, 0.02) s뿐이어서 단일 3/2 커널(ls 0.04,
0.08 s 포함)을 포함하지 않는다. 방향은 불확실하다. 행 수가 긴 dt에서 적을 수 있어(특히 CES_VT) `NOT READ`나
넓은 구간이 나올 수 있다.

### 4.2 Part A: C1–C6 (`anatomy129.py`)

규칙 `STATEMENT_RULE = 'D10'`, 네 설계 각각, 구간은 `A_BOOT_B = 20000`회. C5, C6은 `VARIANT_RULES = ('D10', 'D300')`의
두 규칙 각각에서 같은 판정 규칙으로 읽는다(json 키 `C5`, `C6`은 D10, `C5_D300`, `C6_D300`은 D300). C1–C4는 D10에서만 읽는다.
**구간의 기록은 shot 군집**
(`rows.npz`의 `clus`: 연속한 shot 번호의 차가 3 이하)을 다시 뽑은 것이고, 방전(`fidx`)을 다시 뽑은 구간을 곁에
싣는다. 판정은 shot 군집 구간으로 읽는다. rng는 양(量)마다 하나:
`np.random.default_rng([129, zlib.crc32(name.encode())])`(`A_SEED = 129`), name은 `'{unit}|D10|C1'`…`'{unit}|D10|C6'`,
C5, C6의 TX 대비 구간은 `'{unit}|D10|C5|over_tx'`, `'{unit}|D10|C6|over_tx'`, D300에서는 `'{unit}|D300|C5'`,
`'{unit}|D300|C6'`, `'{unit}|D300|C5|over_tx'`, `'{unit}|D300|C6|over_tx'`, 방전 구간은 name 뒤에 `':discharge'`.
군집 평균 = Σx / 행 수(군집별 합을 다시 뽑음); 비율 = Σnum / Σden. **판독 문턱**: C1–C3은 선택된 행이
`A_MIN_ROWS = 200` 이상이고 shot 군집이 `A_MIN_CLUSTERS = 20` 이상일 때만 읽고, 아니면 `NOT READ`(점추정도 적지 않음).
층 표의 구간도 같은 문턱(행 200, shot 군집 20)이다. C4–C6은 그 설계의 그 규칙 VAL 전체 행이므로 늘 읽는다.

| 진술 | 행 | 양 | 예측과 판정 |
|---|---|---|---|
| C1 평균 쪽 과잉 복귀 | \|R_c\| > 30 eV (`C_THRESHOLD_EV = 30.0`)이고 a < 1 | 군집 평균 e_GP · sign(R_c) | > 0; 하한 > 0 → HOLDS, 상한 < 0 → DOES NOT HOLD, 그 밖 NULL |
| C2 TX가 그것을 되돌림 | C1과 같은 행 | 군집 평균 (e_TX − e_GP) · sign(R_c) | < 0; 상한 < 0 → HOLDS, 하한 > 0 → DOES NOT HOLD, 그 밖 NULL |
| C3 기울기 지나침 | \|S_c\| > 30 eV이고 b > 0 | 군집 평균 e_GP · sign(S_c) | > 0; 하한 > 0 → HOLDS, 상한 < 0 → DOES NOT HOLD, 그 밖 NULL |
| C4 격자 oracle 상한 | 그 설계의 D10 VAL 전체 | (ΣSE_oracle − ΣSE_TX) / ΣSE_GP (= skill(TX/GP) − skill(oracle/GP)) | 하한 > 0 → TX_BEYOND_GRID, 상한 < 0 → GRID_BEYOND_TX, 그 밖 NULL |
| C5 사전 평균 = 마지막 값 | 그 설계의 D10 VAL 전체 | 1 − ΣSE_hprior / ΣSE_GP; 곁에 1 − ΣSE_hprior / ΣSE_TX | > 0; 하한 > 0 → HOLDS, 상한 < 0 → DOES NOT HOLD, 그 밖 NULL; TX 대비는 LOWER_MSE_THAN_TX / HIGHER_MSE_THAN_TX / NULL |
| C6 ordinary kriging | 그 설계의 D10 VAL 전체 | 1 − ΣSE_ok / ΣSE_GP; 곁에 1 − ΣSE_ok / ΣSE_TX | C5와 같음 |
| C5 (D300), json `C5_D300` | 그 설계의 D300 VAL 전체 | C5와 같은 양 | C5와 같음 |
| C6 (D300), json `C6_D300` | 그 설계의 D300 VAL 전체 | C6과 같은 양 | C5와 같음 |

e_GP = G − y이므로 C1의 양이 양수라는 것은 오차가 당김(R_c)과 같은 부호, 곧 예측이 평균 쪽으로 지나치게 끌렸다는
뜻이다. C2의 양이 음수라는 것은 TX의 보정(TX − G)이 그 당김의 반대쪽, 곧 마지막 값 쪽으로 예측을 되돌린다는 뜻이다.
C3의 양이 양수라는 것은 오차가 이어 간 기울기와 같은 부호라는 뜻이다. C1–C3마다 문턱을 넘은 행 수, 부호 조건으로
빠진 행 수(C1/C2는 a >= 1, C3은 b <= 0)와 그 몫을 json에 적는다.

진술마다 설계별 점추정·구간·판정과 "k of 4 designs"(C1, C3, C5, C6과 그 D300 판독은 HOLDS의 수, C4는 판독별 수,
C5와 C6의 TX 대비는 규칙마다 판독별 수)를 적는다. **C2의 k는 C1이 HOLDS인 설계 가운데에서만 센다**(json
`holds_in_k_of_4`와 `designs_where_C1_holds`; C1이 HOLDS가 아닌 설계의 C2는 표에 싣되 세지 않는다). 어느 설계도
primary가 아니다.

**예상(정직하게).**

- C1: 방향이 불확실하다. 이웃이 16개 안팎이고 마지막 관측 뒤로 외삽하면 sumw < 1이 되어 예측이 16점 평균 쪽으로
  끌린다. 그 뒤의 값이 H 가까이 머문다면 C1이 성립한다. 수준이 실제로 평균 쪽으로 돌아온다면 NULL이나
  DOES NOT HOLD다. 성립하면 "평균을 구하는 방식"의 되돌림이 GP 오차의 한 원천이다.
- C2: C1이 성립할 때만 해석한다. 성립하면 TX의 트리 보정이 그 되돌림을 일부 되돌린다는 뜻이고, TX가 GP 아래로
  내려가는 기전 하나를 입력 상태로 설명한다.
- C3: 1절의 설명(기울기를 끌고 가는 것이 손해)과 같은 방향이면 성립한다. 방향은 불확실하다. 성립하면 기울기
  감쇠가 후보가 된다(`docs/paper/b129_plan.md` 4절, 제안일 뿐).
- C4: oracle은 20개 예측 가운데 채점값으로 하나를 고르므로 매우 낙관적이다. GRID_BEYOND_TX가 그럴듯하다. 그
  경우에도 뜻은 "격자 안의 선택만 바꿔도 TX에 이를 여지가 상한으로는 있다"일 뿐 도달 가능성이 아니다.
  TX_BEYOND_GRID이면 TX의 보정은 GP hyperparameter를 어떻게 골라도 얻을 수 없는 정보(빠른 진단과 이력의 스칼라)를
  쓴다는 뜻이고, GP의 선택기만 고쳐서는 TX에 이르지 못한다.
- C5: C1이 성립하면 C5도 양수일 것이다(되돌림의 목표를 마지막 값으로 옮기므로). D10에서는 나이가 짧아 sumw가
  1에 가까운 행이 많을 수 있고, 그러면 변형의 차이가 작아 NULL이 그럴듯하다. 방향은 불확실하다.
- C6: GLS 평균은 시간상 몰려 있는 이웃의 무게를 줄인 평균이다. 16점 평균과의 차이가 작다면 NULL이 그럴듯하다.
  방향은 불확실하다.
- C5, C6 (D300): 이력이 묵어 sumw가 1에서 먼 행이 많으므로 세 예측의 차이가 D10보다 크고 구간이 0을 배제하기 쉽다.
  방향은 불확실하다. 그 사이 수준이 마지막 값 근처에 머물렀다면 C5가 성립하고, 16점 평균 쪽으로 돌아왔다면
  DOES NOT HOLD다. D10과 D300의 판정이 다르면 둘을 함께 적고 어느 쪽도 일반화하지 않는다.
- C5, C6의 TX 대비: 두 변형은 빠른 진단을 쓰지 않으므로 두 규칙 모두 HIGHER_MSE_THAN_TX가 그럴듯하다.
  LOWER_MSE_THAN_TX나 NULL이면 동결 가중치에서 되돌림의 목표만 바꾼 것으로 그 규칙의 TX와의 차이가 보이지 않는다는
  뜻이며, 별도 등록과 TEST 판독이 필요하다.
- 고정 격자점 표: 판정이 없다. 어느 점의 skill 구간이 0 위에 있으면 "행마다 고르는 것보다 하나로 고정하는 편이 이
  VAL에서 낮았다"는 서술일 뿐이며, 그 점을 고르는 것은 VAL 선택이므로 estimator가 아니다.
- LSTM 서술 표: 판정이 없다. 저자의 물음은 LSTM의 평균 오차가 TX 아래로 내려가지 못한다는 기록에서 나왔으므로, 이
  VAL 행에서도 두 LSTM의 MSE가 TX보다 높을 것으로 예상한다(이 행에서의 방향은 아직 B129가 읽지 않았다). 그 초과분이
  나이가 긴 층이나 |R_c|, |S_c|가 큰 층에 몰리면 `docs/paper/b129_plan.md` 3절의 가설 1(행마다 고르는 hyperparameter)과
  2(불규칙 간격)와 맞는 서술이고, 층에 고르게 퍼지면 그 두 가설로는 설명되지 않는다. C1 행에서 LSTM의 (e − e_GP) · sign이
  TX의 C2처럼 음수라면 그 행에서 LSTM의 예측이 GP보다 마지막 값 쪽에 있다는 서술이다. 어느 경우도 V1_r2_k0 하나, 모델마다 fit 하나의
  서술이며 다른 설계로 옮기지 않는다.

**진술 밖의 보고(설계 × 규칙마다, 판정 없음).** 행·군집·방전 수; H, GP, TX, oracle의 MSE; skill TX/GP, oracle/GP,
GP/H와 그 구간(같은 B, rng name `'{unit}|{rule}|skill_tx_over_gp'` 등); case, ls, noise의 몫; sumw, a, b, |R_c|,
|S_c|, |Q_c|, age_ms, TX − G, |TX − G|의 사분위; 평균 부호 오차; 층(3.3절)마다 행·군집·방전 수, 행의 몫, GP SE의 몫,
(GP SE − TX SE)의 몫, GP/TX/oracle/두 변형의 MSE, 평균 e_GP, 평균 e_TX, 그리고 행 >= `A_MIN_ROWS = 200`이고 shot
군집 >= `A_MIN_CLUSTERS = 20`일 때만 skill TX/GP와 구간(rng name `'{unit}|{rule}|stratum|{family}|{label}'`), 아니면
`NOT READ`. 설계 × 규칙마다 두 변형(3.4절)의 MSE와 skill(변형/GP, 변형/TX; rng name
`'{unit}|{rule}|skill_hprior_over_gp'` 등)과 구간(D10, D300에서는 C5, C6의 판정과 함께, 다른 규칙에서는 판정 없이).
**D10과 D300에서 변형 skill의 기록 구간은 C5/C6 진술의 구간이다**(rng name `'{unit}|{rule}|C5'`, `'...|C5|over_tx'` 등).
json의 `mean_variants`에는 같은 양을 다른 rng name으로 낸 구간도 남지만 판독하지 않는다. 보고서의 변형 표는 그 두
규칙의 칸에 점추정과 기록 구간을 가리키는 말만 싣고, 원고 숫자는 진술 키에서 가져온다. D10에서 고정 격자점 20개
모두의 MSE, skill(격자점/GP), skill(격자점/TX)
과 구간(rng name `'{unit}|D10|fixed_grid|{g}|over_gp'`, `'...|over_tx'`, g = 0..19, 격자 순서는 3.1절).

**LSTM 서술 표(json `lstm`, 판정 없음; `V1_r2_k0`만, 다른 세 설계는 NOT RUN).** 모델 둘(`B119_anchor_lstm`,
`B117_direct_lstm`; `common129.LSTM_MODELS`), 일곱 규칙 각각, 같은 R행(저장된 TX 파일의 행)에서:
행·군집·방전 수; GP, TX, 두 LSTM의 MSE와 평균 부호 오차; 모델마다 skill LSTM/TX와 skill LSTM/GP와 구간(같은 B, shot
군집 기록, 방전 곁; rng name `'V1_r2_k0|{rule}|lstm|{model}|over_tx'`, `'...|over_gp'`). 층(3.3절, Part A와 같은 층과
경계)마다 행·군집·방전 수, 행의 몫, GP와 TX의 MSE, 평균 e_GP와 e_TX, 모델마다 MSE, 평균 e_LSTM, LSTM SE의 몫,
(LSTM SE − TX SE)의 몫, 그리고 행 >= 200이고 shot 군집 >= 20일 때만 skill LSTM/TX와 구간(rng name
`'V1_r2_k0|{rule}|lstm|stratum|{family}|{model}|{label}'`), 아니면 `NOT READ`. D10의 C1 행과 C3 행(4.2절 표의 행 선택
그대로)에서 군집 평균 e · sign(R_c)(C1 행) 또는 e · sign(S_c)(C3 행)과 (e − e_GP) · 같은 부호를 두 LSTM에 대해,
TX에 대해서는 C1–C3에 없는 것(C1 행의 e_TX · sign, C3 행의 e_TX · sign과 (e_TX − e_GP) · sign)만 싣는다(rng name
`'V1_r2_k0|D10|lstm|C1_rows|{arm}|e'`, `'...|minus_gp'`, arm은 `TX` 또는 모델 이름; 같은 읽기 문턱). GP의 값은 C1, C3
진술이고 C1 행의 TX − GP는 C2이므로 다시 계산하지 않는다(이중 구간을 만들지 않는다). 행 정렬 점검(5절)을 통과한
행만 쓰며, 이 표에는 상태 이름(HOLDS 등)을 쓰지 않는다.

## 5. 통계 전 점검 (하나라도 어긋나면 멈춘다)

Part K (`kernel_dt129.py`):

1. 핀 env 점검(8절).
2. `analyze_gap.py`의 `BIN_EDGES_MS`를 소스 텍스트에서 읽어(ast; `analyze_gap`은 torch를 import하므로 import하지
   않는다) `K_BIN_EDGES_MS`와 `[15.0, 25.0, 35.0, 55.0, 105.0]`과 같은지.
3. `bootstrap_compare.B == 10000`, `BOOTSTRAP_SEED == 12345`.
4. B126 json의 `split == 'val'`이고 `consistency_matern32_vs_predict_gp_causal.ok`가 참인지. `ENV_K`의 데이터 처리
   값이 B126 json `env`의 겹치는 키와 문자열로 같은지.
5. npz 키가 모두 있고, 행 수가 json `per_target[T].n`과 같고, 배열이 (n,)이며 유한하고, dt_ms > 0인지.
6. **binning 전에** 두 대비의 전체 모집단 skill이 json `skill_point`와 `K_GATE_ATOL = 1e-12` 안에서 같은지.
7. 모든 행이 어느 dt bin에 드는지.

Part A (`anatomy129.py`):

1. 핀 env 점검을 `common75` import **전에** 한다(`b73_targets/common.py`가 import 때 `CUDA_VISIBLE_DEVICES=''`와
   스레드 2를 설정하므로). scipy GP 도구(`_HAVE_GP`)가 있는지.
2. `common75`의 캐시 경로가 `common129`의 `rows.npz`, `inputs/`와 같은지. `rows.npz`, `grid.npz`, 일곱 `inputs`가
   있는지. 모든 입력과 코드 파일 다섯(`common129.py`, `gpw129.py`, `anatomy129.py`, `baselines_interpolation.py`,
   `common75.py`)의 SHA-256을 json에 적는다.
3. TX VAL 파일마다 SHA-256 = `complete.json['files'][name]`; `idx`/`est`가 있고 길이가 같으며, `idx`가 유일하고
   R행 범위 안이며, `est`가 유한한지.
4. 파일마다 `rows.npz`의 `gi == off[file] + grow`.
5. **재현.** 규칙마다 네 설계 VAL 행의 합집합 U에서, `stage_inputs.run_rule`과 같은 방식으로 파일별 격자를 자르고
   `common75.file_inputs`의 가시성 논리를 줄 단위로 따라(보이는 값이 행 t 이후에 있으면 멈춤) 이웃 집합 g16을 만든다.
   모든 U 행에서 다시 계산한 `predict_gp_causal`이 저장된 `G`와 `REPLAY_ATOL_EV = 1e-9` eV 안(NaN은 NaN과 같음).
   같은 행에서 분해의 기준점 H와 나이 age_ms가 같은 `inputs/{rule}.npz`의 `H`, `age`와 같은 1e-9 안.
6. `gp` 행마다 가중치 형태 pred_w와 재현값의 차, 분해 항등식의 잔차가 `WEIGHT_ATOL_EV = 1e-6` eV 안. 고른 격자점의
   pred_g가 재현값과 1e-9 eV 안.
7. 판독 단계: 각 설계의 TX 행이 U의 부분집합인지; 채점값, G, TX, H, 두 변형(`gp`가 아닌 행은 G)이 모두 유한한지.
8. LSTM 서술 표(replay 전에, 규칙과 모델마다): VAL 파일의 SHA-256 = `fit_complete.json['files']`, `fit_complete.json`의
   `all_pass` 참과 `TEST_accessed` 거짓; 2절의 키가 있고 길이가 같으며 `idx`가 유일하고 `prediction`이 유한한지;
   private map의 SHA-256 묶음과 `row_codes[row_inverse] == arange(R행 수)`; `row_inverse[idx]`의 행 집합이 같은 규칙
   `V1_r2_k0` TX 파일의 `idx`와 같은지(정렬한 int64 배열의 SHA-256을 json에 적는다); 정렬한 행에서 `truth`가 `rows.npz`
   `tg_F`와 비트 단위로 같은지; `cluster`와 `discharge`가 `rows.npz`의 `clus`, `fidx`와 같은 묶음(일대일 이름 바꿈)인지.
   하나라도 어긋나면 `SystemExit('FATAL: ...')`. 판정에 쓰지 않는 대조로, 파일의 `gp`와 저장된 `G`의 최대 차와 1e-9 eV를
   넘는 행 수를 적고, 넘는 행이 있으면 두 MSE를 모두 적는다. 파일에 `GP_fast_boost`가 있으면 저장된 B105 TX와 같은 방식으로
   대조하고(차가 있으면 두 MSE를 모두 적는다), 없으면(2절) 없다고 적는다.

점검 5–6이 통과한 규칙의 행별 결과는 `data/.b129/weights_{rule}.npz`와 영수증 `weights_{rule}.json`(입력·코드 hash,
npz hash, 점검 결과)에 저장하며, 영수증의 hash와 U가 같을 때만 다시 쓴다.

## 6. 결과에 따른 원고 문장

모두 사후 진단으로 표시하고(`Read after the fact on rows already used for selection, ...`), 수치는
`docs/paper/b129_kernel_dt.json`, `docs/paper/b129_anatomy.json`에서만 채운다. 문장은 질문 1의 인과 GP 기준선
설명 아래에, 성립하지 않는 곳은 질문 5에 둔다. 설계 이름을 적는다.

**K1/K2 (K3/K4는 커널 이름만 바꾼다).**

- HOLDS: "Read after the fact on the W2 selection-VAL rows, the skill of the Matern-5/2 causal GP relative to Matern-3/2
  for {target} changes by {D} [{lo}, {hi}] from the dt bin (0,15] ms to {bin} ms; the deficit of the smoother kernel
  grows with the time since the last CES value (discharge-resampled interval; validation designs not run)."
- DOES NOT HOLD / NULL: "... changes by {D} [{lo}, {hi}] from (0,15] ms to {bin} ms; the interval {lies above / contains}
  zero, so the stored errors do not show the deficit growing with dt. The measurement that would overturn this is the
  same per-bin contrast with an interval below zero on rows with more long gaps, for example the D1 rows under the stale
  rules D300 to D1000 in a separate registration."
- NOT READ: "The contrast could not be read beyond (0,15] ms for {target}: {n} rows in the longer bins."

**C1/C2/C3.**

- C1 HOLDS in k designs: "Where the causal-GP mean pulls the last value more than 30 eV towards the mean of its
  neighbours (rows with a < 1), its error has the sign of that pull, so the mean overshoots towards the neighbour
  mean: the clustered mean of e_GP sign(R_c) is {point} [{lo}, {hi}] eV under {design} ({k} of 4 designs;
  {share_excluded} of the rows over the threshold had a >= 1 and are excluded); part of the causal-GP error is the
  reversion built into its mean." 성립하지 않는 설계는
  이름과 구간을 함께 적고, 뒤집을 측정은 "the same clustered mean with an interval above zero in that design".
- C1 not holding in any design: "The reversion of the causal-GP mean towards its neighbour mean does not carry an
  error of its own sign: the clustered mean of e_GP sign(R_c) is {point} [{lo}, {hi}] eV ({design}); the measurement
  that would overturn this is an interval above zero on the same rows in any design."
- C2 (C1이 성립한 설계에서만 문장으로 쓰고, k는 그 설계들 가운데에서 센다; 4.2절): "On those rows the GP+fast
  correction moves the estimate back against the pull, towards the last value: the clustered mean of
  (e_TX - e_GP) sign(R_c) is {point} [{lo}, {hi}] eV ({design}; {k} of the {n_C1} designs where the reversion
  carries an error of its sign)." / 성립하지 않으면 "... the correction does not move the estimate back against the
  pull (clustered mean of (e_TX - e_GP) sign(R_c) {point} [{lo}, {hi}] eV); what GP+fast corrects is not this
  reversion; an interval below zero in that design would overturn this."
- C3 HOLDS: "Where the causal-GP mean carries the slope of the last two values forward by more than 30 eV (rows with
  b > 0), its error has the sign of the carried slope: the clustered mean of e_GP sign(S_c) is {point} [{lo}, {hi}] eV
  ({design}; {k} of 4; {share_excluded} of the rows over the threshold had b <= 0 and are excluded)." / 아니면 "... no
  error of the sign of the carried slope (clustered mean of e_GP sign(S_c) {point} [{lo}, {hi}] eV); slope carrying is
  not a measured source of error on these rows; an interval above zero in any design would overturn this."
- NOT READ: "C{n} could not be read in {design}: {n_rows} rows in {n_clusters} shot clusters (at least 200 rows and
  20 clusters are required)."

**C4.** 양은 (ΣSE_oracle − ΣSE_TX) / ΣSE_GP이므로 GRID_BEYOND_TX에서는 {point}가 음수, TX_BEYOND_GRID에서는
양수다. 세 문장 모두 이 차를 그 부호 그대로 "hindsight choice minus GP+fast"로 적는다.

- GRID_BEYOND_TX: "A hindsight choice of the length scale and noise among the 20 grid points of each row, which reads
  the scored value and is not an estimator, has a lower MSE than GP+fast: the MSE of the hindsight choice minus that
  of GP+fast is {point} [{lo}, {hi}] of the causal-GP MSE ({design}); the bound leaves room for a better causal
  selection of the GP hyperparameters, without showing that such a selection exists."
- TX_BEYOND_GRID: "GP+fast has a lower MSE than even the hindsight choice among the 20 grid points of each row: the
  MSE of the hindsight choice minus that of GP+fast is {point} [{lo}, {hi}] of the causal-GP MSE ({design}); what
  GP+fast adds cannot come from choosing the GP hyperparameters alone."
- NULL: "The MSE of the hindsight grid choice minus that of GP+fast is {point} [{lo}, {hi}] of the causal-GP MSE
  ({design}); the interval contains zero."

**C5/C6 (C6은 "ordinary kriging, which gives the remaining weight to the generalized-least-squares mean of the
neighbours"로 바꾼다; {rule}은 D10 또는 D300이며 두 규칙의 문장을 따로 적는다).**

- HOLDS: "Giving the weight that the neighbours do not take, (1 - sumw), to the last visible value instead of the mean
  of the neighbours, with the length scale, noise and weights of the frozen causal GP kept fixed, gives a skill
  relative to the causal GP of {point} [{lo}, {hi}] on the {rule} rows ({design}; {k} of 4); read after the fact on
  rows already used for selection, this is a candidate for a separate registration, not an estimator of record."
- DOES NOT HOLD / NULL: "... gives a skill relative to the causal GP of {point} [{lo}, {hi}] on the {rule} rows
  ({design}); the interval {lies below / contains} zero, so giving the remaining weight (1 - sumw) to another
  constant, with the frozen length scale, noise and weights, does not lower the causal-GP error on these rows. The
  measurement that would overturn this is the same variant with (ls, noise) reselected by the likelihood under its own
  prior mean, or an interval above zero on another availability rule, each in a separate registration."
- TX 대비(늘 함께 적는다): "Relative to GP+fast the same variant has a skill of {point} [{lo}, {hi}] on the {rule} rows
  ({design}; {reading})." HIGHER_MSE_THAN_TX이면 "... so giving the remaining weight (1 - sumw) to another constant,
  with the frozen length scale, noise and weights, does not account for the gap to GP+fast on the {rule} rows; this
  does not show that no other way of forming the GP mean could. The measurement that would overturn this is the same
  variant with (ls, noise) reselected by the likelihood under its own prior mean, with an interval above zero relative
  to GP+fast." LOWER_MSE_THAN_TX 또는 NULL이면 "... the gap to GP+fast is not shown on the {rule} rows; this needs a
  separate registration read on TEST."
- 범위(늘 함께 적는다; 수치는 json `results[{design}][{rule}].quartiles.sumw.median`에서 채운다): "The variants
  change the estimate only through the remaining weight (1 - sumw), times the difference between the new constant and
  the neighbour mean; the median sumw is {sumw_D10} on D10 and {sumw_D300} on D300 ({design}). Before the run the
  change was expected to be smallest on D10, where the last value is most recent; the mean-variant MSE of every rule
  in the supplementary table shows whether it is. Neither the D10 nor the D300 reading is carried to the other
  availability rules, whose variant skills are listed without a judgement in the supplementary table."
  (D10이 실제로 변형의 움직임이 가장 작은 규칙인지는 이 문장이 주장하지 않는다. 그렇게 쓰려면 json의 일곱 규칙
  `mean_variants.mse`와 GP MSE의 차로 확인한 뒤 결과 소절에서만 쓴다.)

**LSTM 서술 표(판정 없음; V1_r2_k0만).** 늘 다음 한정을 함께 적는다: "Read after the fact on the V1_r2_k0 VAL rows,
on which the checkpoints of the B119 anchor LSTM and the B117 direct LSTM were selected (one fit each); the other
three validation designs were not run because no LSTM VAL predictions are stored for them."

- 전체: "On the same rows, the skill of the {model} relative to GP+fast is {point} [{lo}, {hi}] on the {rule} rows
  (shot-cluster interval)."
- 층: "Of the squared error of the {model} in excess of GP+fast, {share} falls in the {family} stratum {label}
  ({share_rows} of the rows); there its skill relative to GP+fast is {point} [{lo}, {hi}]." 층 표는 보충 자료에만 둔다.
  LSTM 초과 오차의 합이 양일 때만 이 몫 문장을 쓴다.
- C1/C3 행: "On the rows where the causal-GP mean pulls the last value towards the neighbour mean (C1 rows), the
  clustered mean of (e - e_GP) sign(R_c) is {point} [{lo}, {hi}] eV for the {model}, against the C2 value for
  GP+fast." C3 행은 sign(S_c)로 같은 꼴이다.
- 뒤집을 측정은 적지 않는다(판정이 없다). 대신 "this table describes one design and one fit per model; it does not
  show why the LSTM error exceeds that of GP+fast"를 붙인다.

**고정 격자점 표.** 판정 없는 보충 표다: "Each of the 20 grid points used as a fixed length scale and noise for every
row has a skill relative to the per-row likelihood selection between {min} and {max} ({design}); every point is
reported and none is selected; the upper end is the best of 20 points chosen after the fact, and among 20 intervals
one may exclude zero by chance." 가장 낮은 점을 이름으로 짚지 않는다.

층 표(age, sumw, |R_c|, |S_c|, ls, noise)는 판정 없이 보충 자료의 표로만 쓴다: "the causal-GP squared error
concentrates in {stratum} ({share} of the total on {share_rows} of the rows)".

## 7. 검증 설계

- **Part K: V1–V4 NOT RUN.** 모집단은 W2 선택-VAL 하나다. json과 md에
  `validation designs V1-V4: NOT RUN (single W2 selection-VAL population)`을 적는다.
- **Part A: 네 설계 모두 보고한다**(`V1_r2_k0`, `V2_s1_k0`, `V3_q3`, `V4a`), 어느 것도 primary가 아니다. 진술마다
  "holds in k of 4 designs"(C2는 C1이 성립한 설계 가운데의 k). 각 설계는 저장 단위 하나라는 한계(2절)를 함께 적는다.
- **LSTM 서술 표: `V1_r2_k0`만 실행한다.** `V2_s1_k0`, `V3_q3`, `V4a`: `NOT RUN`(저장된 LSTM VAL 예측이 없다). json과
  md에 `LSTM readout: V1_r2_k0 only; V2_s1_k0, V3_q3, V4a: NOT RUN (...)`을 적는다.

## 8. 고정 env와 상수 (`common129.py`와 글자 그대로)

### 8.1 env

러너는 `configure_env`로 아래 키가 모두 `os.environ`과 같은지 확인하고(아니면 `SystemExit('FATAL: ...')`), 목록에
없는 `CES_*` 변수가 있으면 멈춘다. 기본값에 기대지 않는다. 두 부분을 같은 셸에서 이어 돌리지 않는다(서로의 키가
목록 밖 변수가 된다).

Part K, `ENV_K` + `ENV_EXTRA`:

| env | 값 |
|---|---|
| `CES_WINDOW_SIZE` | `2` |
| `CES_DROP_STUCK_TARGETS` | `1` |
| `CES_TI_SPIKE_CUT_EV` | `3000` |
| `CES_MAX_SAMPLES_PER_FILE` | `500` |
| `CES_PER_SHOT_NORM` | `0` |
| `CES_SEED` | `42` |
| `CES_MAX_VAL_SAMPLES` | `40000` |
| `CES_SPLIT_TAG` | `val` |
| `CES_B129_PART` | `K` |
| `CUDA_VISIBLE_DEVICES` | `-1` |

데이터 처리 값은 B126 등록 7.1절과 같고, 러너가 `docs/paper/b126_kernel.json['env']`와 대조한다. Part K는 저장된
B126 배열만 읽으므로 `CES_DATA_DIR`, `CES_SPLIT_DIR`, `CES_STATS_DIR`, `CES_OUTPUT_DIR`은 핀하지 않으며 설정되어
있으면 멈춘다.

Part A, `ENV_A` + `ENV_EXTRA`:

| env | 값 |
|---|---|
| `CES_DATA_DIR` | `str(ROOT / 'data')`; 저자의 checkout에서 `C:\Users\lss\Documents\GitHub\ml-intern-revision\data` |
| `CES_DROP_STUCK_TARGETS` | `1` |
| `CES_TI_SPIKE_CUT_EV` | `3000` |
| `CES_PER_SHOT_NORM` | `0` |
| `CES_B129_PART` | `A` |
| `CES_B129_TARGET` | `F` |
| `CES_B129_SPLIT` | `val` |
| `CUDA_VISIBLE_DEVICES` | `-1` |

### 8.2 상수

```python
# ces_prediction/experiments/b129_gp_anatomy/common129.py
UNITS = ('V1_r2_k0', 'V2_s1_k0', 'V3_q3', 'V4a')          # == common116.UNITS
RULES = ('D10', 'D50', 'D100', 'D300', 'D650', 'D1000', 'S')  # == common116.TRAIN_RULES
STATEMENT_RULE = 'D10'
VARIANT_RULES = ('D10', 'D300')                   # C5/C6 judged on each; C1-C4 on STATEMENT_RULE only
K_BIN_EDGES_MS = (15.0, 25.0, 35.0, 55.0, 105.0)          # == analyze_gap.BIN_EDGES_MS, + open bin
K_MIN_ROWS = 200
K_MIN_SHOTS = 20
AGE_EDGES_MS = (15.0, 25.0, 35.0, 55.0, 105.0, 305.0, 655.0, 1005.0)
SUMW_EDGES = (0.25, 0.5, 0.75, 0.9, 1.0)                  # lowest bin (-inf, 0.25], open bin (1, inf)
COMP_EDGES_EV = (10.0, 30.0, 100.0)                       # |component|; lowest bin [0, 10], open bin (100, inf)
C_THRESHOLD_EV = 30.0
A_BOOT_B = 20000
A_SEED = 129
K_DIFF_SEED = 12346
K_BOOT_B = BC.B                                           # 10000, via bootstrap_compare._bootstrap
K_BOOT_SEED = BC.BOOTSTRAP_SEED                           # 12345
K_GATE_ATOL = 1e-12                                       # B126 json skill_point reproduction
REPLAY_ATOL_EV = 1e-9
WEIGHT_ATOL_EV = 1e-6
A_MIN_ROWS = K_MIN_ROWS                                   # 200 (strata and C1-C3)
A_MIN_CLUSTERS = K_MIN_SHOTS                              # 20 shot clusters (strata and C1-C3)
VERIFY_RTOL = 1e-6
LSTM_UNIT = 'V1_r2_k0'                             # the only design with stored LSTM VAL predictions
LSTM_MODELS = (('B119_anchor_lstm', 'data/.b119'), ('B117_direct_lstm', 'data/.b117_focused'))
LSTM_KEYS = ('idx', 'truth', 'cluster', 'discharge', 'gp', 'prediction')
ENV_EXTRA = {'CUDA_VISIBLE_DEVICES': '-1'}
```

GP 격자와 jitter는 `baselines_interpolation`의 동결 값(`_GP_LS_GRID`, `_GP_NOISE_GRID`, `_GP_JITTER`,
`_GP_MAX_SIDE = 16`)을 그대로 쓴다. `lead_checks/verify129.py`는 같은 값을 따로 적고 일치를 확인한다.

### 8.3 구현에서 정한 것 (판독 전에 고정)

1. `analyze_gap`은 import하지 않고 그 상수를 소스 텍스트로 대조한다(5절 Part K 2).
2. Part A는 env 점검 뒤에 `common75`를 import한다(5절 Part A 1).
3. 층과 C1–C3의 구간 문턱은 행 200과 **shot 군집**(`clus`) 20이다. 다시 뽑는 단위와 같은 단위로 센다. 방전 구간은
   곁에 싣기만 한다.
4. 재현 점검에 `gi == off + grow`, "고른 격자점의 예측 = 재현값", H와 age의 대조를 더했다. 캐시에는 이웃의 전역 격자 행
   `nbr` (n × 16)과 가중치 `w`(n × 16), `v2`, `grid_index`, `identity`, `pred_w`, 두 변형 `pred_hprior`, `pred_ok`와
   `m_gls`도 저장하며, `verify129.py`가 `nbr`, `ls`, `noise`, `case`를 읽는다.
5. `bin_index`는 하한 인자 `lo`(기본 0)를 가진다: sumw는 `lo = -inf`, 성분 크기는 `lo = 0`과 왼쪽 닫힘.
6. `fallback_nonfinite`는 `fallback_single`과 같이 다룬다. `gp`가 아닌 행의 oracle SE는 G의 SE다.
7. 캐시 영수증은 코드 파일 다섯의 hash도 담아, 코드가 바뀌면 다시 계산한다.
8. 자료 없는 시험(`tests/test_b129_gp_anatomy.py`)의 가중치 형태 비교는 상대 허용 1e-9 × max(1, |pred|)를 쓴다(두
   삼각 풀이의 반올림). 동결 GP 재현과 항등식은 절대 1e-9다.
9. `wire129.py`는 세 배선 파일(`README.md`, `HANDOVER.md`, `ces_prediction/experiments/README.md`)이 HEAD와 같을 때만
   쓰고, 파일의 줄 끝 바이트와 BOM 상태를 보존한다. `--complete`는 두 json과 `b129_lead_checks.md`가 있고 그 안에
   `FAIL`이 없을 때만 쓰며, B129 PREPARED 문단의 "Not yet run."을 COMPLETE 문단을 가리키는 말로 바꾼다.
10. 3.4절의 변형과 고정 격자점은 등록 v1의 검토(2026-11-30) 뒤, 어떤 실행보다 먼저 이 등록에 넣었다. C1–C3의 부호
    규약(sign(R_c), a < 1, b > 0)과 군집 수 문턱도 같은 때 정했다.
11. 등록 v2의 검토(2026-11-30) 뒤, 어떤 실행보다 먼저: C5, C6의 둘째 판정 규칙 D300(`VARIANT_RULES`; 묵은 규칙
    D300–D1000 가운데 가장 짧은 것으로, VAL을 보지 않고 정함), C5/C6 부정 문장의 범위(동결 (ls, noise)와 w, 규칙 이름)와
    뒤집을 측정, 고정 격자점 문장의 위쪽 끝이 사후 선택이라는 말, `verify129.py`의 고정 격자점 TX 대비 점과 D300의
    C5/C6 점 대조를 넣었다.
12. 등록 v3, v4의 검토(2026-11-30, 2026-12-01) 뒤, 어떤 실행보다 먼저: (a) LSTM 서술 표(1절 (vi), 2절, 4.2절,
    5절 8항, 6절, 7절; `common129.LSTM_UNIT`, `LSTM_MODELS`, `LSTM_KEYS`; 판정 없음, V1_r2_k0만, 다른 세 설계 NOT RUN).
    검토는 VAL 파일에 `GP_fast_boost`가 있다고 적었으나 B117/B119의 VAL 저장 코드는 VAL support의 키만 쓴다. 그래서
    TX와의 대조는 키가 있을 때만 하고, 대신 파일의 `gp`를 저장된 `G`와 대조한다(어느 쪽도 판정에 쓰지 않음). (b) D10,
    D300 변형 skill의 기록 구간은 C5/C6 진술의 것이라는 규칙(4.2절)과 보고서의 표시. (c) 6절 범위 문장을 예상과 json의
    sumw 중앙값으로 바꿈. (d) C4 세 문장을 부호 그대로의 차("hindsight choice minus GP+fast")로, C1–C3 문장에 양의 이름을,
    C5/C6 문장을 "gives a skill of"로 바꿈. (e) C2의 k를 C1이 HOLDS인 설계 가운데에서만 셈(4.2절, `anatomy129.c2_count`).
    (f) `wire129.py`가 HEAD와 다른 배선 파일의 diff와 추가된 상태 문단 줄을 출력하고, 원인을 한 배치로 단정하지 않음.

## 9. 명령과 산출물

정확한 붙여넣기 명령(블록 0–7)은 `docs/paper/b129_plan.md` 5절에 있다. 리포 루트에서 `py`로:

```
py ces_prediction/experiments/b129_gp_anatomy/kernel_dt129.py      # Part K, ENV_K
py ces_prediction/experiments/b129_gp_anatomy/anatomy129.py        # Part A, ENV_A
py ces_prediction/experiments/b129_gp_anatomy/report129.py
py ces_prediction/experiments/b129_gp_anatomy/lead_checks/verify129.py
```

| 산출물 | 만드는 것 |
|---|---|
| `docs/paper/b129_kernel_dt.json` | `kernel_dt129.py` |
| `docs/paper/b129_anatomy.json` | `anatomy129.py` |
| `docs/paper/b129_gp_anatomy.md` | `report129.py`(두 json만 읽음; 손으로 고치지 않음) |
| `docs/paper/b129_lead_checks.md` | `lead_checks/verify129.py`(다른 코드 경로: Part K의 bin skill과 D의 점추정을 numpy 합으로; Part A D10의 C1–C6 점추정, 고정 격자점의 GP 대비·TX 대비 skill 점추정, C4의 shot 군집 구간과 D300의 C5, C6 점추정을 `numpy.linalg.solve`와 따로 적은 Matern-3/2, 따로 적은 군집 합으로; LSTM 서술 표의 행 수, MSE, skill
점추정(일곱 규칙)과 D10 C1/C3 행의 부호 평균 점추정을 LSTM 파일에서 직접, 익명 행 번호를 `row_codes`의 따로 정렬한
배열로 옮겨; 상대 허용 `VERIFY_RTOL = 1e-6`, 하나라도 FAIL이면 종료 코드 1. 이웃 행 `nbr`, case, LML 선택은 캐시에서
읽으므로 독립 확인이 아니며, LSTM의 구간과 층은 다시 계산하지 않는다. 그 범위를 md 머리에 적는다) |
| `data/.b129/` | 캐시(`weights_{rule}.npz/json`), `progress.json`, `events.jsonl`(커밋하지 않음) |

진행: `kernel_dt129.py`는 bin과 진술마다, `anatomy129.py`는 2000행마다와 설계 × 규칙마다
`B129 phase=... done=i/n elapsed=..s eta=..s ...` 한 줄을 출력하고 `data/.b129/progress.json`을 원자적으로 덮어쓰며
`events.jsonl`에 덧붙인다.

## 10. B129가 하지 않는 것

- 새 커널, 새 fit, 새 hyperparameter 선택을 하지 않는다. 3.4절의 변형과 고정 격자점은 서술용 arm이며 estimator로
  내놓지 않는다. TEST를 만들거나 채점하지 않는다. LSTM은 저장된 VAL 예측만 읽어 판정 없는 서술 표로 싣고(4.2절),
  새로 맞추거나 다시 예측하지 않는다. LSTM의 오차가 왜 TX보다 큰지(과적합, 출력에 GP를 더한 효과)는 B128의 진단이 잰다.
- 사건 기준의 쓸모(`HANDOVER.md` 9.2절 2항)와 표적 견고성(같은 절 4항)을 다루지 않는다. 둘은 각자의 등록이 필요하다
  (`docs/paper/b129_plan.md` 1절).
- **B128과의 관계.** B128은 인과 GP `G`를 출력에 더하는 GP 잔차 LSTM을 학습한다. B129는 그 `G`가 무엇을 하는지와
  TX가 무엇을 고치는지만 서술한다. B129는 B128의 전제 조건이 아니고 B128의 산출물을 읽지 않으며, B128 파일을
  import하거나 고치지 않는다.
- 4절의 결과로 원고의 줄거리를 바꾸지 않는다. 다음 후보(`docs/paper/b129_plan.md` 4절)는 제안일 뿐이며 각자 등록과
  fit이 필요하다.
