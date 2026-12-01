# B129 계획: 인과 GP 평균의 해부, 그리고 기록 확인(표적 견고성, 사건 감시)

## 2026-12-01 에이전트 재개 시 운용 보완

저자가 중단 뒤 이어가라고 지시했다. B125는 저자 중단 상태로 유지하고 B128 GPU 학습은 시작하지 않는다. 사전 시험의 작은 표본 사례는 해당 표본 길이에 맞는 오차 배열을 생성하도록 수정했고 전체 시험과 기록 검사를 다시 수행한다. 과학 코드와 판정 규칙은 이 수정으로 달라지지 않는다.

이전 실패를 기록한 커밋 메시지에도 B129가 있으므로 번호 확인은 메시지 grep 하나로 판단하지 않는다. fetch 후 로컬·원격 트리의 실제 등록 파일 및 더 큰 번호 등록을 확인하며, 이전 실패 기록은 번호 사용으로 세지 않는다. 등록 전 LSTM 초과오차 몫 문장의 양수 분모 조건도 확인한다.

현재 README에는 별도 종합문서의 미커밋 배선 행 하나가 있다. 그 행을 커밋하거나 삭제하지 않는다. 원래 블록 0/2의 clean-wiring 경로 대신, 배선 함수로 HEAD의 세 파일에 B129 문단·행만 적용한 blob을 index에 올리고 같은 삽입을 현재 작업 파일에도 적용하는 index 분리 경로를 사용한다. 현재 파일의 다른 변경 바이트는 별도 영수증에 보존하며, 읽은 뒤 달라졌으면 쓰기 전에 중단한다. 다른 두 배선 파일은 HEAD와 같은지 확인한다. index가 처음 비어 있는지, stage가 지정 13개인지, README의 별도 배선 행이 staged diff에 없는지 확인한 뒤 일반 git commit을 사용한다(--only는 작업 파일의 별도 행을 함께 읽을 수 있어 이 경로에서 사용하지 않음). 작업 README와 새 HEAD의 차이가 원래 별도 행 하나뿐인지 커밋 뒤 확인한다. 이 경로는 과학 실행·가용 집합·수치·판정의 변경이 아니다. 원래 wire129 CLI의 clean-HEAD 보호 조건은 유지한다. 완료 배선도 같은 index 분리 원칙을 사용하며, 실패 시 다른 세션의 파일을 git restore하지 않는다.

로컬 운용 영수증과 보조 스크립트: `data/.b129_operator/`. 등록 커밋·push 확인 뒤 Part K, Part A, report, 독립 verify 순서로 실행하며, 어느 단계든 실패하면 후속 실행을 멈춘다. CPU 작업은 숨긴 PowerShell 프로세스에서 실행해 콘솔 창을 추가하지 않는다. 새 과학적 선택이나 모델 학습은 이 배치의 범위가 아니다.

등록: `ces_prediction/experiments/PREREGISTRATION_B129.md` (2026-11-30). 이 문서는 저자용 요약이고, 규칙이 다르면 등록 문서가 우선한다. CPU만 쓰고, 새 fit은 없으며, TEST는 만들지도 채점하지도 않는다. 외부 API 호출은 없다.

**번호.** 2026-11-30 이 문서를 쓰는 시점에 `ces_prediction/experiments/`의 등록 파일은 B128까지이고(`PREREGISTRATION_B129*`, `B13*` 없음), `git log --all`의 커밋 메시지에 B129가 없다(문자열이 걸리는 것은 관계없는 해시 `8c7b129` 하나). 그래서 B129를 쓴다. 블록 0이 커밋 직전에 한 번 더 확인한다.

## 1. 기록 확인: 표적 견고성과 사건 감시

저자가 말한 2, 3번은 `docs/paper/research_direction_20261122.md` "실행 순서와 중단 기준"의 2항(표적의 견고성 확인)과 3항(사건 감시의 쓸모)이다. `HANDOVER.md` 9.2절에서는 4항(표적 검증)과 2항(사건 기준의 쓸모)에 해당한다.

**결론: 둘 다 아직 등록도 실행도 되지 않았다. 각자의 등록이 필요하고, B129는 둘을 다루지 않는다.**

근거(파일):

- `PROJECT_KNOWLEDGE.md` 4.70절 끝: notch 뒤 행과 낮은 BES 행을 뺀 재채점은 "등록 전이다"(`HANDOVER.md` 9.2절 참조).
- `PROJECT_KNOWLEDGE.md` 4.72절(B87) 끝: "다음은 표적 견고성의 별도 등록이다." 그 뒤 4절의 소절에는 잡음 바닥, 2 keV/4 keV 컷, 거짓 경보율, 절대 오차 손실 fit의 결과가 없다.
- `HANDOVER.md` 9.2절: "다음 CPU 작업은 표적 견고성의 별도 등록, 그다음 사건 시연이다." 2항(사건)과 4항(표적 검증)이 여전히 열린 일로 적혀 있다.
- `docs/paper/research_direction_20261122.md` 실행 순서 2항, 3항, 그리고 "우선순위는 B.87 → 표적 견고성 → 사건 시연이다."
- B87 뒤의 등록 `PREREGISTRATION_B88*.md`–`PREREGISTRATION_B128*.md`를 false alarm, 거짓 경보, noise floor, 잡음 바닥, split-half, 4 keV, notch, lowest BES, 절대 오차, 사건, alarm으로 찾으면, 걸리는 것은 `PREREGISTRATION_B105.md` 35행 "S is the past observed-notch schedule." 하나다. 이것은 가용 규칙 S의 정의이지 notch 근처 행을 뺀 재채점이 아니다.

비슷하지만 다른 기록(같은 일을 한 것으로 읽지 않는다):

- `PREREGISTRATION_B41.md`(절대 오차의 분포), `PREREGISTRATION_B54.md`(pooled 교차검증의 행 단위 판독), `PREREGISTRATION_B60.md`(보고값 대비 오차가 10 %, 20 % 안인 몫), `PREREGISTRATION_B61.md`(절대 오차, 1 % 행이 정하지 않는 점수, 빔 중단의 양), `PREREGISTRATION_B82.md`(notch 뒤 경과 시간별 증분과 견고한 지표; `PROJECT_KNOWLEDGE.md` 4.66절). 모두 4.72절(B87) 앞이고, 앞선 estimator나 모집단에서 잰 것이다. B82는 빠른 진단 증분을 notch 뒤 시간으로 나눈 것이며, 주 표를 notch 근처 행 없이 다시 채점한 것이 아니다. 4.70절은 B82 뒤에 쓰였는데도 그 재채점을 "등록 전"으로 적는다.
- `PREREGISTRATION_B90.md` 19–20행은 Huber와 Student-t 손실의 LSTM(U, V)을 등록했다. 그러나 `PREREGISTRATION_B125.md` 7행은 B90이 GPU에서 실행되지 않았고 대체되었다고 적는다.
- `PREREGISTRATION_B125.md` 20–21행(지금 GPU에서 실행 중)은 F-only 계약의 GRU에 huber와 student 목적함수를 둔다. 이것은 GRU의 손실이고, 선택은 순수 MSE VAL로 한다(같은 파일 30행). 주 estimator(TX 트리)를 절대 오차 손실로 다시 맞추는 것과 다르다.

다음에 등록할 것(이 문서는 내용만 적고 등록하지 않는다):

- **표적 견고성**: 다섯 프레임을 둘로 나눈 잡음 바닥(split-half), notch 뒤 100 ms 안의 행과 BES 수준이 가장 낮은 행을 뺀 주 표의 재채점, 컷 2 keV/4 keV 판독, 절대 오차 손실 fit. 미래 CES를 쓰는 기준이 같은 잡음을 공유할 수 있음을 명시한다(`research_direction_20261122.md` 2항).
- **사건 감시**: 과거 기준으로 정한 하강 경보를 저장 예측(`data/.b75/fits/`)으로 재생하고, 빔 변조 일정의 CES 감시(hold), T0, TX를 같은 거짓 경보 부담에서 놓친 사건의 몫, 거짓 경보율, 검출 지연 중앙값으로 비교한다. 사건 정의에 미래 값을 쓰면 그것은 사후 정답이며 경보 입력으로 쓰지 않는다(같은 파일 3항).

## 2. B129가 돌리는 것

**Part K (몇 분 수준으로 예상, 측정은 아님).** B126이 저장한 표본별 제곱오차(`data/.b126/kernel_errors_val.npz`)를 dt bin(마지막 관측 뒤 경과 시간: (0,15], (15,25], (25,35], (35,55], (55,105], (105,inf) ms)으로 나눠, Matern 5/2와 3/2+5/2 합의 Matern 3/2 대비 skill을 bin마다 다시 읽는다. 진술 K1–K4는 "가장 긴 판독 가능 bin의 skill − (0,15] bin의 skill"이 0 아래인가다. B126의 결과가 "더 매끄러운 커널이 기울기를 더 오래 끌고 가서 손해"라는 설명과 맞는지 본다.

**Part A (실행 시간 모름).** B105가 저장한 GP+fast(TX) VAL 예측의 행마다, 저장된 인과 GP를 같은 이웃 집합에서 다시 계산해(저장된 G, 마지막 값 H, 나이와 1e-9 안이어야 함) 그 평균을 가중치로 풀어 쓴다. 그리고 다음을 잰다.

- GP 평균이 마지막 값, 기울기, 16점 평균에 두는 몫(sumw, a, b, R_c, S_c, Q_c), 고른 ls와 noise
- hold(H), GP, TX의 오차와, 행마다 20개 격자점 가운데 사후에 가장 좋은 것을 고른 oracle(채점값을 읽으므로 estimator가 아닌 상한)
- 평균을 구하는 방식만 바꾼 두 인과 변형(사전 평균 = 마지막 값, ordinary kriging)과 20개 격자점 각각을 고정해 쓴 예측. 모두 같은 (ls, noise)와 가중치에서 결정적으로 계산하며 fit도 선택도 없다. 20개 격자점은 모두 보고하고 하나를 고르지 않는다.
- 입력 상태로만 나눈 층(나이, sumw, |R_c|, |S_c|, ls, noise)에서 GP 오차가 어디 몰리고 TX가 어디서 줄이는지
- 진술 C1–C6(D10, 네 설계 각각, shot 군집 20,000회 구간; 방전 구간은 곁에). C5, C6은 묵은 규칙 D300에서도 같은 규칙으로 판정한다(`VARIANT_RULES`). C1–C3은 행 200개, shot 군집 20개 이상일 때만 읽는다. C2의 "k of 4"는 C1이 성립한 설계 가운데에서만 센다.
- **LSTM 서술 표(판정 없음).** `V1_r2_k0`의 같은 행에서 B119 anchor LSTM과 B117 direct LSTM이 저장한 VAL 예측(`data/.b119/val/`, `data/.b117_focused/val/`)의 오차를 TX, 인과 GP와 나란히 놓는다: 일곱 규칙의 MSE와 skill(LSTM/TX, LSTM/GP), 같은 입력 층(나이, sumw, |R_c|, |S_c|, ls, noise)에서 LSTM 초과 오차의 몫, D10의 C1/C3 행에서의 부호 평균. 익명 행 번호는 `data/colab_b111/private_map.json`으로 R행에 옮기고, 행 집합, 채점값, 군집·방전 묶음이 저장된 TX 파일과 같지 않으면 replay 전에 멈춘다. 저장된 LSTM VAL 예측이 V1_r2_k0에만 있으므로 나머지 세 설계는 NOT RUN이다. 두 LSTM의 체크포인트가 이 VAL로 골라졌으므로 탐색적이다. VAL 파일에는 `GP_fast_boost`가 없어서(그 키는 TEST 파일에만 있다) TX 대조는 하지 못하고, 파일 안의 인과 GP `gp`를 저장된 `G`와 대조해 적는다.

**새 fit이 필요 없는 까닭.** 묻는 것은 "지금의 GP 평균과 TX 보정이 무엇을 하는가"와 "평균을 구하는 방식만 바꾸면 달라지는가"다. GP는 결정적이라 저장된 입력에서 그대로 다시 나오고, 두 변형도 같은 가중치에서 바로 계산된다. TX 예측과 표적은 저장되어 있다. 무언가를 학습해 고르는 개선(인과 선택기, 다른 likelihood)은 다른 물음이며, 4절의 후보로 따로 등록한다.

**실행 시간.** Part A는 행마다 동결 GP와 가중치 계산을 한 번씩 더 한다(규칙 일곱, 네 설계 VAL 행의 합집합). B75가 같은 GP를 한 번 돌린 시간보다 길 것이지만 얼마인지는 모른다. 진행은 콘솔 한 줄과 `data/.b129/progress.json`으로 본다(블록 7). 한 줄의 예:

`B129 phase=A_replay done=.../... elapsed=...s eta=...s rule=D50 rule_k=2/7 files=.../... rows_per_s=... total_elapsed_s=...`

한 번 계산한 규칙은 `data/.b129/weights_{rule}.npz`로 남아, 중간에 멈춰도 다시 실행하면 hash가 같은 규칙은 건너뛴다.

## 3. GP 평균이 하는 일

인과 GP는 행의 시각 t* 앞의 보이는 CES 값 가운데 가장 가까운 최대 16개를 쓴다. 그 값들의 평균 mu와 표준편차로 표준화하고, (ls, noise)를 20개 격자에서 행마다 likelihood로 고른다. 평균은 다음과 같다.

    pred = mu + sum_i w_i (v_i - mu) = (1 - sumw) mu + sum_i w_i v_i,   w = (K + noise I)^-1 k*

- 가중치 w는 **시각과 고른 (ls, noise)에만** 달려 있다. 값은 (ls, noise)를 고를 때와 mu로만 들어온다.
- sumw가 1보다 작으면 남는 몫 (1 − sumw)이 16점 평균 mu로 간다. 마지막 관측에서 멀어질수록 k*가 줄어 sumw가 작아지고, 예측은 평균 쪽으로 돌아간다. 이력이 묵은 규칙(D650, D1000)에서는 예측이 거의 16점 평균이 된다.
- 마지막 두 값의 가중치가 w1 > 1, w2 < 0이면 기울기를 이어 간다(외삽).

이것을 마지막 값 H 기준으로 쓰면 pred = H + R_c + S_c + Q_c이다. R_c = −(1 − a)(H − mu)는 평균 쪽 되돌림, S_c = b(H − v2)는 기울기, Q_c는 나머지 이웃의 몫이며, a = w1 + w2, b = −w2다.

**세 점의 예(근사).** 관측이 −30, −20, −10 ms에 있고 t* = 0, ls = 0.02 s, noise = 0.01이면 w ≈ (+0.06, −0.38, +1.04), sumw ≈ 0.72다. 마지막 값의 평균 대비 편차는 0.66만 남고(a ≈ 0.66; 0.34는 평균 쪽으로 당겨짐), 마지막 두 값의 기울기가 0.38배로 이어지며(b ≈ 0.38), 가장 오래된 값의 편차가 0.06배로 더해진다. 이 수치는 근사이며 `tests/test_b129_gp_anatomy.py::test_worked_example_three_points`가 ±0.02 안에서 확인한다.

**성분의 방향을 읽는 법.** a < 1일 때만 R_c가 평균 쪽 되돌림이고, b > 0일 때만 S_c가 기울기를 이어 가는 몫이다. 그래서 C1, C2는 a < 1인 행만, C3은 b > 0인 행만 쓰고, 문턱을 넘었지만 이 조건으로 빠진 행의 몫을 json에 적는다. C1은 "오차 e_GP = G − y가 당김 R_c와 같은 부호인가"(평균 쪽으로 지나치게 끌림)를 본다.

**평균을 구하는 방식을 바꾸면.** 위 식에서 이웃이 받지 않은 몫 (1 − sumw)은 늘 16점 평균 mu로 간다. 같은 w를 쓰고 그 몫만 다른 상수에 주는 두 변형을 B129가 함께 계산한다(등록 3.4절).

    pred_hprior = (1 - sumw) H     + sum_i w_i v_i     사전 평균 = 마지막 보이는 값
    pred_ok     = (1 - sumw) m_gls + sum_i w_i v_i     ordinary kriging, m_gls = 1^T A^-1 v / 1^T A^-1 1

세 예측은 (1 − sumw)에 곱해지는 상수만 다르다. 그래서 차이는 sumw가 1에서 멀수록(마지막 관측에서 멀수록) 커지고, D10처럼 나이가 짧은 규칙에서는 작을 수 있다. 그래서 C5, C6은 D10과 묵은 규칙 D300 두 곳에서 판정하고(실행 전에 고정), 다른 규칙의 변형 skill은 판정 없이 표에만 싣는다. 두 변형의 인과 GP 대비와 TX 대비 skill을 같은 군집 구간으로 낸다. 20개 격자점을 하나씩 고정해 쓴 예측도 모두 표로 낸다(가장 낮은 값은 사후에 고른 것이다). 이것으로 "적어도 GP 평균보다 나은 것"을 fit 없이 확인할 수 있는 만큼은 확인한다. 한계: 두 변형은 동결 GP의 (ls, noise)와 w를 그대로 쓴다. 사전 평균을 마지막 값으로 바꾼 GP라면 likelihood가 다른 (ls, noise)를 고를 수 있고, 그 경우는 B129가 재지 않는다(4절의 후보). 어느 변형이 VAL에서 낮게 나와도 그것은 이미 읽은 행의 서술이므로, 쓰려면 따로 등록하고 TEST에서 읽어야 한다.

**LSTM 같은 모델이 TX 아래로 내려가지 못하는 까닭에 대한 가설(결과 아님).** 비교 수치는 `docs/paper/b119_comparison.md`, `docs/paper/b117_training.md`, `PROJECT_KNOWLEDGE.md` 4.48절에 있다.

1. **행마다 다시 고르는 hyperparameter.** GP는 행마다 보이는 값으로 (ls, noise)를 다시 골라 가중치를 바꾼다. LSTM은 한 벌의 가중치로 이력에서 그런 적응을 배워야 한다. B129의 C4(격자 oracle 상한)가 이 선택의 여지를 상한으로 재고, 고정 격자점 표가 행마다 고르는 것과 하나로 고정하는 것의 차이를 보인다.
2. **불규칙한 간격.** GP의 가중치는 시각의 명시적 함수다. LSTM은 dt의 효과를 입력에서 배워야 한다. 나이 층과 Part K의 dt bin이 이와 닿는다.
3. **작은 표본.** 독립 단위인 방전이 수백 개 수준이다(`PROJECT_KNOWLEDGE.md` 4.48절). 적응 규칙을 처음부터 배우기에는 적다.
4. **TX는 GP 위의 잔차만 배운다.** 트리는 GP에서 출발해 고치고, 직접 LSTM은 GP가 하는 일까지 다시 배워야 한다. C2와 TX − G의 층이 TX가 무엇을 고치는지 보인다.
5. **평균을 구하는 방식 자체.** 평균 쪽 되돌림(C1)과 기울기 외삽(C3)이 체계적인 부호 오차를 만든다면, 그것은 GP의 구조가 남기는 오차이고 TX가 줄이는 몫일 수 있다. C5, C6은 그 구조를 fit 없이 바꿨을 때 오차가 달라지는지와 TX와의 차이가 남는지를 잰다. LSTM 서술 표의 C1/C3 행은 LSTM이 같은 행에서 같은 부호 오차를 갖는지를 보인다.

LSTM 쪽 가운데 B129가 재는 것은 같은 행, 같은 입력 층에서 LSTM의 오차가 TX보다 어디서 큰지까지다(2절의 서술 표, V1_r2_k0 하나, 모델마다 fit 하나). 가설 1과 2는 이 표의 나이 층과 |R_c|, |S_c| 층으로 직접 닿고, 가설 4는 C1 행의 (e − e_GP) · sign으로 닿는다. 왜 그런지(과적합인지, GP를 출력에 더하면 달라지는지)는 B128의 진단과 GP 잔차 LSTM이 잰다.

## 4. 결과별 다음 후보 (제안일 뿐; 각각 등록과 fit이 필요하다)

- **커널.** Matern 1/2(OU) 인과 arm. 그리고 단일 Matern 3/2를 포함하는 합 격자(B126의 합 격자는 3/2 성분 ls가 0.02 s까지라 단일 3/2 커널을 포함하지 않는다). K1/K2가 HOLDS이면 덜 매끄러운 쪽이 후보가 된다.
- **C4가 GRID_BEYOND_TX이면.** 보이는 입력(나이, 이웃 수, 최근 변화량 등)에서 (ls, noise)를 고르는 인과 선택기를 TRAIN에서만 맞춘다. oracle은 상한일 뿐이므로 실제 이득은 따로 재야 한다.
- **C1이나 C5가 성립하면.** 되돌림의 목표를 바꾼 인과 GP를 별도로 등록해 TEST에서 읽는다: 사전 평균을 마지막 보이는 값으로(C5의 변형 그대로, 또는 그 사전 평균 아래에서 likelihood로 (ls, noise)를 다시 고른 것), 또는 국소 선형 추세로. C5는 VAL에서의 서술일 뿐이다. C5가 NULL이나 DOES NOT HOLD여도 likelihood 재선택판은 재지 않은 것이므로 후보로 남는다.
- **C6이 성립하면.** ordinary kriging 평균의 인과 GP를 같은 방식으로 따로 등록한다.
- **C3이 성립하면.** 기울기 감쇠, 또는 더 긴 이웃 집합으로 기울기를 안정시킨 fit.
- **잡음 모형.** 이분산 또는 Student-t likelihood의 GP(fit 실패 값이나 튀는 값에 덜 끌림).
- **빠른 진단을 GP에.** BES/ECEI를 GP의 입력 차원이나 평균 함수로 넣은 인과 GP.
- **B128과의 관계.** B128의 GP 잔차 LSTM은 지금의 `G`를 출력에 더한다. 위 후보로 GP를 바꾸면 그 기준선이 바뀌므로, 잔차 모델도 새 기준선에서 다시 맞춰야 한다. B129의 결과는 B128이 무엇 위에서 잔차를 배우는지를 설명하는 자료다.

## 5. 명령 순서

Python과 GitHub가 에이전트 sandbox에서 막혀 있어서 아래 명령은 저자가 sandbox 밖 PowerShell에서 순서대로 붙여 넣는다. 각 블록은 `powershell -NoProfile -Command { ... }`로 감싸서 환경 변수가 남지 않는다. 앞 블록이 실패하면 다음으로 넘어가지 않는다.

**지금 저장소 상태(2026-12-01, `.git/logs/HEAD`를 파일로 읽어 확인).** 마지막 커밋은 `7d5c5bc`("Separate raw qualification hashes from canonical published JSON and tighten backend audit")이고 그 앞이 `7d42bd8`(B125 hybrid continuation 등록), `40a9ccb`, `c645956`(B127 GPU hybrid 등록), `96e15c1`, `444ad42`(B125 둘째 continuation 등록)이다. B128 등록 커밋은 없다. 세 배선 파일 맨 위에는 차례로 `B125 QUALIFIED HYBRID PREPARED (2026-12-01)`, `B127 CUDA2 PREPARED (2026-12-01)`, `B127 CUDA QUALIFICATION PREPARED (2026-12-01)`, `B125 RESUME2 PREPARED (2026-12-01)`, `B125 RESUME1 STOPPED BY AUTHOR`, `B128 PREPARED (2026-11-30)` 문단이 있다. 이 가운데 어느 것이 HEAD에 있는지는 sandbox에서 git을 돌릴 수 없어 확인하지 못했다. `docs/paper/b125_status.md`는 `running`(phase `V3_q3_observer_discrete`)이다.

**순서의 원칙.** B128 등록 커밋(`docs/paper/b128_plan.md` 1–2번)을 먼저 한다. `wire129.py`는 세 배선 파일(`README.md`, `HANDOVER.md`, `ces_prediction/experiments/README.md`)이 HEAD와 같을 때만 B129 줄을 넣는다. 세 파일에는 B128 문단 말고도 다른 세션이 쓴 문단이 있을 수 있으므로(위 목록, 그리고 B125 hybrid 실행이 기록할 `B125 QUALIFIED HYBRID RUNNING` 문단), 블록 0은 (a) B128 등록이 HEAD에 있는지와 (b) 세 파일에 커밋되지 않은 줄이 있는지를 따로 점검하고, (b)이면 추가된 상태 문단의 첫머리를 보여 준다. 그 줄은 쓴 세션이 커밋할 몫이다. B129 블록은 그 줄을 커밋하거나 지우지 않는다.

B129를 B128보다 먼저 커밋하려면 `wire129.py`가 거부하므로(세 파일이 HEAD와 다름), `wire129.py`의 `PARAGRAPH_PREPARED`와 `WIRING_ROW`를 세 파일에 손으로 넣고, `git add -p -- README.md HANDOVER.md ces_prediction/experiments/README.md`로 B129 조각만 골라 스테이징한 뒤 `git commit`(경로 없이, `--only` 없이)을 해야 한다. 조각을 잘못 고르면 다른 세션의 문단이 B129 커밋에 들어가므로 권하지 않는다.

**B125와 겹칠 때.** B125는 지금 hybrid continuation으로 GPU에서 돌고 있다(`7d42bd8`, `7d5c5bc`; `docs/paper/b125_status.md`). 이전 B125 queue(`b125_untried/queue125.py`)의 publication 단계는 세 배선 파일의 첫 줄 뒤에 COMPLETE 문단을 넣고, 세 파일을 통째로 `git commit --only`하고, 그 전에 전체 트리에 `py -m pytest -q`를 돌린다. hybrid continuation(`b125_hybrid_resume/queue_resume125.py`)의 publication도 같은 방식인지는 sandbox에서 그 파일을 읽지 못해 확인하지 못했다. 같은 방식이라고 보고 다음을 지킨다. 블록 1(시험을 `tests/`로 옮김)과 블록 2(배선과 등록 커밋)는 **함께**, B125 publication이 진행 중이 아닐 때 붙여 넣는다(`docs/paper/b125_status.md`가 `publishing`이면 기다린다). 블록 1이 실패하면 시험 파일을 staging으로 되돌리므로 B125 검사에 끼지 않는다. 블록 2가 실패하면 세 배선 파일을 HEAD로 되돌리므로 B125 publication이 등록 없는 B129 줄을 커밋하지 않는다. B125 publication이 B129 PREPARED 줄을 담은 세 파일을 커밋해도 B129 등록 커밋이 바로 앞에 있으므로 순서는 어긋나지 않는다.

**addendum 초안.** 판독 전에 `PREREGISTRATION_B129_ADDENDUM1.md`가 필요하면 `docs/paper/b128_plan.md`와 같이 `ces_prediction/experiments/` 밖에서 BOM 없는 UTF-8, LF 줄 끝으로 쓰고, CR 바이트와 BOM을 검사한 뒤 복사하고 같은 줄에서 커밋한다. 이 checkout은 `core.autocrlf=true`이고, 메모장 새 파일이나 PowerShell 5의 `Set-Content`/`Out-File`은 CRLF나 BOM을 쓴다. B129는 source guard가 없어 바이트 차이로 멈추지는 않지만 등록 파일의 바이트가 HEAD와 달라지지 않게 한다.

0. 전제 확인 (원격까지 보아 B129 번호가 비었는가; B128 등록이 HEAD에 있는가; 세 배선 파일에 커밋되지 않은 줄이 있는가, 있으면 무엇인가; B125 상태). 점검마다 따로 멈추고 원인을 적는다:

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; $w = @('README.md', 'HANDOVER.md', 'ces_prediction/experiments/README.md'); git fetch --all --prune; if ($LASTEXITCODE -ne 0) { throw 'git fetch failed: the number check needs the remote refs' }; git log -1 --oneline; $u = git ls-files -- 'ces_prediction/experiments/PREREGISTRATION_B129*'; if ($u) { throw 'a B129 registration is already in git: use the next free number' }; $l = git log --all --oneline --grep=B129; if ($l) { $l; throw 'B129 appears in a commit message (local or fetched): use the next free number' }; $r = git ls-tree -r --name-only origin/HEAD -- ces_prediction/experiments | Select-String -Pattern 'PREREGISTRATION_B(129|1[3-9]\d)'; if ($r) { $r; throw 'the remote already has B129 or a later registration: use the next free number' }; Get-ChildItem ces_prediction/experiments -Filter 'PREREGISTRATION_B*.md' | ForEach-Object { if ($_.Name -match '^PREREGISTRATION_B(\d+)') { [int]$Matches[1] } } | Sort-Object -Unique | Select-Object -Last 3; Get-Content docs/paper/b125_status.md -TotalCount 15; git cat-file -e HEAD:ces_prediction/experiments/PREREGISTRATION_B128.md 2>$null; $b128 = ($LASTEXITCODE -eq 0); git diff --quiet HEAD -- $w; $clean = ($LASTEXITCODE -eq 0); if (-not $clean) { git diff --stat HEAD -- $w; git diff -U0 HEAD -- $w | Select-String -Pattern '^\+B1\d\d ' | ForEach-Object { $_.Line.Substring(0, [Math]::Min(100, $_.Line.Length)) } }; if (-not $b128) { throw 'B128 registration is not in HEAD: run docs/paper/b128_plan.md steps 1-2 first' }; if (-not $clean) { throw 'the wiring files carry uncommitted lines (listed above); they belong to the session that wrote them (B128, B125, B127 or another): have them committed there first' }; py ces_prediction/experiments/b129_gp_anatomy/wire129.py --prepare --check }
```

`git fetch`가 원격 ref를 받아 와야 `git log --all`과 `origin/HEAD`의 파일 목록이 다른 세션이 push한 B129를 볼 수 있다. `origin/HEAD`가 없다는 오류가 나면 `git remote set-head origin --auto`를 한 번 실행한 뒤 다시 붙여 넣는다. 번호 목록의 가장 큰 값이 129(이 등록 파일 자체, 아직 git 밖)이고 130 이상이 없으며, `wire129.py --prepare --check`가 `files equal HEAD: yes`와 세 파일 모두 `would change`를 보이면 다음으로 간다. 세 배선 파일 점검에서 멈추면 출력된 `+B1..` 줄이 어느 배치의 문단인지 보고, 그 배치의 세션(또는 저자)이 커밋한 뒤 블록 0을 다시 붙여 넣는다. B128 등록과 배선 파일은 따로 점검하므로, B128을 커밋한 뒤에도 다른 배치의 문단 때문에 멈출 수 있다.

1. 시험을 제자리로 옮기고 검사 (실패하면 시험을 staging으로 되돌림):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Move-Item -LiteralPath '.agents/tasks/task-b129-gp-anatomy/staging/test_b129_gp_anatomy.py' -Destination 'tests/test_b129_gp_anatomy.py'; py -m pytest -q; if ($LASTEXITCODE -ne 0) { Move-Item -LiteralPath 'tests/test_b129_gp_anatomy.py' -Destination '.agents/tasks/task-b129-gp-anatomy/staging/test_b129_gp_anatomy.py'; throw 'pytest failed: tests/test_b129_gp_anatomy.py was moved back to staging' }; py ces_prediction/check_records.py; if ($LASTEXITCODE -ne 0) { throw 'check_records.py failed' } }
```

2. 배선과 등록 커밋 (어떤 B129 실행보다 먼저; 13개 파일을 한 커밋에):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; py ces_prediction/experiments/b129_gp_anatomy/wire129.py --prepare; if ($LASTEXITCODE -ne 0) { throw 'wire129.py --prepare failed' }; $f = @('ces_prediction/experiments/PREREGISTRATION_B129.md', 'ces_prediction/experiments/b129_gp_anatomy/common129.py', 'ces_prediction/experiments/b129_gp_anatomy/gpw129.py', 'ces_prediction/experiments/b129_gp_anatomy/kernel_dt129.py', 'ces_prediction/experiments/b129_gp_anatomy/anatomy129.py', 'ces_prediction/experiments/b129_gp_anatomy/report129.py', 'ces_prediction/experiments/b129_gp_anatomy/wire129.py', 'ces_prediction/experiments/b129_gp_anatomy/lead_checks/verify129.py', 'tests/test_b129_gp_anatomy.py', 'docs/paper/b129_plan.md', 'README.md', 'HANDOVER.md', 'ces_prediction/experiments/README.md'); git add -- $f; git diff --cached --name-status; git commit --only -m 'Register B129 GP-mean anatomy and kernel-by-dt readout before any run' -- $f; if ($LASTEXITCODE -ne 0) { git restore --staged -- $f; git restore -- README.md HANDOVER.md ces_prediction/experiments/README.md; throw 'commit failed: the B129 files were unstaged and the three wiring files restored to HEAD' }; git show --stat HEAD; git push origin HEAD }
```

`git show --stat HEAD`의 목록이 위 13개 파일과 같은지 본다. `git diff --cached`에 다른 세션이 스테이징한 파일이 보여도 `--only`이므로 이 커밋에는 들어가지 않는다. 커밋이 실패하면 세 배선 파일의 작업 트리도 HEAD로 되돌린다. 블록 0과 `wire129.py`가 바로 앞에서 세 파일이 HEAD와 같음을 확인했으므로 지워지는 것은 `wire129.py`가 넣은 B129 줄뿐이다. 그래야 블록 2를 다시 붙여 넣을 수 있고, B125 publication이 등록 없이 B129 줄을 커밋하지 않는다.

3. Part K (CPU, 몇 분 수준):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Get-ChildItem Env: | Where-Object { $_.Name -like 'CES_*' } | ForEach-Object { Remove-Item -Path ('Env:' + $_.Name) }; $env:CES_WINDOW_SIZE = '2'; $env:CES_DROP_STUCK_TARGETS = '1'; $env:CES_TI_SPIKE_CUT_EV = '3000'; $env:CES_MAX_SAMPLES_PER_FILE = '500'; $env:CES_PER_SHOT_NORM = '0'; $env:CES_SEED = '42'; $env:CES_MAX_VAL_SAMPLES = '40000'; $env:CES_SPLIT_TAG = 'val'; $env:CES_B129_PART = 'K'; $env:CUDA_VISIBLE_DEVICES = '-1'; py ces_prediction/experiments/b129_gp_anatomy/kernel_dt129.py; if ($LASTEXITCODE -ne 0) { throw 'kernel_dt129.py failed' } }
```

4. Part A (CPU, 실행 시간 모름; 진행은 블록 7로 다른 창에서 본다; GPU를 쓰지 않으므로 B125·B128이 GPU를 쓰는 동안에도 돌릴 수 있다):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Get-ChildItem Env: | Where-Object { $_.Name -like 'CES_*' } | ForEach-Object { Remove-Item -Path ('Env:' + $_.Name) }; $env:CES_DATA_DIR = 'C:\Users\lss\Documents\GitHub\ml-intern-revision\data'; $env:CES_DROP_STUCK_TARGETS = '1'; $env:CES_TI_SPIKE_CUT_EV = '3000'; $env:CES_PER_SHOT_NORM = '0'; $env:CES_B129_PART = 'A'; $env:CES_B129_TARGET = 'F'; $env:CES_B129_SPLIT = 'val'; $env:CUDA_VISIBLE_DEVICES = '-1'; py ces_prediction/experiments/b129_gp_anatomy/anatomy129.py; if ($LASTEXITCODE -ne 0) { throw 'anatomy129.py failed' } }
```

`FATAL: unpinned environment CES_DATA_DIR`가 나오면 메시지의 expected 값이 checkout의 실제 경로다. 등록 8.1절의 `str(ROOT / 'data')`이므로 그 값으로 바꿔 다시 실행한다.

5. 보고서와 독립 재계산:

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; py ces_prediction/experiments/b129_gp_anatomy/report129.py; if ($LASTEXITCODE -ne 0) { throw 'report129.py failed' }; py ces_prediction/experiments/b129_gp_anatomy/lead_checks/verify129.py; if ($LASTEXITCODE -ne 0) { throw 'verify129.py reported a failing check: see docs/paper/b129_lead_checks.md' } }
```

6. 완료 배선과 결과 커밋 (세 배선 파일이 다시 HEAD와 같아야 한다; B125 publication이 그사이에 세 파일을 바꿨다면 그 커밋 뒤에 실행한다; `--complete`는 COMPLETE 문단을 더하고 PREPARED 문단의 "Not yet run."을 COMPLETE 문단을 가리키는 말로 바꾼다):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; $w = @('README.md', 'HANDOVER.md', 'ces_prediction/experiments/README.md'); py ces_prediction/experiments/b129_gp_anatomy/wire129.py --complete; if ($LASTEXITCODE -ne 0) { throw 'wire129.py --complete failed' }; py -m pytest -q; if ($LASTEXITCODE -ne 0) { git restore -- $w; throw 'pytest failed: the three wiring files were restored to HEAD' }; py ces_prediction/check_records.py; if ($LASTEXITCODE -ne 0) { git restore -- $w; throw 'check_records.py failed: the three wiring files were restored to HEAD' }; $f = @('docs/paper/b129_kernel_dt.json', 'docs/paper/b129_anatomy.json', 'docs/paper/b129_gp_anatomy.md', 'docs/paper/b129_lead_checks.md', 'README.md', 'HANDOVER.md', 'ces_prediction/experiments/README.md'); git add -- $f; git diff --cached --name-status; git commit --only -m 'Publish author-run B129 GP-mean anatomy and kernel-by-dt readout' -- $f; if ($LASTEXITCODE -ne 0) { git restore --staged -- $f; git restore -- $w; throw 'commit failed: the B129 files were unstaged and the three wiring files restored to HEAD' }; git show --stat HEAD; git push origin HEAD }
```

블록 6의 실패 분기도 세 배선 파일을 HEAD로 되돌린다. `wire129.py --complete`가 쓰기 직전에 세 파일이 HEAD와 같음을 확인하므로 지워지는 것은 B129 COMPLETE 줄과 PREPARED 문단의 표시뿐이다. 결과 파일 네 개는 작업 트리에 남는다.

7. 진행 보기 (다른 창에서):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Get-Content data/.b129/progress.json }
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Get-Content data/.b129/events.jsonl -Tail 5 -Wait }
```

`progress.json`의 `phase`(`K_bins`, `K_statements`, `A_inputs`, `A_replay`, `A_readout`), `done`/`total`, `elapsed_s`, `eta_s`를 본다. `A_replay`의 `eta_s`는 지금 규칙 안의 남은 시간이고, `rule_k`가 일곱 규칙 가운데 몇째인지 보인다.

**결과가 나온 뒤.** `PROJECT_KNOWLEDGE.md`의 새 4.x 소절(진술 표, 읽는 법)과 `ces_prediction/check_records.py`의 `SOURCES`에 `docs/paper/b129_gp_anatomy.md`를 더하는 일은 결과 파일이 생긴 뒤 에이전트가 하며, 수치는 json에서만 가져온다(`HANDOVER.md` 5절 6항). 원고 반영은 저자의 결정 뒤에 한다.
