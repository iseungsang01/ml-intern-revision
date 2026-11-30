# B125 미시도 학습 후보 정리와 실행 계획

이전 후보 목록과 실제 등록·완료 기록을 대조했다. 준비 완료와 학습 완료를 구분한다. B90의 오래된 대기열은 재실행하지 않고 현재 causal F-only 계약으로 새로 등록한다.

| 후보 | 확인한 상태 | 이번 처리 |
|---|---|---|
| LSTM, LSTM ensemble/boosting | B106/B111/B116-B119 학습 기록 있음 | 중복 실행 제외 |
| causal TCN | B105/B114/B120 학습 기록 있음 | 중복 실행 제외 |
| 시간 감쇠 GRU, CES innovation GRU | B116 평가 | 중복 실행 제외 |
| 양수성·완화·변화율·가열 residual PINN | B122 평가 | 중복 실행 제외 |
| causal NBI memory, soft/hard anchor | B123 평가 | 중복 실행 제외 |
| 양의 scalar state, exposure readout | B124 감사·게시 완료 | 중복 실행 제외 |
| Huber / fixed Student-t | B90 준비 후 GPU 평가 보류 | 동일 GRU backbone의 손실 비교로 실행 |
| Gaussian mean/variance | B90 준비 후 GPU 평가 보류 | 동일 GRU의 joint NLL 팔로 실행 |
| discrete / continuous latent observer | B90 준비 후 GPU 평가 보류 | 64차원 학습 관측기 두 팔 실행 |
| 작은 causal attention / S4D·S5·Mamba | 조사 목록, 후속 GPU 실행 등록 찾지 못함 | 이번 5개 방향과 별개로 미시도 유지; 구현·온라인 비용 설계 필요 |
| TRAIN-only representation pretraining | DECISION의 조건부 후보, 실행 등록 찾지 못함 | 미시도 유지; 계산예산·scratch 대조 설계 필요 |
| teacher–student / view consistency | 조사·보류 후보 | 미시도 유지; 교사 누출·예산·목표 정의 필요 |
| causal CDE / ODE / conformal calibration | 조건부 조사 후보 | 이번 MSE 학습 묶음 제외; 별도 계약 필요 |

원천: method_selection_20261122.md, b90_status.md, fable_deep_review/DECISION.md, PREREGISTRATION_B90/B116/B122/B123/B124. 이 표의 미시도는 확인한 현 연구 계열 기록 범위이며 모든 과거 코드의 부재 증명이 아니다.

GPU 실행: MSE GRU 대조군 + Huber + Student-t + Gaussian NLL + discrete observer + continuous observer, 각 네 설계/seed1701, 총24개. 모든 후보는 causal이며 offline GP/PCHIP를 경쟁 기준으로 바꾸지 않는다. 같은 행의 causal GP+fast(조건별/공유)와 비교한다. B90 원래 LSTM/dual-target 실험의 재현이 아니라 현재39입력/F-only로 옮긴 새 비교다.

최소100epoch 이후 실제 lowLR·plateau 조건으로 종료하며 최저 VAL MSE checkpoint를 평가한다. fit당2시간/1000epoch, GPU전체60시간은 안전 상한이며 예상 완료시간이 아니다. 처음 실제64행 qualification의 스트리밍·인과성·역전파·NumPy·손실 검산을 모두 통과해야 본 학습에 들어간다. 기존 GPU 작업은 중단하지 않는다. 모든 프로세스는 숨김 실행한다.

실행 파일: experiments/b125_untried/common125.py (source/env), data125.py (고정 실제 자료), models125.py (신경망·손실·독립 NumPy), train125.py (qualification/학습/VAL), audit125.py (전체 VAL 검산·구간), queue125.py (순차 실행·검사·게시·알림). 등록: PREREGISTRATION_B125.md. 상태 data/.b125/workflow/status.json, progress.json 및 b125_status.md; 완료 결과 b125_untried.json/md. TEST 생성·채점 없음.

Gaussian 분산은 보고값 잔차의 학습 head이며 calibrated uncertainty·faithful regression·물리 잡음 분리를 주장하지 않는다. 관측기는 잠재 pseudo-observation update이며 보정된 물리장 필터가 아니다. 모델 크기와 실제 학습량을 보고하고 서로 다른 구조 차이를 하나의 물리 효과로 해석하지 않는다.
