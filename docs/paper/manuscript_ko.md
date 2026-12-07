# KSTAR의 CES 없는 이온 온도 가상 진단을 위한 시간·다중 진단 정보

**방법론 개정본: 공통 시간순 주 실험 진행 중.**

## 초록

현재 방전의 CES 초기값·후속 측정 없이 BES/ECEI로 KSTAR 페데스탈 상단 측정선의 CES 보고 이온 온도를 인과적으로 추정한다. 공통 시간순 평가에서 인접 방전 군집을 보존하고 이전 개발 방전과 후기 평가 방전을 분리한다. 개발 집합 내부 군집 교차검증으로 공통 학습 종료점을 정한 뒤 모든 신경망을 개발 전체에서 다시 학습한다. TCN, 단일층 LSTM, 시간·특징 Mixer와 순간값 MLP는 무작위 초기화하며 매개변수 규모·학습 질의·업데이트 예산을 맞춘다. 같은 TCN의 센서 제거로 BES/ECEI 상보성을, 고정 TCN–Mixer 평균으로 모델 결합을 시험한다. 모든 최종 추정기는 같은 후기 방전의 같은 행에서 비교한다. 이 절차로 시간 정보·진단별 기여·학습 경로의 효과를 구분한다.

**주요어:** KSTAR; 이온 온도; 가상 진단; 인과 추정; 시간순 일반화.

## 1. 서론

이온 온도 변화는 초전도 토카막 KSTAR의 가장자리 플라즈마를 이해하는 데 필요하다[7,8]. 전하 교환 분광(CES)은 충분한 광량과 기기 보정을 거친 분광 분석으로 온도·회전을 얻는다[5,9]. 검출기 신호가 취득되는 것과 처리된 온도가 추정기에 제공되는 것은 다르다. 빔 중단과 피팅 실패는 처리 기록에도 결측을 남긴다.

현재 방전의 CES 온도가 전혀 입력되지 않는 가상 진단을 다룬다. 이전 방전의 CES로 지도 학습하고 현재·과거 BES/ECEI로 절대 온도 수준과 변화를 추정한다. 실측 온도 기준점과 예측 온도 되먹임을 사용하지 않는다.

BES는 밀도·밀도 요동과 관련된 빔 방출에 반응하며[10], ECEI는 전자 온도와 관련된 방출의 공간·시간 변화를 관측한다[11]. 이들은 공유 플라즈마 변화 정보를 담을 수 있지만 이온 온도를 직접 보정 측정하는 신호는 아니다. 시간 이력과 두 진단의 결합이 방전 및 캠페인 시간에 걸쳐 유용한 표적 정보를 주는지가 연구 질문이다.

RTCAKENN은 진단 결측에 대응하는 운동학 프로파일 복원을[1], NN-CES는 측정 스펙트럼에서의 매개변수 추론을 다룬다[5]. 여기서는 다른 국소 진단을 입력하여 CES 한 채널을 추정한다. TCN[2], 순환 처리[3], 시간·특징 MLP[6]를 순간값·특징 기반 대조와 함께 비교한다.

평가는 하나의 공통 시간순 집합을 중심으로 구성한다. 같은 자료 경계, 새로운 초기화와 일치시킨 신경망 예산으로 모델·입력 비교를 해석한다. 이 절차를 동기화한 과거 탐색 비교는 보충에 따로 보존한다.

## 2. 측정 자료와 추정 문제

### 2.1. 표적과 센서 자료

표적 \(F_k\)는 CES 채널 18, 대반경 2.198 m, 중간면 \(Z=0.0\) m의 처리된 C VI 온도 보고값이다. 취득 기록은 이 측정선을 페데스탈 상단으로 기술한다. 자료는 2022년 캠페인 방전 30801--32751에서 수집되었다. 본문의 \(T_i\)는 이 분광 보고값이다.

입력은 BES 9개 채널(105–107, 205–207, 305–307), ECEI 4개 채널(GT1103–GT1403)이다. 취득 설명에 따르면 CES 표적 반경에서 1–2 cm 이내로 정렬되어 있다. 보정된 밀도·전자 온도·열원이 아닌 검출기 신호로 취급한다.

원본 641개 방전 파일·247,207개 행에서 지정된 양 끝 관리용 행을 제거하면 245,925개 센서 격자 행이다. 센서는 명목 10 ms 격자의 단일 스냅샷이며 노출 창 평균이나 원래 대역폭의 파형이 아니다. 계측기 유지값과 3000 eV 초과 보고값은 지도 학습·채점에서 제외한다. 표적 결측은 그대로 유지한다. 새 주 평가 자료에는 선행 CES 이력이 필요 없는 초기 보고값까지 포함한 유한 정제 F 225,793개가 있다.

### 2.2. 온도 되먹임 없는 인과 윈도

센서와 \(\log(1+\delta t_k)\)를 \(x_k\)로 둔다. \(\delta t_k\)는 이전 보존 표본에서 경과한 시간이다. 센서 NaN은 해당 TRAIN 평균으로 대치하고 고정 TRAIN 평균·표준편차로 정규화한다. 표적 통계도 TRAIN에서만 정하며 방전별 재조정을 하지 않는다.

질의 \(k\)의 시간 입력은 같은 방전의 최근 최대 127개 보존 행이다. 가용 행을 앞부분에 배치하고 남는 위치를 0으로 패딩하며 유효성 특징으로 패딩을 구별한다. \(W_k\)는 위치당 15개 특징이며 패딩 이외의 모든 시점은 질의 이전 또는 현재다.

\[
\widehat T_{i,k}=\mu_T+\sigma_T f_\theta(W_k,\ell_k).
\]

\(\ell_k\)는 가용 행 수, \(\mu_T,\sigma_T\)는 고정 TRAIN 표적 통계다. 순간값 MLP는 현재 행만 읽고 다른 추정기는 같은 유한 과거 윈도를 읽는다. 실측·예측 온도는 어느 입력에도 없다.

![인과적 센서–온도 추정](figures/method_overview_primary_ko.pdf)

**그림 1.** 대표 TCN의 센서 정규화·윈도 구성·온도 추정 경로. 시간 간격과 패딩 지시자가 입력을 완성한다. CES 분기는 TRAIN 지도 신호만 제공한다. 텐서 격자는 가상 신호 진폭이 아닌 축을 나타낸다.

이력은 각 방전에 보존된 초기 센서에서 시작한다. 라벨 결측 행도 센서 문맥에 남는다. 방전 내부 시간 공백에서 초기화하지 않고 실제 시간 차이를 제공하며 관측하지 않은 중간 표본은 만들지 않는다. 윈도 한계는 물리적 시간이 아닌 보존 행 수다.

## 3. 공통 검증과 조건을 맞춘 추정기

### 3.1. 시간순 평가와 개발 내부 선택

전달 shot 번호를 정렬하고 연속 차이가 3 이하인 방전을 같은 군집으로 연결한다. 모든 학습·평가 경계에서 군집 전체를 유지한다. 마지막 30%의 시간순 군집이 하나의 외부 평가 집합이며 모든 개발 방전은 평가 방전보다 앞선다. 이런 구조적 분할은 무작위 행 분할과 다른 일반화 질문이다[12].

개발 집합은 방전 30801–32076, 60개 군집·유한 F를 제공하는 443개 방전·지도 행 177,976개다. 공통 후기 집합은 32080–32751, 27개 군집·194개 방전·채점 행 47,817개다. 센서 통계에는 배정 TRAIN 군집의 라벨 없는 보존 행도 포함한다.

개발 안에서 3개 군집 fold로 내부 검증한다. 값·모델 오차를 보지 않고 라벨 개수로 전체 군집의 배정을 균형화한다. 각 내부 fit의 통계는 자체 TRAIN에서만 구한다. 후보는 32, 64, 128 epoch이며 모든 신경망·fold의 내부 검증 제곱오차 합으로 공통 종료점 하나를 정한다.

\[
E^*=\arg\min_{E\in\mathcal E}\sum_{j\in\mathcal J}\sum_{m\in\mathcal M}\sum_{k\in\mathcal V_j}(\widehat T^{(j,m,E)}_{i,k}-F_k)^2.
\]

동률이면 앞선 종료점을 사용한다. 최종 신경망은 개발 전체에서 무작위 초기화하여 같은 \(E^*\)와 그 시점까지의 동일 학습률 궤적으로 재학습한다. 외부 오차로 종료점·seed·결합 가중치·입력을 정하지 않는다.

![공통 시간순 검증](figures/primary_validation_ko.pdf)

**그림 2.** 시간순 경계 안에서 개발 절차 전체를 수행한다. 내부 군집 검증으로 공통 종료점을 정하고 개발 전체로 재학습한다. 고정 예측기에 같은 후기 채점 행을 제공하며 후기 집합은 정규화·종료점 선택으로 되돌아가지 않는다.

**표 1.** 내부 학습·검증과 최종 공통 평가의 지지집합. 방전 수는 유한 정제 F를 제공하는 방전 수다.

| 단계 | 집합 | 군집 | 유효 F 방전 | 표적 행 |
|---|---|---|---|---|
| 내부 1 | TRAIN | 40 | 298 | 118,648 |
| 내부 1 | VAL | 20 | 145 | 59,328 |
| 내부 2 | TRAIN | 40 | 287 | 118,653 |
| 내부 2 | VAL | 20 | 156 | 59,323 |
| 내부 3 | TRAIN | 40 | 301 | 118,651 |
| 내부 3 | VAL | 20 | 142 | 59,325 |
| 최종 재학습 | 개발 전체 | 60 | 443 | 177,976 |
| 고정 평가 | 시간순 TEST | 27 | 194 | 47,817 |

### 3.2. 새로운 신경망과 정보 기여 대조

모든 신경망은 무작위 초기화·정규화 온도 제곱오차 손실·동일 TRAIN 질의 순서·동일 업데이트 수를 사용한다. 온도 값을 보지 않고 폭을 선택하여 TCN 대비 10% 이내의 매개변수 수를 맞춘다. 표 2는 실제 구성을 보인다. 비교 대상은 고정한 설정과 입력 표현이다.

**표 2.** 신경망 구성과 매개변수 수. 센서 제거 TCN은 구조·초기화를 유지하고 제외한 진단만 0으로 설정한다.

| 추정기 | 구조 | 매개변수 |
|---|---|---|
| TCN | 6개 잔차 블록; 폭 128 | 307,841 |
| LSTM | 단일 순환층; 폭 264 | 314,289 |
| Mixer | 시간·특징 MLP; 폭 120 | 309,517 |
| Snapshot MLP | 순간값 MLP; 폭 384 | 302,209 |
| TCN, BES only | Same TCN; BES input | 307,841 |
| TCN, ECEI only | Same TCN; ECEI input | 307,841 |

TCN은 폭 128로 투영한 뒤 커널 3, 팽창률 1, 2, 4, 8, 16, 32의 단일 합성곱 잔차 블록 6개를 사용한다. 유한 문맥은 127행이며 블록은 다음과 같다.

\[
\begin{aligned}
z_{\ell,k}&=\operatorname{GELU}(\operatorname{LN}_\ell(h_{\ell-1,k})),\\
h_{\ell,k}&=h_{\ell-1,k}+\operatorname{Dropout}\!\left[\operatorname{GELU}\!\left(b_\ell+\sum_{q=0}^{K-1}W_{\ell,q}z_{\ell,k-qd_\ell}\right)\right].
\end{aligned}
\]

출력층은 특징 LayerNorm과 비선형 스칼라 출력층이다. LayerNorm은 각 시점의 특징 축에 작용한다. LSTM은 단일 순환층·비선형 출력층을 사용하며 현재 위치를 읽는다. Mixer는 가용 질의 윈도 안에서 시간·특징 MLP를 번갈아 적용하므로 관측된 미래 표본을 읽지 않는다. 순간값 MLP는 용량을 맞춘 현재 입력 대조다.

![실제 TCN 블록과 시간 문맥](figures/tcn_architecture_primary_ko.pdf)

**그림 3.** 팽창 인과 문맥과 단일 합성곱의 사전 정규화 잔차 블록. 연결 예시는 위의 전체 팽창률로 확장된다. 모든 시간 모델은 같은 가용 입력 윈도 길이를 사용한다.

### 3.3. 특징 기반 대조와 고정 결합

비신경망 기준은 TRAIN 평균, 순간값 histogram gradient boosting, 이력 요약 boosting이다. 이력 요약은 같은 가용 센서·시계 윈도의 현재값·평균·표준편차·현재와 초기값 차이다. 트리 반복·설정은 외부 오차로 정하지 않는다.

각 최종 신경망은 같은 3개 seed의 eV 출력을 동일 가중 평균한다. 별도 고정 결합은 TCN 평균과 Mixer 평균을 절반씩 결합한다.

\[
\widehat T^{(m)}_{i,k}=\frac{1}{S}\sum_{s=1}^{S}\widehat T^{(m,s)}_{i,k},\qquad
\widehat T^{\mathrm{mix}}_{i,k}=\tfrac12\widehat T^{\mathrm{TCN}}_{i,k}+\tfrac12\widehat T^{\mathrm{Mixer}}_{i,k}.
\]

이는 같은 개발 집합의 seed 앙상블이며 이전 V1–V4 모델들은 구성원이 아니다. 고정 결합은 해당 구성 전문가와 동일 행에서 직접 비교한다. 보충 S1에 최적화·전체 결합도를 제시한다.

### 3.4. 지표·대응 비교·군집 민감도

공통 적격 행 \(\mathcal Q\)에서

\[
\operatorname{MSE}(M)=\frac{1}{|\mathcal Q|}\sum_{k\in\mathcal Q}(\widehat T^M_{i,k}-F_k)^2,\quad
\operatorname{RMSE}(M)=\sqrt{\operatorname{MSE}(M)},\quad
\Delta_{A:B}=100\left[\frac{\operatorname{MSE}(A)}{\operatorname{MSE}(B)}-1\right]\%.
\]

음수 대조는 후보 MSE가 작다는 뜻이다. 주 행 가중 지표와 함께 군집 균등 MSE·MAE·편향을 보고한다. 군집 전체를 유지하는 20,000회 대응 재표집으로 명목 95% 백분위 구간을 구한다. 군집 하나씩 제외한 대조 범위로 특정 군집의 부호 영향을 확인한다. Seed·경과 시간별 결과도 함께 보고하며 시간 구간으로 전환 규칙을 선택하지 않는다.

**구간 색상:** 구간 전체 음수; 구간 전체 양수; 0 포함.

## 4. 공통 시간순 주 결과

고정된 비교의 공통 시간순 주 결과는 아직 완료되지 않았다. 이전 내부 검증 점수를 이 평가 결과로 대체하지 않는다.

이전 V1–V4 내부 검증은 개발 근거로 보충 S3에 함께 남긴다. 체크포인트 이력·채점 행·초기화 규칙이 새 실험과 다르므로 주 시간순 표에 끼우거나 버전 간 오차 감소율을 구성하지 않는다.

## 5. 논의

### 5.1. 통제 대조가 식별하는 것

시간·순간값 대조는 용량과 업데이트 노출을 맞췄을 때 과거 센서가 현재 상태 이상의 정보를 제공하는지 묻는다. 센서 제거는 같은 TCN 안에서 BES/ECEI의 상보성을 묻는다. TCN/LSTM/Mixer는 같은 유한 입력 문맥에서 시간 표현을 비교한다. 고정 결합은 외부 오차로 가중치를 학습하지 않고 해당 단일 구성원 대비 효과를 평가한다.

### 5.2. 물리적 해석과 진단 활용

가능한 해석은 공유 플라즈마 변화의 통계적 관측 가능성이다. 밀도에 반응하는 빔 방출과 전자 방출에는 CES 보고값과 함께 변하는 가둠·가열 반응·가장자리 천이 정보가 담길 수 있다[8,10,11]. TRAIN 전체 정규화는 방전별 재조정으로 없애지 않은 수준 연관성을 보존한다. 이 정보가 절대 수준 추정을 도울 수 있지만 검출기 전압을 유일한 이온 온도계로 바꾸지는 않는다.

시간순 경계는 후기 캠페인 조건으로의 전이를 시험한다. 그 방전들에 하나의 학습 규칙을 유지하는 것이 목표다. 한 개 시계열이나 분할별 최소 오차로 그 규칙을 정의하지 않으며 모델 계열·seed·결합 설정은 공통 평가 전에 고정한다.

### 5.3. 한계와 범위

이 캠페인은 이미 이전 모델 개발에 활용되었다. 새 학습·평가 경계가 현재 절차 안의 격리를 개선하지만 미사용 외부 연구를 만들지는 않는다. 과거 평가 재사용의 선택 낙관성은 남으며[13], 모든 방법 결정에서 제외된 다른 캠페인이 필요하다. 군집 백분위 구간은 고정 예측기·관측 군집에 조건부이고 재학습·선택 불확실성과 유한 군집 포함률 보장을 제공하지 않는다[14]. 재표집 횟수가 독립 군집 수를 늘리지는 않는다.

표적은 독립 주 이온 온도 기준이 아닌 C VI 분광·피팅 산포를 포함한다. 채널 식별자·상대 반경 정렬은 개별 센서 보정 좌표나 이동하는 페데스탈에 대한 일정 자속 위치를 보장하지 않는다. 정제 보고값이 있는 곳의 정확도는 실제 무표적 구간의 오차나 미시적 센서–온도 기전을 입증하지 않는다.

신경망 용량·업데이트 예산을 맞췄지만 계열 전체의 성능 상한이나 동일 실시간 연산량을 비교하는 것은 아니다. LSTM도 질의 윈도의 유한 문맥을 사용한다. 자료는 원래 대역폭의 전체 파형이 아닌 보존 스냅샷이다. 인과 재생·유한 문맥은 실제 취득부터 출력까지의 지연이나 PCS 적용을 입증하지 않는다. Mirnov 조건부 불확도·온도 되먹임·회전은 별도 질문이다.

## 6. 결론

무CES 이온 온도 가상 진단을 위해 시간·진단별 통제 대조, 개발 내부의 종료점 선택과 하나의 공통 시간순 평가를 구성했다. 초기화·매개변수 규모·업데이트 노출을 맞춰 과거 시스템 비교의 모호함을 줄인다. 추정기 선택과 입력 표현의 실제 기여는 완료된 공통 집합 결과로 판정한다.

## 자료 이용

KSTAR 측정값·예측 궤적은 자료 접근 권한을 따른다. 집계 프로토콜·모델 명세·원천 해시·검증 보고를 연구 코드에 보존한다. 원고 표는 새 학습·재채점 없이 해당 기록에서 생성한다.

## 참고문헌

[1] Shousha R, Seo J, Erickson K, Xing Z, Kim S K, Abbate J and Kolemen E 2024 Machine learning-based real-time kinetic profile reconstruction in DIII-D *Nuclear Fusion* **64** 026006. [doi:10.1088/1741-4326/ad142f](https://doi.org/10.1088/1741-4326/ad142f).

[2] Bai S, Kolter J Z and Koltun V 2018 An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. [arXiv:1803.01271](https://arxiv.org/abs/1803.01271).

[3] Hochreiter S and Schmidhuber J 1997 Long short-term memory *Neural Computation* **9** 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[4] Braun S, Jordan M I, Bach F and Holzmüller D 2026 EpICL: Epistemic tabular foundation models for full Bayesian inference. [arXiv:2612.04473](https://arxiv.org/abs/2612.04473). Preprint; the evaluated implementation and pretrained configuration are pinned in the accompanying provenance.

[5] Lee J K, Ko W H, Lee H H, Kim B, Lee Y H, Shin G W, Kim J and Lee J M 2026 Neural network-based analysis of charge exchange spectra in KSTAR *Fusion Engineering and Design* **222** 115518. [doi:10.1016/j.fusengdes.2025.115518](https://doi.org/10.1016/j.fusengdes.2025.115518).

[6] Chen S-A, Li C-L, Yoder N, Arik S O and Pfister T 2023 TSMixer: An all-MLP architecture for time series forecasting. [arXiv:2303.06053](https://arxiv.org/abs/2303.06053).

[7] Lee G S et al 2001 Design and construction of the KSTAR tokamak *Nuclear Fusion* **41** 1515–1523. [doi:10.1088/0029-5515/41/10/318](https://doi.org/10.1088/0029-5515/41/10/318).

[8] Lee S G et al 2022 Overview and recent progress of KSTAR diagnostics *Journal of Instrumentation* **17** C01065. [doi:10.1088/1748-0221/17/01/C01065](https://doi.org/10.1088/1748-0221/17/01/C01065).

[9] Ko W-H, Lee H, Seo D and Kwon M 2010 Charge exchange spectroscopy system calibration for ion temperature measurement in KSTAR *Review of Scientific Instruments* **81** 10D740. [doi:10.1063/1.3496991](https://doi.org/10.1063/1.3496991).

[10] Nam Y U, Zoletnik S, Lampert M, Kovácsik Á and Wi H M 2014 Edge electron density profiles and fluctuations measured by two-dimensional beam emission spectroscopy in the KSTAR *Review of Scientific Instruments* **85** 11E434. [doi:10.1063/1.4894839](https://doi.org/10.1063/1.4894839).

[11] Yun G S et al 2014 Quasi 3D ECE imaging system for study of MHD instabilities in KSTAR *Review of Scientific Instruments* **85** 11D820. [doi:10.1063/1.4890401](https://doi.org/10.1063/1.4890401).

[12] Roberts D R et al 2017 Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure *Ecography* **40** 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

[13] Varma S and Simon R 2006 Bias in error estimation when using cross-validation for model selection *BMC Bioinformatics* **7** 91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[14] Cameron A C and Miller D L 2015 A practitioner's guide to cluster-robust inference *Journal of Human Resources* **50** 317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).
