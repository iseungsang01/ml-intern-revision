# 남은 연구 검증

저자 지시에 따라 검증 자체를 다시 구성한 [B155 사전등록](../../ces_prediction/experiments/PREREGISTRATION_B155.md)과 [실행 코드](../../ces_prediction/experiments/b155_validation/run155.py)를 추가했다. 하나의 공통 시간순 평가 집합, development 내부 군집 교차검증, 무작위 초기화·동일 신경망 예산·공통 종료점·세 seed 평균을 사용한다. 이전 V1–V4 결과와 섞지 않으며 기존 캠페인을 완전 미사용 자료로 부르지 않는다. 배정·학습·결과 수치는 실행 후 JSON에서 생성한다.

B155의 [수치 설정](../../ces_prediction/experiments/b155_validation/config.json), [자료·분할](../../ces_prediction/experiments/b155_validation/data155.py), [새 모델](../../ces_prediction/experiments/b155_validation/models155.py), [별도 산술·CPU 재생 검사](../../ces_prediction/experiments/b155_validation/verify155.py), [설계 검사](../../tests/test_b155_design.py)를 함께 고정한다.

## 현재 논문 완성 순서

새 요청으로 [고정 TCN＋LSTM 평균·GP 사례](../../ces_prediction/experiments/PREREGISTRATION_B158.md)와 [NBI·Mirnov 입력 대조](../../ces_prediction/experiments/PREREGISTRATION_B159.md)를 추가했다. GP는 지연을 명시한 과거 CES를 받는 참조이며 무CES 모델과 입력 조건이 다르다. 그림은 전체 비교와 구분한 결과 기반 예시다. 신호 대조는 같은 TCN·가용성 메타데이터·학습량으로 빔 이후 BES 정보와 Mirnov 추가 가치를 분리한다.

공통 평가의 신경망 학습·집계·독립 검증은 완료했고 새 결과를 가져왔다. 현재는 동일 구조 현재 센서 TCN의 추가 학습이 진행 중이다. 그 뒤 [주장별 정보 가치·조건 분석](../../ces_prediction/experiments/PREREGISTRATION_B157.md)이 저장 예측만으로 자동 실행된다. 전체 집계 결과 확인 후 설계한 조건 분석이므로 탐색적으로 보고하며, 현재 결과와 정확한 하위 질문은 [CLAIMS.md](CLAIMS.md)에서 확인한다.

저자 요청으로 boosting 비교는 논문에서 제외하고 원래 B155 내부 기록에 보존한다. [B156](../../ces_prediction/experiments/PREREGISTRATION_B156.md)은 같은 TCN의 과거 센서 정보만 제거한 모델을 같은 개발 전체·seed·학습량으로 추가한다. B155 완료·검사 후 Elice에서 실행하며 원래 종료점 선택과 실행 코드를 바꾸지 않는다. 논문의 핵심 시간 대조는 이력 TCN/현재 센서 TCN이고, 순간값 MLP와 LSTM·Mixer 및 센서 제거는 별도 질문이다. B156은 공통 종료점 선택에 참여하지 않았음을 명시한다.

1. 완료·검증된 공통 평가를 고정하고 현재 센서 TCN 추가 학습·검증을 완료한다. 결과를 보고 학습 규칙이나 외부 집합을 다시 고르지 않는다.
2. 추가 대조와 조건 분석의 통과 보고를 가져온다. `primary155.py`·`current_tcn_results.py`로 주 표를 생성하고 seed·군집 균등·군집 제외·조건별 근거를 함께 확인한다.
3. 실제 수치가 확인된 뒤 초록·주 결과·논의·결론을 마무리한다. 진행 중인 방법론 초안에 과거 VAL 점수를 대체 삽입하지 않는다.
4. 원래 진단의 취득 시각·가용성·개별 좌표를 확보하고, 별도 캠페인 및 새 모델 묶음의 전체 지연을 후속 검증으로 구분한다.

이전 V1–V4·센서 대조·불확도 결과는 보충의 개발 근거와 원천 보고에 보존한다. 같은 무CES 조건의 회전과 온도 되먹임은 주 비교와 분리한다.
