# 진행 상태와 남은 검증

- 완료 · 같은 TCN의 온도 변화 추적, NBI에 BES를 추가하는 대조, TRAIN 입력 거리 기반 오차 위험 선별, 예측 구간 보정과 GPU 지연. [검증 집계](evidence/extended_chronological.json)
- Elice 학습 중 · B166은 시간 순서, 과거 평균과 ECEI 평활화·현재값·지연을 비교한다.
- Elice 대기 · B169는 B166 뒤에 기존 BES 단독 TCN의 손실을 바꿔 전 프레임의 점오차·변화량 오차·큰 오차를 비교한다.
- MAST 사전 확인 완료 · BES와 CXRS Ti의 유효 시간 중첩을 확인했다. 교차 장치 비교에는 BES 측정 위치 검증이 필요하다.
