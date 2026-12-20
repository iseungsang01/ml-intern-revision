# 진행 상태와 남은 검증

- [B196](../../ces_prediction/experiments/PREREGISTRATION_B196.md) · [동일 조건 고속 BES 실험](../../ces_prediction/experiments/b196_matched_thesis.py). 같은 TCN과 채점 행으로 파형·NBI·ECEI·Mirnov와 변화량 손실을 비교한다.

- 완료 · 같은 TCN의 온도 변화 추적, NBI에 BES를 추가하는 대조, TRAIN 입력 거리 기반 오차 위험 선별, 예측 구간 보정과 GPU 지연. [검증 집계](evidence/extended_chronological.json)
- Elice 완료 · 기존 시간 순서·ECEI 대조와 손실 대조를 B178에서 저장 예측으로 재계산했다. 현재 [연구 트리](research_tree.html)에 반영했다.
- MAST 사전 확인 완료 · BES와 CXRS Ti의 유효 시간 중첩을 확인했다. 교차 장치 비교에는 BES 측정 위치 검증이 필요하다.
