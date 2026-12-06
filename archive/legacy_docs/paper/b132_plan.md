# B132: 시나리오별 잔차 규모를 반영한 재학습

저자는 개선 실험을 계속하고 시나리오 평가 개선도 고려하라고 지시한 뒤, 설계 중 중단·이어가기를 요청했다. 중단 시점에는 B132 코드·등록·실행이 없었다. 이번 재개에서 새 코드와 등록을 작성한다. 정확한 선택·판정은 `ces_prediction/experiments/PREREGISTRATION_B132.md`가 우선한다. B125·B128은 재개하지 않는다.

## 방향

B131의 사후 잔차 축소와 달리, 잔차 모델 학습 자체의 조건 간 균형을 바꾼다. TRAIN에서만 관측 나이별 GP 잔차 위험을 구하고, 원 학습·손실 가중만 변경·표적/출력 정규화를 분리한다. 같은 부스팅 구현과 입력을 유지한다. 공유 모델의 용량 부족을 정규화 효과로 오해하지 않도록 두 고정 트리 예산을 모두 보고한다. 기존 조건별 GP+fast와도 직접 비교한다. 아직 성능 개선을 가정하지 않는다.

## 시나리오 평가

기존 일곱 가용 조건의 채점 집합·동일 가중 평균을 보존한다. 추가 K10은 공유 모델·정규화 학습에서 제외한 상태로 평가하고, K10으로 따로 학습한 조건별 참고 모델을 명시적으로 구분한다. K10은 기존 B78의 고정 공통 cadence 집합을 사용한다. 여덟 조건 점수는 이전 일곱 조건 점수와 직접 비교해 개선이라고 하지 않는다. 각 조건의 원래 채점 집합과 모든 조건에서 같은 행을 쓰는 matched 결과를 둘 다 공개한다. 네 검증 설계는 동등하게 보고한다.

## 실행과 복구

1. fetch한 원격·로컬에서 새 번호를 확인하고 등록·세 코드·본 계획·세 배선 파일을 이름 지정 커밋·push한다. README의 다른 종합문서 배선 행 등 다른 세션 변경은 index에서 분리하고 보존한다.
2. 문법 검사·전체 기존 시험·기록 검사를 통과한 뒤 실제 TRAIN K10 GP 입력을 먼저 재현한다. 원 pooled 모델 재학습이 원래 저장 VAL과 같아야 더 긴 학습을 진행한다.
3. 숨긴 프로세스에서 `run132.py`를 실행한다. 원래 CPU HGB를 유지하며 이미 계산한 GP 입력을 재사용한다. GPU 승인은 유지되지만 엔진을 바꿔 학습 효과를 섞거나 GPU를 쓰기 위해 불필요한 계산을 반복하지 않는다.
4. 종료 코드가 영일 때만 `audit132.py`로 TRAIN 척도·K10 인과 경계·모든 VAL 트리 예측·점수·구간을 재계산한다. 실패하면 후속 처리를 멈추고 로그·부분 결과를 보존하며 자동 재시도하지 않는다.
5. 독립 PASS 뒤 결과 JSON·보고서·검산과 배선을 커밋·push한다. 연구 기록 숫자는 JSON에서 생성하며 원고 추정기는 자동 교체하지 않는다.

각 unit에 pooled100 재현, K10 specialist100, pooled700, weighted100/700, normalized100/700을 새로 학습한다. 트리 수만으로 학습 계산량이 같은 비교라고 주장하지 않고 행 수와 시간을 함께 기록한다. 모든 변형을 보고하며 VAL에서 최선의 예산이나 평가 집합을 고르지 않는다.

진행: `data/.b132/progress.json`, 감독: `data/.b132_operator/status.json`. 입력·모델·척도·원 지원 행과 공통 행을 `data/.b132/`에 보존한다. 출력은 `docs/paper/b132_scenario_scale.json/md`, `b132_checks.md`다. API 검토는 마지막 인증 실패 이후 갱신 증거가 없어 재호출하지 않았고, 검토 승인을 받은 것으로 쓰지 않는다.


## 실행 관측

검산 통과 이후의 기록 생성·전체 시험·배선 분리 stage·결과 및 기록 커밋·push도 숨긴 `data/.b132_operator/closeout.py`가 이어서 처리한다. 감독은 `closeout_status.json`에 남긴다. 과학 단계 실패, 입력/결과 hash 불일치, 기존 stage나 기록 문서의 다른 변경, 시험·commit·push 실패가 있으면 결과를 강제로 게시하지 않고 중단한다. 다른 변경을 restore하거나 과학 fit을 재시도하지 않는다. 이 후처리 추가는 과학 코드·등록·판정·평가를 바꾸지 않는다.

B132 RUNNING: registration/source0d538e7 pushed before actual calculations. Original pooled100frozen VAL replay and K10 TRAIN allowed-history qualification passed for the first design; observed completed fits 11/28. Same CPU HGB engine, original seven-condition score unchanged, added held-condition K10 and matched-row8scenario scores; raw/weighted/normalized targets and100/700tree capacity controls all fixed. No final performance statement; all fits, fixed readout and independent profile/tree/K10/interval audit follow automatically. Sources/registration frozen; no TEST/L5, no B125/B128 resume. Live data/.b132/progress.json and data/.b132_operator/status.json, plan docs/paper/b132_plan.md. Preserve other sessions changes; no automatic scientific retry.
