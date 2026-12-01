# B131: GP+fast 잔차를 언제 줄일지 검증

저자가 후속 실험 실행과 GPU 사용을 승인했다. 기존 TX 자체를 유지하는 w=1을 포함하고, 상수 축소·관측 나이·GP 분산·나이와 이력 분산·나이와 GP 분산 게이트를 비교한다. GP 평균을 버리거나 고속 진단 부스팅을 없애지 않는다. 새로운 물리 법칙이나 Bayesian IDA라고 이름 붙이지 않는다. 정확한 규칙은 `ces_prediction/experiments/PREREGISTRATION_B131.md`가 우선한다.

기존 조건별 TX와 공유 규칙 TX를 각각 고정한다. 내부 TRAIN을 방전 군집 단위로 나눈 교차 예측에서만 게이트를 학습하고, 각 fold의 fast 정규화도 남은 TRAIN 파일로 다시 구한다. 기존 VAL에서 선택하거나 새 TEST를 채점하지 않는다. 모든 설계와 가용 조건을 보고한다. GP 분산과 단순한 이력 변동 폭의 효과를 구분하는 같은 계수 수의 대조도 둔다.

## 실행 순서

1. 번호 충돌을 fetch한 원격과 로컬의 실제 등록 파일로 확인한다. 등록·새 코드·본 계획·세 배선 파일을 커밋하고 push한 뒤에만 실제 자료 계산을 시작한다. 작업트리 README의 별도 종합문서 배선 행 등 다른 작업은 보존하고 stage에서 분리한다. 운용 영수증: `data/.b131_operator/`.
2. `run131.py`가 실제 TRAIN 입력의 수치·속도 검증 후 독립 GPU 자식 `variance131.py`를 실행한다. GPU가 실제로 빠르고 수치 일치가 확인될 때만 GP 계산에 적용한다. 자식 종료로 GPU 메모리를 반납한 뒤 CPU HGB 교차 학습으로 진행한다. GPU가 다른 계산에 사용 중이거나 가속 이득이 없으면 CPU를 쓴다. CPU/GPU 수치 불일치는 중단 조건이다.
3. TRAIN OOF 모델을 학습하고 모든 고정 게이트를 구한 뒤 원래 동결 모델의 VAL 예측에 적용한다. 각 기준선의 원 저장 결과 재현을 요구한다. 잔차 모델을 바꾸는 효과와 게이트 효과를 섞지 않는다.
4. producer 종료 코드가 영일 때만 `audit131.py`로 게이트 식, 실제 트리 경로, GP 표본 및 모든 구간을 재계산한다. 실패하면 다음 단계는 실행하지 않는다. 실패를 덮거나 자동 재시도하지 않는다.
5. 독립 PASS 뒤 생성 JSON·보고서·검산과 완료 배선을 커밋·push하고 연구 기록에 JSON에서 생성한 수치만 넣는다. 기존 논문 추정기·원고를 자동으로 바꾸지 않는다. B125·B128은 재개하지 않는다.

진행은 `data/.b131/progress.json`, 감독 상태는 `data/.b131_operator/status.json`이다. 창은 숨겨 실행한다. 실행 시간은 실측 전 약속하지 않으며 전체 안전 상한 도달은 미완료로 기록한다.

## 파일 배선

`common131.py`(등록 상수·게이트·구간) → `run131.py` → `variance131.py`와 `gp131.py`(GPU 적격성·GP 평균/분산) → 원형 그대로의 CPU HGB OOF 학습·게이트 적용 → `audit131.py`(별도 수치·구간 검산). 입력은 기존 실제 grid/rows·가용성 입력·mask·내부 manifest·B105 체크포인트와 저장 VAL이다. `data/.b131/`에 증거를 보존하고 `docs/paper/b131_residual_gate.json/md`, `b131_checks.md`를 생성한다.

Claude API 설계 검토는 익명 방법 요약으로 한 번 시도했지만 HTTP401로 답변을 받지 못했다. 승인받은 설계라고 쓰지 않는다. 자체 구현 검사와 독립 수치 검산의 범위를 명시한다.


## 실행 관측

B131 RUNNING / actual qualified GPU GP stage: registration820bf07 pushed before qualification. Real TRAIN512queries: exact selected grid indices, CPU/GPU mean max difference2.16005e-12eV, variance max difference1.81899e-10eV2; batch median speed ratio1.68891. Timing is qualification-batch only, not full-workflow speed. Frozen causal GP mean replay and raw variance are running on the authorized GPU; the GPU child exits before96CPU HGB OOF fits. No final MSE claim; independent tree/gate/all-interval audit follows. No TEST, no B125/B128 resume, no automatic retry/follow-up. Live data/.b131/progress.json and data/.b131_operator/status.json; scientific sources and registrations frozen. Claude review request returned HTTP401, no advice received.
