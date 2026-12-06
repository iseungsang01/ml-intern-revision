# B133: 일반 추정·재귀 운용·인과 융합 비교

저자는 GP+fast/LSTM/TCN을 같은 shot의 일반 운용과 추정값 되먹임 운용에서 비교하고 각 계열의 후속 개선까지 진행하라고 승인했다. 기존 36-fit 가용성 확장안 대신 실제 own-output trajectory를 비교한다. 정확한 조건·질문·판정은 PREREGISTRATION_B133.md가 우선한다.

이번 배치는 저장 모델 평가다. 세 계열이 모두 있는 네 검증 설계와, V1만 저장된 장기학습 direct/anchor LSTM을 구분한다. 정상 전체 prefix의 원 결과 재현, 반복 K10, 단기/장기 중단과 복귀, 최대3s free run, 단순 되먹임/복귀 정리/실제 나이 보존, 두 방향 전환과 고정 혼합을 비교한다. 모든 hybrid는 자신의 최종 출력을 다음 입력으로 사용한다. CPU 추론이며 GPU 학습을 재개하지 않는다.

후속 개선은 특정 모델을 미리 탈락시키지 않는다. GP+fast에는 실제/추정 원천을 구분한 이력·잔차 학습, LSTM/TCN에는 TRAIN 재귀 이력에 노출하는 학습과 일반/재귀 손실의 통제 비교, 융합에는 TRAIN 내부에서만 정한 전환/가중 학습을 검토한다. 실제/추정 입력 분포, 부재 중 편향, 복귀 오차를 이번 결과에서 먼저 분리한 뒤 별도 등록한다. 재학습 후에는 자기 출력을 넣은 전체 경로를 다시 평가하며 원 모델에서 얻은 예측을 이어 붙이지 않는다. 기존 B125 중단·B128 미실행 상태는 유지한다.

실행: 등록과 전체 새 코드/배선을 커밋·push한 뒤 `py -m pytest -q`, `py ces_prediction/check_records.py`, 숨긴 `py ces_prediction/experiments/b133_recursive/queue133.py`. 각 child는 명시한 CES_* 환경으로 실행한다. source/실제 TRAIN 비간섭/정상 원 결과 재현 실패 시 정지하고 원인을 보존한다. 임의 수정·자동 재실행 금지. 완료 시 독립 입력/방정식/통계 검산, JSON 생성 기록, 전체 검사, 결과 커밋·push가 이어진다.

진행: `data/.b133/progress.json`, `data/.b133/workflow/status.json`, `heartbeat.json`, child별 stdout/stderr. 결과: `docs/paper/b133_recursive.json/md`, `b133_checks.md`. API 인증 실패 기록은 보존하며 이번 설계를 Claude 승인으로 표시하지 않는다. 일반 운용 정확도와 재귀 적용 근거를 따로 보고하고 새로운 수학적/물리적 성질을 가정하지 않는다.

초기 qualification은 focused params의 best_sha256 키 차이로 모델 로딩 중 종료됐다. numerical qualification/replay/fit은 시작되지 않았다. ADDENDUM1 -> `b133_schema/adapter133.py`는 원 fit_complete와 params의 files/best.npz 해시를 교차 검증해 메모리 alias만 제공한다. 원본·실패 로그는 보존하고 새 `workflow/schema1`에서 전체 검사와 실행을 다시 시작한다. canonical status/heartbeat를 함께 갱신하며 새 실패 뒤 자동 반복하지 않는다.

저자의 직접 조건화 최선 대조 요구는 ADDENDUM2 -> `b133_reference/compare133.py`로 고정한다. 원 검산·게시 이후 같은 예측·support로 GPfast-observed와 모든 단일 모델/운용 정책에 대한 paired 구간을 추가한다. 원 실행은 수정하지 않는다. 융합 후속 근거는 고정 scope 안에서 모든 단일 대조 대비 구간 상단이 영보다 작은지 확인하며 새 결과 docs/paper/b133_direct_reference.json/md, b133_reference_checks.json에 공개한다. 이 결과로도 배포를 자동 채택하지 않는다. 새 데이터 없는 미오염 TEST를 약속하지 않으며 hard switching의 상태 유지 비용을 포함한 단일 query10ms 검증도 별도 필요하다.
