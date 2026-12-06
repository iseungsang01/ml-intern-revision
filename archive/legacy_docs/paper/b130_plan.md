# B130: 활동도 시간 워핑 GP의 작은 통제 실험

목표는 '고유 알고리즘' 명명이나 게재 확률 추정이 아니라, 고속 진단으로 과거 CES의 영향력을 줄이는 것이 실제 오차에 도움이 되는지 분리해서 확인하는 것이다. 저자가 승인한 방향 수정·중단·이어가기의 후속이다. B125는 정지, B128은 등록 후 미실행을 유지한다. B129 CPU 해부와 독립 검산이 통과해야 이 배치를 실행한다. 네 검증 설계를 동등하게 보고한다. TEST 예측·채점과 GPU 학습은 없다.

전체 모집단의 실제 입력은 10 ms 스냅샷이다. TRAIN에서만 표준화한 BES/ECEI 수준의 연속 행 차이를 활동도의 대리 지표로 삼는다. 실제 ELM·노출 버스트·수송 시간으로 해석하지 않는다. 활동도 강도는 하나로 고정하고 사후 탐색하지 않는다. 기존 GP의 최근 허용 관측과 행별 길이척도·잡음 선택을 보존한다. 원래 시간, TRAIN에서 총 증가량이 같은 상수 배율 시간, 활동도 의존 시간의 세 가지를 비교한다. 각 시간에서 기존 국소 평균과 마지막 CES 값을 사전 평균으로 쓰는 두 가지를 모두 계산한다. 보정 트리를 다시 학습하지 않고 저장 TX와 같은 행에서 비교한다.

실행 전 소스 검토에서 기존 common73 import가 CUDA 가시성 환경변수를 덮어쓰는 부수 효과를 확인했다. B130은 그 모듈을 import하는 대신 AST로 동결 NB/NE 상수만 읽도록 수정·커밋한 뒤 실행한다. 지표·채널 수·판정은 등록과 같고, GPU는 계속 숨긴다. 이 수정 전에는 B130 자료 정규화·예측·채점을 실행하지 않았다.

등록 `ces_prediction/experiments/PREREGISTRATION_B130.md`의 정확한 지표·상수·구간·진행 조건이 우선한다. 양의 결과라도 같은 활동도 요약을 제공한 트리 대조는 별도 후속으로 남고, 그 전에는 커널 자체의 추가 기여라고 주장하지 않는다. 음의 결과는 이 고정 지표·강도·원 모수에서의 결과이며 모든 비정상 GP가 안 된다는 뜻이 아니다.

## 실행 전과 실행 순서

1. 로컬·fetch한 원격의 실제 등록 파일로 번호 충돌을 확인한다. 이 등록·새 코드·본 계획·세 배선 파일을 이름 지정하여 커밋·push한다. README의 별도 미커밋 종합문서 행은 삭제하거나 섞어 커밋하지 않는다. B129 때와 같이 HEAD에 후보 배선만 적용한 index와 현재 작업 파일을 분리한다. 영수증은 `data/.b130_operator/`에 보존한다.
2. 새 파일 세 개의 문법 검사와 기존 전체 시험·기록 검사를 통과한다. 그 자체로 자료 정규화나 과학 계산을 시작하지 않는다.
3. B129의 독립 검산 PASS와 현재 코드·데이터 hash를 확인한 뒤, CES_*를 모두 비우고 아래 변수만 핀한다. 숨긴 CPU 감독 프로세스에서 `run130.py`를 한 번 실행한다. 한 번이라도 실패하면 자동 재시도·추가 실험 없이 중단한다.
4. producer 종료 코드가 영일 때만 같은 환경에서 `verify130.py`를 실행한다. 독립 경로로 실제 TRAIN 정규화와 prefix·전체 VAL 예측을 재계산한다. bootstrap 구간은 독립 재계산 범위가 아니라는 점을 보고서에 표시한다.
5. 생성된 결과 JSON, 보고서, 검산 기록을 확인하고 완료 배선·결과를 이름 지정 커밋·push한다. 원고 수치는 자동으로 바꾸지 않는다. 후속 학습은 자동 실행하지 않는다.

```powershell
Get-ChildItem Env: | Where-Object { $_.Name -like 'CES_*' } | ForEach-Object { Remove-Item -Path ('Env:' + $_.Name) }
$env:CES_B130_SCOPE = 'F_VAL_FIXED_ACTIVITY_CLOCK'
$env:CES_DROP_STUCK_TARGETS = '1'
$env:CES_TI_SPIKE_CUT_EV = '3000'
$env:CES_PER_SHOT_NORM = '0'
$env:CUDA_VISIBLE_DEVICES = '-1'
py ces_prediction/experiments/b130_activity_clock/run130.py
if ($LASTEXITCODE -ne 0) { throw 'B130 producer failed; stop without retry' }
py ces_prediction/experiments/b130_activity_clock/verify130.py
if ($LASTEXITCODE -ne 0) { throw 'B130 independent replay failed; stop' }
```

## 입출력과 진행 확인

첫 producer는 완료했으나 독립 verifier가 첫 설계의 전체 규칙 확인 뒤 다음 설계에서 변수명 충돌로 멈췄다. 채널 수 nb를 이웃 행 배열 nb가 덮어쓴 구현 오류이며, 수치 불일치가 검출된 것은 아니다. `PREREGISTRATION_B130_ADDENDUM1.md` 등록 후 `b130_check_fix/verify_fix130.py`의 별도 검산만 실행한다. 원래 세 과학 코드·등록·producer 결과·예측·구간은 바꾸거나 다시 실행하지 않는다. 원 실패 로그는 보존하고 교정 시도는 별도 기록한다. producer JSON의 PENDING 필드는 그대로 보존되며, 통과 여부는 그 파일 해시에 결합한 별도 `b130_checks.md`와 `data/.b130/independent_audit.json`에서 확인한다.

실행 코드 `b130_activity_clock/model130.py` → `run130.py` → `verify130.py`. 입력은 기존 그리드·행, 내부 TRAIN/VAL manifest, B129 가중치 캐시·검산, B105 저장 VAL 예측이다. 출력은 `data/.b130/`의 정규화·clock·예측·진행, `docs/paper/b130_activity_clock.json`, 생성 보고서 `b130_activity_clock.md`, 검산 `b130_checks.md`다. 새 데이터나 모의 관측은 만들지 않는다. 실행 시간이 알려진 것처럼 약속하지 않으며, 진행은 `data/.b130/progress.json` 및 `data/.b130_operator/status.json`에서 확인한다.
