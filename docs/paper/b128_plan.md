# B128 학습 설계: TRAIN/VAL 진단과 GP 잔차 LSTM

등록: `ces_prediction/experiments/PREREGISTRATION_B128.md` (2026-11-30). 이 문서는 저자용 요약이고, 규칙이 다르면 등록 문서가 우선한다. TEST는 만들지도 채점하지도 않는다. 외부 API 호출은 없다.

## (a) 진단: 무엇을 재는가

B117 direct LSTM과 B119 anchor LSTM의 TRAIN/VAL 곡선은 함께 평평해졌다. 그런데 기록된 TRAIN 값은 학습 중 가중치가 바뀌는 동안의 online 평균이고(한 segment에 규칙 하나, F 행 전부), VAL 값은 가중치를 고정한 일곱 규칙 동일가중 평균(B112 common support)이다. 두 값은 같은 것을 재지 않는다. GP+fast(TX) 트리는 TRAIN 오차를 잰 적이 없다.

그래서 (a)는 가중치를 고정한 채 네 방법을 같은 행(B112 common TRAIN/VAL support, 일곱 규칙)에서 채점한다.

- B117 direct LSTM, B119 anchor LSTM: V1_r2_k0만 (나머지 세 설계는 checkpoint가 없어 NOT RUN)
- GP+fast(TX) 전문 트리, 인과 GP 단독: 네 설계 모두

CPU만 쓰고(`CUDA_VISIBLE_DEVICES=-1`, 2 threads) 학습은 하지 않는다. 먼저 저장된 VAL 결과가 재현되는지 확인하고(B117·B119는 저장된 VAL 예측이 읽히면 atol 0.05 eV / rtol 1e-4, 규칙별 MSE와 일곱 규칙 평균은 기록값과 rtol 1e-4; TX는 저장 예측과 1e-9 eV), 하나라도 어긋나면 멈추고 (b)도 돌지 않는다. 저장값은 CUDA에서, 재현은 CPU에서 나오므로 float32 차이를 허용하는 폭이다. 실제 최대 차이는 기록한다. 사후 탐색이며, 트리와 LSTM의 TRAIN 점수는 그 행으로 학습했으므로 in-sample이다. 결과는 `docs/paper/b128_diagnostic.json/md`.

## (b) 학습: GP 잔차 LSTM

B116의 같은 LSTM core(35입력, LSTM64, readout)를 seed 1701로 만들고 readout 마지막 Linear를 0으로 둔다. 출력은 `인과 GP(정규화) + LSTM 잔차`이므로, 초기 모델은 인과 GP를 그대로 낸다. GP는 TX가 쓰는 것과 같은 행별·규칙별 인과 GP다. GP는 출력에만 더하고 입력에는 넣지 않는다. GP 배열은 CES가 있는 D1 행에만 있어서, 입력에 넣으면 그 행에 표적이 있는지가 새어 들어가기 때문이다.

왜 이것인가(검증되지 않은 가설):

- H1 표본이 작다: 과적합인지 과소적합인지는 (a)가 잰다.
- H2 CES 간격이 불규칙하다: GP는 간격을 구조적으로 다룬다.
- H3 행마다 length scale·잡음이 다르다: 인과 GP는 행마다 보이는 과거 값으로 hyperparameter를 맞춘다.
- H4 트리는 잔차만 배운다: 신경망도 잔차만 배우게 한다.

네 설계(V1_r2_k0, V2_s1_k0, V3_q3, V4a)에 fit 하나씩, 모두 RUN이며 어느 것도 primary가 아니다. 최적화·종료 규칙은 B117/B119와 같다(최소 50 epoch, lr<=1e-5로 10 epoch 연속, 20 epoch 동안 0.1 % 넘는 개선 없음; 안전 상한 200 epoch 또는 fit당 6시간).

## 분기 규칙 (쉽게)

(a)에서 B117 direct LSTM의 `G = TRAIN 평균 MSE / VAL 평균 MSE`를 구한다.

- G가 0.80 이하이면 TRAIN을 VAL보다 훨씬 잘 맞춘 것이므로 `regularized`: dropout 0.2, weight decay 1e-3.
- 그 밖이면 `base`: dropout 없음, weight decay 1e-4 (B117/B119와 같음).

이 숫자 하나만 (a)의 결과에 따라 바뀐다. 다른 열린 선택이 생기면 판독 전에 `PREREGISTRATION_B128_ADDENDUM1.md`에 적어 커밋한다(초안을 쓰는 방법은 아래 Run commands 앞 문단).

## 비교와 판정

R1 GP 잔차 LSTM 대 GP+fast(설계마다), R2 대 인과 GP 단독(설계마다), R3 대 B117/B119(V1만), M 수렴 여부(fit마다). 일곱 규칙 동일가중 VAL MSE의 상대 변화, 20,000회 shot-cluster bootstrap 95 % 구간, 0을 배제하는지로 보고한다. 어떤 규칙에 행이 하나도 안 뽑힌 bootstrap draw는 B116/B118처럼 버리고 다시 뽑으며, 버린 횟수를 함께 보고한다(2,000,000회를 넘게 뽑으면 감사가 멈춘다). VAL로 checkpoint를 골랐으므로 탐색적 비교다.

논문 문장은 R1에서 낮은 오차가 확립된 설계 수로 정한다: 네 설계 모두, 한~세 설계(어느 설계에서 확립됐고 어디서 안 됐는지와 설계별 수치), 하나도 없음. 문장 안의 설계 이름에는 M 라벨을 붙인다: 6시간/200 epoch 상한에 걸려 수렴하지 않은 설계는 `V2_s1_k0 (not converged)`처럼 쓰고, "하나도 없음" 문장에서는 "four designs" 뒤에 `(not converged: ...)`로 적는다. R2, R3, M은 표의 행으로만 쓴다.

## 진행 상황 보는 법

- `data/.b128/progress.json`: 가장 최근 상태 한 개(원자적으로 덮어씀)
- `data/.b128/events.jsonl`: 모든 진행 기록(한 줄에 JSON 하나)
- `docs/paper/b128_status.md`: queue가 poll마다 새로 쓰는 요약
- `data/.b128/workflow/status.json`: queue 상태(`waiting_for_gpu`, `running`, `yielded_to_B125` 등)
- 콘솔: 30초마다, 그리고 item/epoch이 끝날 때마다 ASCII 한 줄. 예:
  `B128 phase=diagnostic_item method=GP_fast_TX unit=V2_s1_k0 split=val rule=D50 items=37/144 rows_scored=... elapsed_s=... eta_s=...`
  학습 중에는 `unit`, `fit=k/4`, `epoch`, `batch=b/nb`, `rows=done/total`, `running_train_mse_eV2`, `epoch_eta_s`(이번 epoch 남은 시간), `fit_elapsed_s`, `overall_elapsed_s`, `mean_epoch_s`, `eta_min_epochs_s`(50 epoch까지), `eta_cap_s`(200 epoch과 6시간 중 먼저 오는 상한까지), `val_mse_eV2`, `best_val_mse`, `best_epoch`, `lr`, `low_lr_streak`, `epochs_since_significant`가 붙는다. 학습 중 한 줄은 20초마다, epoch 끝마다 한 줄이 더 나온다.

## GPU와 B125

B125 resume가 GPU를 쓰는 동안 B128은 기다린다(최대 72시간). B128은 다른 프로세스를 멈추지 않는다. 기다리는 중에 B125 상태 파일이 `waiting_for_gpu`를 보이면(최근 300초 안에 갱신된 파일만; 멈춘 B125가 남긴 오래된 파일 때문에 영원히 양보하지 않도록) 서로 막히지 않도록 B128이 `yielded_to_B125`로 끝나며, 나중에 저자가 다시 실행한다. GPU 전체 상한은 idle gate를 통과한 시점부터 30시간(fit 예산도 그 끝에서 잘린다), 그 뒤 CPU 감사 4시간.

## Run commands

Python과 GitHub가 에이전트 sandbox에서 막혀 있어서 아래 명령은 저자가 sandbox 밖 PowerShell에서 순서대로 붙여 넣는다. 각 블록은 `powershell -NoProfile -Command { ... }`로 감싸서 환경 변수가 남지 않는다. 앞 블록이 실패하면 다음 블록으로 넘어가지 않는다.

1번과 2번은 지금 돌고 있는 B125 resume이 publication 단계에 이르기 전에 실행한다. B125 publication은 `README.md`, `HANDOVER.md`, `ces_prediction/experiments/README.md`의 작업 트리 내용 전체를 커밋하고 `py -m pytest -q`를 전체 트리에 돌린다. B128 등록 커밋보다 먼저 오면 B128 PREPARED 문단과 아직 git에 없는 파일을 가리키는 배선 행이 B125 커밋에 들어가고, 한 번도 실행되지 않은 `tests/test_b128_helpers.py`가 B125 검사에 포함된다. 1번이 실패하면 B125 publication도 같은 이유로 실패할 수 있으므로 먼저 고친다.

B128이 도는 동안(진단부터 publication까지) 등록문, addendum, 이 계획, B128 `.py`를 커밋하지 않은 상태로 고쳐 두지 않는다. 단계마다 이 파일들이 커밋된 blob과 같은지 확인하기 때문이다. `PREREGISTRATION_B128_ADDENDUM1.md`나 이 계획을 고쳐 **커밋**하는 것은 괜찮다: 단계 사이에는 `.py` hash만 비교한다. addendum은 감사가 시작되기 전, 즉 fit이 도는 동안 커밋하고 푸시한다. 커밋되지 않은 새 파일도 검사에 걸린다: `ces_prediction/experiments/`에 `PREREGISTRATION_B128*.md` 이름으로 저장만 해 두면 다음 단계 검사(fit 끝의 검사 포함)가 멈추고, 그 fit은 다시 돌릴 수 없다. 그래서 addendum 초안은 `ces_prediction/experiments/` 밖에서 다른 이름으로 쓰고, 다 쓴 뒤 `ces_prediction/experiments/PREREGISTRATION_B128_ADDENDUM1.md`로 복사하자마자 같은 명령 줄에서 커밋한다. 초안은 BOM 없는 UTF-8, 줄 끝은 LF만 쓴다. 이 checkout은 `core.autocrlf=true`라서 CRLF 초안은 HEAD에 LF로 들어가고 작업 트리에는 CRLF로 남는다. 그러면 다음 단계 검사(fit 끝의 검사 포함)가 바이트 차이로 멈춘다. 메모장 새 파일이나 PowerShell 5의 `Set-Content`/`Out-File`은 CRLF나 BOM을 쓰므로 그대로 쓰지 않는다. 아래 블록은 CR 바이트(13)가 있거나 BOM으로 시작하는 초안을 복사 전에 거부한다. B128이 도는 동안 이 계획을 고쳐 커밋할 때도 같은 조건을 지킨다. 예:

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; $p = 'C:\Users\lss\Documents\b128_addendum1_draft.md'; $b = [IO.File]::ReadAllBytes($p); if ($b -contains 13) { throw 'CR byte in draft: save with LF line endings' }; if ($b.Length -ge 2 -and (($b[0] -eq 239 -and $b[1] -eq 187) -or ($b[0] -eq 255 -and $b[1] -eq 254) -or ($b[0] -eq 254 -and $b[1] -eq 255))) { throw 'BOM in draft: save as UTF-8 without BOM' }; Copy-Item $p 'ces_prediction/experiments/PREREGISTRATION_B128_ADDENDUM1.md'; git add -- ces_prediction/experiments/PREREGISTRATION_B128_ADDENDUM1.md; git commit -m 'Register B128 addendum 1 before the readout' -- ces_prediction/experiments/PREREGISTRATION_B128_ADDENDUM1.md; git push origin HEAD }
```

1. 검사 (테스트와 기록 수치):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; py -m pytest -q; py ces_prediction/check_records.py }
```

2. 등록 커밋 (어떤 B128 실행보다 먼저; 등록문, B128 코드 전부, 테스트, 이 계획, 배선 문서를 한 커밋에). `ces_prediction/experiments/README.md`에는 아직 커밋되지 않은 B126 COMPLETE 줄(FEAT-001)도 함께 들어 있어 같은 커밋에 포함된다. 먼저 스테이징하고 목록을 확인한다:

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; git add -- ces_prediction/experiments/PREREGISTRATION_B128.md ces_prediction/experiments/b128_gp_residual/common128.py ces_prediction/experiments/b128_gp_residual/data128.py ces_prediction/experiments/b128_gp_residual/diagnose128.py ces_prediction/experiments/b128_gp_residual/models128.py ces_prediction/experiments/b128_gp_residual/train128.py ces_prediction/experiments/b128_gp_residual/queue128.py ces_prediction/experiments/b128_gp_residual/audit128.py tests/test_b128_helpers.py docs/paper/b128_plan.md README.md HANDOVER.md ces_prediction/experiments/README.md; git diff --cached --name-status }
```

목록이 위 13개 파일과 같으면(다른 파일, 특히 `b124_stable_observer/*.py`, `docs/paper/b125_status.md`, `docs/paper/icml/`, `docs/paper/*.html`이 없으면) 커밋하고 푸시한다:

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; git commit -m 'Register B128 diagnostic and GP-anchored residual LSTM before any run' -m 'Also carries the pending B126 COMPLETE status line of ces_prediction/experiments/README.md.'; git show --stat HEAD; git push origin HEAD }
```

3. 진단 (part a, CPU, 앞에서 실행되며 진행 줄이 콘솔에 나온다; GPU를 쓰지 않으므로 B125 실행 중에도 돌릴 수 있다):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; py ces_prediction/experiments/b128_gp_residual/queue128.py --diagnose }
```

끝나면 `docs/paper/b128_diagnostic.md`에서 G_direct와 분기(`regularized` 또는 `base`)를 볼 수 있다. 실패하면 `diagnostic.json`이 없고 학습은 시작되지 않는다(로그 `data/.b128/workflow/diagnostic_*.stderr.log`).

3b. 진단 결과 커밋 (분기를 정하는 입력이므로 GPU queue 전에 git에 남긴다; chain이 실패하거나 양보해도 hash로 묶인 분기 입력이 추적된다):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; git add -- docs/paper/b128_diagnostic.json docs/paper/b128_diagnostic.md; git diff --cached --name-status; git commit --only -m 'Record B128 TRAIN/VAL diagnostic and branch before GPU training' -- docs/paper/b128_diagnostic.json docs/paper/b128_diagnostic.md; git push origin HEAD }
```

4. 학습 queue (숨은 창, 백그라운드; B125가 GPU를 쓰는 동안은 기다린다):

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Start-Process -FilePath 'py' -ArgumentList 'ces_prediction/experiments/b128_gp_residual/queue128.py' -WorkingDirectory 'C:\Users\lss\Documents\GitHub\ml-intern-revision' -WindowStyle Hidden }
```

5. 진행 보기:

```powershell
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Get-Content data/.b128/progress.json; Get-Content docs/paper/b128_status.md }
powershell -NoProfile -Command { Set-Location 'C:\Users\lss\Documents\GitHub\ml-intern-revision'; Get-Content data/.b128/events.jsonl -Tail 5 -Wait }
```

6. B125와 겹칠 때 주의:

- B128 queue가 **기다리는 동안** B125 resume을 새로 띄우면, B125가 `waiting_for_gpu`를 쓰는 즉시(30초 안) B128이 `yielded_to_B125`로 물러난다. B125가 끝난 뒤 4번을 다시 실행한다.
- B128이 **GPU에서 학습하는 동안** B125 resume을 띄우면, B125의 idle gate(`b125_untried/queue125.py`)는 시작 시 한 번만 최대 2시간 기다린 뒤 실패한다. B125 resume은 B128보다 먼저 띄우거나 B128이 끝난 뒤에 띄운다. 학습 중에는 띄우지 않는다.
- 지금 GPU에서 돌고 있는 B125 chain은 B128이 기다리기만 하므로 영향을 받지 않는다.
- B128 queue는 다시 시작하지 않는다: `data/.b128/workflow/started.json`이 생긴 뒤(=GPU chain 시작 뒤)에는 재실행을 거부한다. 양보로 끝난 경우에는 `started.json`이 없으므로 다시 실행할 수 있다.
- 4번을 두 번 실행해도 둘째는 바로 끝난다: queue는 idle gate 전에 `data/.b128/workflow/queue.lock`을 잡고, 그 lock을 가진 `queue128.py` 프로세스가 살아 있으면 새 실행은 종료한다. 프로세스가 사라진 lock은 다음 실행이 교체한다.
