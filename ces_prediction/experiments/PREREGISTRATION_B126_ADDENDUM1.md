# B126 ADDENDUM1 — readout 운영 선택 고정 (2026-11-30, 채점 실행 전)

**지위.** `PREREGISTRATION_B126.md`(등록 커밋 `4037b39`)는 수정하지 않는다. 이 문서는 그
§8에 따라 **어떤 채점 실행과 readout보다 먼저** 커밋한다. 여기 적는 것은 결과를 읽는 방식과
운영 절차의 고정이며, 등록 §1의 서술, §4의 판정 규칙, §7의 데이터 처리·격자·bootstrap 설정은
**하나도 바뀌지 않는다**. 이 문서도 커밋 후 편집하지 않는다.

## 1. md는 json에서 기계적으로 생성한다

- 수치의 출처는 `run126.py`가 쓰는 `docs/paper/b126_kernel.json` 하나다.
- `run126.py`는 실행 끝에 같은 json으로부터 `docs/paper/b126_kernel.md`(arm별 RMSE 표와 세 쌍별
  대비 표)를 쓴다.
- `ces_prediction/experiments/b126_kernel/report126.py`는 json만 읽어(재채점·재bootstrap 없음)
  같은 표를 `run126._render_md`로 그대로 다시 만들고, 아래 §2의 판정 절을 덧붙여
  `docs/paper/b126_kernel.md`를 덮어쓴다. 최종 md는 report126.py의 출력이다.
- json이 없거나, `batch != "B126"`이거나, matern32 정합 검사(`ok`)가 참이 아니거나, 필요한 타깃·
  arm·대비 키가 없으면 report126.py는 md를 쓰지 않고 실패한다.
- md의 모든 숫자는 json 값을 포맷한 것이다. 손으로 입력하는 숫자는 없다.

## 2. 판정 읽기 (등록 §4·§6의 기계적 적용)

- 대비 하나의 읽기: 95% 구간 하한 > 0이면 variant의 오차가 더 낮음, 상한 < 0이면 matern32의
  오차가 더 낮음, 그 밖에는 "구간이 0을 포함". 구간 끝값이 NaN이면 0을 배제하지 않은 것으로 읽는다.
- **S1(CES_TI)·S2(CES_VT) 상태.** 타깃별 두 vs-3/2 대비(`matern52_vs_matern32`,
  `matern32_plus_matern52_vs_matern32`)를 센다. 둘 다 0을 배제하면 SUPPORTED, 하나만 배제하면
  PARTIAL, 둘 다 포함하면 NOT SUPPORTED. 0 배제는 방향과 무관하게 센다(등록 §1의 서술은 0
  배제이고, 기대 방향은 따로 적혀 있다). 방향은 대비마다 함께 보고한다.
- **§6 분기.** 네 vs-3/2 대비(두 타깃 x 두 variant) 중 하나라도 0을 배제하면 양성 문장, 모두
  포함하면 음성 문장을 쓴다. 음성 문장의 "최대 |점추정|"은 이 네 대비의 |skill_point| 최댓값이다.
- `matern32_plus_matern52_vs_matern52` 대비는 표에 보고하지만 S1·S2 상태와 §6 분기를 정하지
  않는다(등록 §4: 어떤 arm이 3/2와 다르다는 보고는 3/2 대비 구간으로만 한다).
- 문구는 점추정, 95% 구간, 0 배제 여부만 쓴다.

## 3. 실행 환경 고정

- 실행 전에 등록 §7.1 표의 `CES_*` 값을 세션 환경변수로 **명시적으로 설정**한다. 러너 기본값이
  표와 같더라도 기본값에 기대지 않는다. 러너는 해석된 값을 json의 `env`에 기록한다.
- 이 readout은 `CES_SPLIT_TAG=val`(등록 §7.3의 선택-VAL 폴백) 1회다. TEST는 이 readout에서
  만들지도 채점하지도 않으며, 저자가 따로 승인할 때만 등록 §7.3에 따라 1회 채점한다.
- CPU 전용. GPU를 쓰는 다른 작업(B125)은 건드리지 않는다.
- 커밋 대상은 `docs/paper/b126_kernel.json`과 `docs/paper/b126_kernel.md`다.
  `data/.b126/kernel_errors_val.npz`는 커밋하지 않는다(`data/`는 git 제외).

## 4. 검증 보조

- `tests/test_b126_kernels.py`는 실제 자료 없이 수식만 확인한다: Matern 5/2 닫힌 꼴 값, 합 커널
  그람 행렬의 대칭·PSD(등록 격자 전체), 합 격자가 등록 §7.2와 같고 144점인지, matern32 arm이
  `predict_gp_causal`과 같은 값을 내는지, 과거 관측이 없을 때 NaN·하나일 때 persistence인지,
  미래 점이 예측을 바꾸지 않는지, report126.py의 판정 읽기와 실패 경로.
- 이 테스트는 등록된 계산(`kernels126.py`, `run126.py`)을 바꾸지 않는다.
