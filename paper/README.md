# 현재 논문 작업

**현재 방전의 CES를 처음부터 입력하지 않고, 빠른 센서로 KSTAR 가장자리 측정선의 이온 온도 Ti를 인과적으로 추정한다.** 본문은 Ti와 핵심 대조·검증에 집중한다. 회전은 같은 조건의 결과가 있으면 보충, 없으면 향후 과제로 둔다.

기본적으로 아래 세 문서만 읽는다. 과거 배치 목록·재개 로그·옛 원고는 자동으로 읽지 않는다.

| 읽는 순서 | 파일 | 내용 |
|---|---|---|
| 영문 원고 | [manuscript.md](manuscript.md) | PPCF 구조의 현재 연구 초안. 수치는 자동 생성 |
| 결과 확인 | [RESULTS.md](RESULTS.md) | 완료된 정확도·구간·처리 시간, 예시 그림 |
| 개선 실험 | [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) | V3 원인 분석 → 표적 수정 → 같은 조건의 재검증 |
| 다음 작업 | [NEXT.md](NEXT.md) | 논문 완성에 필요한 최소 확인 |
| 방법 작성 시 | [METHODS.md](METHODS.md) | 입력·표적·모델·검증·서술 계약 |
| 데이터 위치 확인 시 | [DATA.md](DATA.md) | 실제 로컬 폴더 구조와 옛 경로 호환 실행 |

출처나 재현을 확인할 때만 [SOURCES.md](SOURCES.md)를 열고 필요한 파일 한두 개를 따라간다. 결과 문서는 `py paper/build_results.py`로 검증된 집계 JSON에서 생성한다.

영문 원고는 `py paper/build_manuscript.py`로 생성한다. `manuscript.template.md`가 문장·구조 원본이며, 생성된 `manuscript.md`와 `manuscript_provenance.json`은 감사된 보고서의 수치·해시를 따른다. 생성기는 새 학습·추론·채점·재표집을 하지 않는다. 저자 HWP의 진단 설명을 참고한 문장과 완료된 표적 보정 결과를 반영했으며, [반영 기록](references/author_draft_reuse_20261207.md)을 남겼다. 로컬 그림은 ignored data를 참조하며 원자료 관측을 Git에 복사하지 않는다. 저자·소속·연구비 등 투고 메타데이터는 확인 후 추가한다.

후속 B148은 `ces_prediction/experiments/PREREGISTRATION_B148.md`와 `b148_targeted/{common148,run148,verify148}.py`를 따른다. 기존 TCN을 고정한 출력 보정·느린 센서 상태·군집 균형 보정 및 같은 ridge 계열의 시간/센서 제거 대조다. 실행 후의 집계·독립 감사·생성 결과 경로는 [SOURCES.md](SOURCES.md)에 등록했다. 실행 상태와 완료된 논문 결과를 혼동하지 않는다.

장기 학습 B149는 `PREREGISTRATION_B149.md`와 `b149_neural/{common149,run149,verify149}.py`를 따른다(실험 루트 아래). TCN 일반·균형·현재 센서 보조·느린 센서 보조와 LSTM 상태 유지 일반·균형 경로를 네 설계에서 학습하고, 미리 정한 학습 경과 체크포인트를 모두 보고한다. B148 검증 실패 시 대기 큐도 중단한다.

추가 B150은 `PREREGISTRATION_B150.md`, `b150_mixer/{common150,run150,verify150}.py`의 TSMixer형 학습이며, B151은 `PREREGISTRATION_B151.md`, `b151_fusion/{common151,run151,verify151}.py`의 TCN＋α 규칙/신경망 융합이다(실험 루트 아래). B149→B150→B151 순서로 서버에서 독립 대기·검증하며, all-CES는 현재 정답을 제외한 과거 CES 가용 조건이다. 집계 결과와 감사의 예정 경로는 SOURCES에 있다.

추가 B152는 `PREREGISTRATION_B152.md`, `b152_uncertainty/{common152,data152,run152,verify152,preflight152}.py`의 평균 고정 불확도·Mirnov 비교와 조건부 readout 앙상블이다. B153은 `PREREGISTRATION_B153.md`, `b153_sensor_feedback/{common153,run153,verify153}.py`의 센서 이력/온도 되먹임/BES/ECEI/Mirnov/스냅샷·입력 지연 대조다(실험 루트 아래). 모두 현재 방전 CES를 입력하지 않으며, B151→B152→B153 검증 순서를 따른다. 배포 사실과 최신 상태는 NEXT 및 서버에서 확인한다.

## 본문에 남길 내용

- 문제: CES가 현재 방전에서 입력되지 않는 조건의 Ti 추정.
- 방법 및 대조: TCN, fast-only 부스팅, RTCAKENN식 센서 결합 적용판. LSTM·EpICL은 압축 비교로 모두 보고한다.
- 결과: 네 검증 설계, 군집 구간, 연속 운용의 시간별 오차와 방전별 분포.
- 실행 가능성: 측정된 단일 질의 지연과 전체 실시간 파이프라인의 남은 검증을 구분한다.
- 한계: 실제 결측 위치의 정답 부재, CES 보고값의 산포, 실패 구간, 내부 검증 자료 재사용.

새 알고리즘이나 새 물리 법칙을 전제하지 않는다. 보유 센서·시간 정보가 이 측정선의 추정에 제공하는 정량적 기여를 결과가 허용하는 범위에서 설명한다.

## 원고 상태

`manuscript.md`는 저자가 선택한 무CES Ti 시나리오 중심의 영문 Markdown 초안이다. 완료·감사된 B148의 backbone 고정 보정 결과는 방법·결과에 반영했고, 서버의 후속 장기 학습·불확도·되먹임 실험은 대기/실행과 완료 결과를 구분한다. 기존 `archive/legacy_docs/paper/ppcf/`의 LaTeX/PDF는 과거 CES 이력 기반 과제가 포함된 보관 초안이다.

과거 문서가 필요할 때만 [보관 색인](../archive/research_history/README.md)을 연다. 과거 문서의 RUNNING/QUEUED 표시는 현재 실행 지시나 상태가 아니다.
