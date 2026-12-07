# 필요한 출처만 열기

기본 결과와 계획은 이 폴더의 README/RESULTS/NEXT에 있다. 아래 경로는 수치·코드·문헌을 확인할 때만 연다. 모든 과거 배치를 먼저 읽을 필요는 없다.

| 확인할 내용 | 원천과 독립 감사 | 실행 코드·등록 |
|---|---|---|
| 무CES TCN·LSTM·부스팅 | `paper/evidence/b136_enhance.json`, `b136_checks.json` | `ces_prediction/experiments/b135_zero_ces/`, `b136_enhance/`, 해당 PREREGISTRATION |
| RTCAKENN식 적용판·CPU 단일 질의 지연 | `paper/evidence/b147_rtstyle.json`, `b147_checks.json` | `ces_prediction/experiments/b147_rtstyle/`, `PREREGISTRATION_B147.md` |
| EpICL | `paper/evidence/b144_epicl.json`, `b144_checks.json` | `ces_prediction/experiments/b144_epicl/`, `elice_epicl_import/`, 해당 등록·부록 |
| 자료 처리 | `paper/data/dataset_ledger.md`, `file_rules.md` | 원래 처리 계약 및 각 등록의 명시 CES 환경 |
| 현재 문헌 비교 | `paper/references/realtime_ion_comparison_20261206.md` | 원문 및 로컬 문헌 색인 |
| 논문 프레이밍·실패 분석 설계 | `paper/references/framing_review_20261207.md` | RTCAKENN 및 AI 논문 원문 확인, 독립 에이전트 검토; 새 과학 실행 없음 |
| 저자 HWP 문장 참고·반영 기록 | `paper/references/author_draft_reuse_20261207.md` | 원본은 수정·업로드하지 않고 현재 과제에 맞게 영문 문장 반영; 수치는 기존 감사 JSON에서만 생성 |
| 무CES 표적 보정·정보 제거 대조 B148 | 실행 후 `paper/evidence/b148_targeted.json`, `b148_checks.json`, `paper/b148_targeted.md` | `PREREGISTRATION_B148.md`, `b148_targeted/common148.py`, `run148.py`, `verify148.py` (실험 루트 아래); 기존 TCN 고정·서버 GPU 실행 |
| 장기 TCN/LSTM 경로 비교 B149 | 실행 후 `paper/evidence/b149_neural.json`, `b149_checks.json`, `paper/b149_neural.md` | `PREREGISTRATION_B149.md`, `b149_neural/common149.py`, `run149.py`, `verify149.py`; B148 검증 완료 후 Elice에서 실행 |
| TSMixer형 장기 학습 B150 | 실행 후 `paper/evidence/b150_mixer.json`, `b150_checks.json`, `paper/b150_mixer.md` | `PREREGISTRATION_B150.md`, `b150_mixer/common150.py`, `run150.py`, `verify150.py`; B149 검증 후 실행 |
| TCN＋α ZERO/ALL_CES 융합 B151 | 실행 후 `paper/evidence/b151_fusion.json`, `b151_checks.json`, `paper/b151_fusion.md` | `PREREGISTRATION_B151.md`, `b151_fusion/common151.py`, `run151.py`, `verify151.py`; B150 검증 후 실행 |
| TCN 조건부 불확도·Mirnov 분산 기여 B152 | 실행 후 `paper/evidence/b152_uncertainty.json`, `b152_checks.json`, `paper/b152_uncertainty.md` | `PREREGISTRATION_B152.md`, `b152_uncertainty/{common152,data152,run152,verify152,preflight152}.py`; B151 검증 후 실행, CPU 사전 점검 별도 |
| B152 짧은 로컬 GPU 분담 | 같은 B152 결과·감사, 별도 실행 장치 영수증 | `PREREGISTRATION_B152_A1_LOCAL.md`, `b152_dispatch/dispatch152.py`; V1 head 학습만 로컬, 나머지 설계·최종 평가는 Elice. 현재 사용자 지시로 장소 제한 변경 |
| 센서 이력·온도 되먹임·지연 대조 B153 | 실행 후 `paper/evidence/b153_sensor_feedback.json`, `b153_checks.json`, `paper/b153_sensor_feedback.md` | `PREREGISTRATION_B153.md`, `b153_sensor_feedback/{common153,run153,verify153}.py`, B152 원자료 도우미; B152 검증 후 실행 |
| NN-CES 원문 | `paper/references/nnces_source.md` 및 `.json` | 로컬 `data/literature/Lee2026NeuralNetworkbased.pdf` |
| 시나리오 그림 | 로컬 `data/current/figures/manifest.json`, `tcn_zero_overview.png`, `tcn_zero_detail.png` | `ces_prediction/experiments/b146_figures/plot.py` |

원천 경로와 해시는 `summary.json`에 생성한다. 현재 결과·감사는 `paper/evidence/`, 문헌 근거는 `paper/references/`, 자료 정의는 `paper/data/`에 실제로 이동했다. 현재 결과에 묶인 고정 코드·등록 경로는 유지했다. 비활성 코드·등록·이전 문서는 `archive/`로 옮겼고 바뀐 경로는 `archive/layout_manifest.json`에 있다. 과거 전체 실행은 기록된 정리 직전 커밋과 원자료로 재현한다.

이전 거대한 README·인수인계·연구 기록·이전 정리 문서는 [보관 색인](../archive/research_history/README.md)으로 이동했다. 현재 과제의 근거와 옛 과제를 혼합하지 않는다.

로컬 원자료·체크포인트·이전 data 경로는 [DATA.md](DATA.md)와 ignored `data/layout_manifest.json`에서 확인한다. Elice에서 수신한 결과·모델·예측 파일은 `data/current/elice_results_20261207/`에 별도 보관하며, 파일별 전송 검증은 그 안의 `verification.json`과 `manifest.json`을 따른다. 현재 논문 요약의 결과 수치는 수신 전후 동일하다.
