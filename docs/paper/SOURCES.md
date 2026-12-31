# 필요한 출처만 열기

기본 결과와 계획은 이 폴더의 README/RESULTS/NEXT에 있다. 아래 경로는 수치·코드·문헌을 확인할 때만 연다. 모든 과거 배치를 먼저 읽을 필요는 없다.

| 확인할 내용 | 원천과 독립 감사 | 실행 코드·등록 |
|---|---|---|
| 고속 BES와 사후 CES 보간의 공통 프레임 비교 | `data/maintenance/b192_matched_interpolation/report.json` (로컬 집계) | [B192 등록](../../ces_prediction/experiments/PREREGISTRATION_B192.md), [저장 예측 집계](../../ces_prediction/experiments/b192_matched_interpolation.py) |
| 고속 BES와 주기적 CES 갱신을 결합한 128점 이력 | `data/maintenance/b193_bes_history/recovery_a1/report.json` (로컬 탐색) | [B193 등록](../../ces_prediction/experiments/PREREGISTRATION_B193.md), [A1](../../ces_prediction/experiments/PREREGISTRATION_B193_A1.md), [GPU 재생](../../ces_prediction/experiments/b193_bes_history.py) |
| 원래 10 ms CES 가용성을 사용하는 128점 이력 | `data/maintenance/b194_native_ces_feedback/report.json` (로컬 탐색) | [B194 등록](../../ces_prediction/experiments/PREREGISTRATION_B194.md), [GPU 재생](../../ces_prediction/experiments/b194_native_ces_feedback.py) |
| 10 ms 갱신 모델과 선형 보간의 공통 프레임 | `data/maintenance/b194_native_ces_feedback/matched_b192.json` (로컬 집계) | [B194 A1](../../ces_prediction/experiments/PREREGISTRATION_B194_A1.md), [저장 예측 집계](../../ces_prediction/experiments/b194_a1_matched_readout.py) |
| 학위논문 온도 오차 중앙값 집계 | `data/maintenance/b195_thesis_percentage/report.json` (로컬 집계) | [B195 등록](../../ces_prediction/experiments/PREREGISTRATION_B195.md), [수치 생성기](thesis_percentage_results.py) |
| 최신 시간순 후속 근거 | [검증 집계와 원천 해시](evidence/extended_chronological.json) | [원고 수치 생성기](extended_results.py). NBI·Mirnov 대조, 온도 변화, 프레임별 오차 위험, 예측 구간 및 GPU 지연 |
| 전체 프레임 Ti 오차·변화량·큰 오차 개선 | `PREREGISTRATION_B169_LOSS.md`, `b169_loss/run169.py` | 기존 TCN 구조의 학습 손실만 바꿔 같은 평가 행과 동일 학습 예산으로 비교 |
| 추론 시점의 Ti 신뢰도 판별 | `PREREGISTRATION_B168_TRUST.md`, `b168_trust/read168.py` | 보정 방전으로 정한 신뢰도 기준을 같은 독립 평가 구간에 적용해 사용률·오차·큰 오차율을 평가 |
| FAIR MAST Zarr 수치 검증 복구 | `PREREGISTRATION_B167_A1_READER.md`, `b167_mast/preflight167_a1.py` | 설치 실패 로그를 보존하고 공개 Zarr v3 수치 블록을 표준 Zstandard로 읽음 |
| KSTAR 시간 순서와 ECEI 입력 대조 | `PREREGISTRATION_B166_ORDER_ECEI.md`, `b166_order_ecei/run166.py` | 같은 TCN에서 과거 순서 교란·평균 대치, ECEI 평활화·현재값·지연 대조 |
| FAIR MAST 입력·표적 사전 검사 | `PREREGISTRATION_B167_MAST_PREFLIGHT.md`, `b167_mast/preflight167.py` | 실제 BES와 CXRS Ti의 유한 시간 중첩·좌표·채널 구조 확인 후 학습 적합성 판정 |
| 방전 내 Ti 변화 방향과 크기 | `PREREGISTRATION_B165_CHANGE.md`, `b165_change/read165.py` | 동결된 B155/B156 예측의 같은 CES 측정 쌍에서 채점. 결과 `data/maintenance/b165_change/change_results.json` |
| 이웃 기반 예측 구간 단일 프레임 지연 | `PREREGISTRATION_B164_LATENCY.md`, `b164_latency/bench164.py` | 기존 TCN 3개와 정확한 TRAIN 이웃 검색을 CPU/GPU에서 동기화하여 측정 |
| TCN 조건별 불확도 우선 실행 | `PREREGISTRATION_B163_A2_TCN_FIRST.md`, `b163_intervals/run163_tcn_first.py` | 고정 BES-only TCN, 공통 보정·평가 방전, 동일 예측기의 조건별 폭·포함률 대응 비교 |
| 동일 조건 RTCAKENN식 재비교 | `PREREGISTRATION_B162.md`, `b162_rtstyle/{models162,run162}.py`, `tests/test_local_162_163.py` | 원본 RTCAKENN 재현이 아닌 BES/BE scalar 적용판. B155 동일 분할·행·seed·32epoch·업데이트, 전체 NumPy 예측 검사. 로컬 GPU |
| 조건별 구간 효율·두 추정기 공통 불확도 | `PREREGISTRATION_B163.md`, `PREREGISTRATION_B163_A1_EXECUTION.md`, `b163_intervals/{run163,run163_a1}.py`, `tests/test_local_162_163.py` | B162 검증 후 TCN/적용판에 같은 고정·조건별·이웃·CQR 구간 비교. A1은 실행 전 로컬 변수명 충돌만 고정 변환. B161 실패 보존 |
| B160 수치 독립 검사·공개용 요약 | `PREREGISTRATION_B160_A1_VERIFY.md`, `docs/paper/support160_results.py` | 원래 producer 결과 보존 후 행/군집 수치·구간·이웃을 별도 확인. 개별 관측값을 제거한 `evidence/b160_support.json`·`b160_checks.json`만 논문에 반영 |
| TRAIN 유사 사례·단계별 개선 | `b160_support/{run160,common160}.py`, `PREREGISTRATION_B160.md` | 고정 무CES 모델, TRAIN 교차 방전 최근접 거리, 오차 사례·단계별 대응 대조, 새 불확도 집합. 원시 feature pack·사례 그림은 ignored 자료 |
| 예측 구간 폭·포함률 | `b161_intervals/run161.py`, `PREREGISTRATION_B161.md` | 평균 예측은 고정하고 센서/Mirnov 잔차 분산·앙상블·고정 구간 비교. 보정·채점 방전 분리, OOD 후보별 포함률·폭. 기존 RMSE 신뢰구간과 별개 |
| B159 로컬 분담 | 최종 NBI 세 입력의 지정 seed, 장치·전송 영수증은 ignored 실행 폴더 | `PREREGISTRATION_B159_A1_LOCAL.md`, `b159_dispatch/worker159.py`. 같은 학습 규칙·원천·TRAIN 상수를 유지하고 2시간 내 완료·부분 체크포인트를 비덮어쓰기 방식으로 Elice에 반환 |
| TCN 하위 실험 통합 | `docs/paper/SUBEXPERIMENTS.md`, `evidence/b156_current_tcn.json`, `b156_checks.json`, `b157_claims.json`, `b157_checks.json`, `b158_reference.json`, `b158_checks.json` | `docs/paper/subexperiment_results.py`: 검증 JSON에서 표·문장·그림 캡션 생성. 실제 그림·추적 배열은 ignored `data/current/figures/gp_reference/`에 보관하며 보고 해시와 대조 |
| 빔·Mirnov 정보의 동일 TCN 대조 | 완료·검증된 [후속 집계](evidence/extended_chronological.json). 동일한 7개 입력 조합과 3개 seed | [B159 등록](../../ces_prediction/experiments/PREREGISTRATION_B159.md), `b159_information/{data159,models159,run159,verify159}.py`, `tests/test_b159_design.py`. 원본 NBI·MC의 행/시각 검증, TRAIN 통계, 공통 가용성 메타데이터 |
| TCN＋LSTM 고정 평균·GP 예시 | 검증 완료 `evidence/b158_reference.json`·`b158_checks.json`. 원시 추적 그림은 ignored 로컬 자료 | [B158 등록](../../ces_prediction/experiments/PREREGISTRATION_B158.md), `b158_reference/{run158,plot158}.py`, `tests/test_b158_reference.py`. GP는 명시한 지연의 과거 CES를 받는 다른 입력 조건. 전체 비교와 결과 기반 예시 선택을 구분 |
| 주장별 서술과 현재 성적표 | [CLAIMS.md](CLAIMS.md), [RESULTS.md](RESULTS.md) | [claim_report.py](claim_report.py)·`build_results.py`가 검증 JSON에서 생성. 과거 결과는 [생성된 개발 보관본](../../archive/legacy_docs/paper/development_results_generated.md)에 네 설계를 함께 보존 |
| 주장별 정보 가치·조건별 작동 범위 | 검증 완료 `evidence/b157_claims.json`·`b157_checks.json`. 전체 TCN 기준의 제거 손실·대응 순위·고정 조건별 변화 | [B157 등록](../../ces_prediction/experiments/PREREGISTRATION_B157.md), `b157_claims/readout157.py`. B155 전체 결과 확인 후 설계한 탐색 분석. 새 학습·모델 선택 없음 |
| B155 학습 완료 후 신경망 집계 복구 | 기존 신경망 가중치·공통 종료점·실패 기록 보존. Boosting은 분석 범위에서 제외 | [집계 부록](../../ces_prediction/experiments/PREREGISTRATION_B155_A1_NEURAL_READOUT.md), [범위 명확화](../../ces_prediction/experiments/PREREGISTRATION_B155_A2_SCOPE.md), [지원행 직렬화](../../ces_prediction/experiments/PREREGISTRATION_B155_A3_SUPPORT.md), `b155_neural_readout/{finish,complete,support_complete}.py`, `tests/test_b155_neural_readout.py`. 재학습 없이 고정 신경망 예측과 해당 검사만 실행 |
| 같은 TCN의 과거 센서 제거 대조 | B155 공통 종료점·자료·가중치 고정 후 추가. 검증 완료. `evidence/b156_current_tcn.json`·`b156_checks.json` | [B156 등록](../../ces_prediction/experiments/PREREGISTRATION_B156.md), `b156_current_tcn/{models156,run156,verify156}.py`, [설계 검사](../../tests/test_b156_design.py), [원고 수치 생성기](current_tcn_results.py). 동일 구조·초기화·업데이트, 과거 BES/ECEI만 제거하고 시계·가용성은 보존 |
| 새 주 방법론·공통 시간순 검증 | [primary155_protocol.json](data/primary155_protocol.json), 검증 완료 `evidence/b155_validation.json`·`b155_checks.json` | [수치 생성기](primary155.py), [보고 경계 검사](../../tests/test_primary155_reporting.py), `PREREGISTRATION_B155.md`, `b155_validation/{config.json,data155.py,models155.py,run155.py,verify155.py}`. 등록 소스는 변경하지 않음 |
| 새 주 방법론 그림 | `figures/{method_overview_primary,tcn_architecture_primary,primary_validation,primary_aggregation}_{en,ko}.pdf`, [그림 원천](figures/primary_provenance.json) | [build_primary_figures.py](build_primary_figures.py); 고정 모델·군집 배정만 도식화. 재생성은 ignored `data/current/b155_validation/split.json` 해시 확인을 요구함 |
| 무CES TCN·LSTM·부스팅 | `docs/paper/evidence/b136_enhance.json`, `b136_checks.json` | `ces_prediction/experiments/b135_zero_ces/`, `b136_enhance/`, 해당 PREREGISTRATION |
| RTCAKENN식 적용판·CPU 단일 질의 지연 | `docs/paper/evidence/b147_rtstyle.json`, `b147_checks.json` | `ces_prediction/experiments/b147_rtstyle/`, `PREREGISTRATION_B147.md` |
| EpICL | `docs/paper/evidence/b144_epicl.json`, `b144_checks.json` | `ces_prediction/experiments/b144_epicl/`, `elice_epicl_import/`, 해당 등록·부록 |
| 자료 처리 | `docs/paper/data/dataset_ledger.md`, `file_rules.md` | 원래 처리 계약 및 각 등록의 명시 CES 환경 |
| 현재 문헌 비교 | `docs/paper/references/realtime_ion_comparison_20261206.md` | 원문 및 로컬 문헌 색인 |
| 논문 프레이밍·실패 분석 설계 | `docs/paper/references/framing_review_20261207.md` | RTCAKENN 및 AI 논문 원문 확인, 독립 에이전트 검토; 새 과학 실행 없음 |
| 무CES 표적 보정·정보 제거 대조 B148 | 실행 후 `docs/paper/evidence/b148_targeted.json`, `b148_checks.json`, `docs/paper/b148_targeted.md` | `PREREGISTRATION_B148.md`, `b148_targeted/common148.py`, `run148.py`, `verify148.py` (실험 루트 아래); 기존 TCN 고정·서버 GPU 실행 |
| 장기 TCN/LSTM 경로 비교 B149 | `docs/paper/evidence/b149_neural.json`, `b149_checks.json`, `docs/paper/b149_neural.md` | `PREREGISTRATION_B149.md`, `b149_neural/common149.py`, `run149.py`, `verify149.py` |
| TSMixer형 장기 학습 B150 | `docs/paper/evidence/b150_mixer.json`, `b150_checks.json`, `docs/paper/b150_mixer.md` | `PREREGISTRATION_B150.md`, `b150_mixer/common150.py`, `run150.py`, `verify150.py` |
| TCN＋α ZERO/ALL_CES 융합 B151 | `docs/paper/evidence/b151_fusion.json`, `b151_checks.json`, `docs/paper/b151_fusion.md` | `PREREGISTRATION_B151.md`, `b151_fusion/common151.py`, `run151.py`, `verify151.py` |
| TCN 조건부 불확도·Mirnov 분산 기여 B152 | `docs/paper/evidence/b152_uncertainty.json`, `b152_checks.json`, `docs/paper/b152_uncertainty.md` | `PREREGISTRATION_B152.md`, `b152_uncertainty/{common152,data152,run152,verify152,preflight152}.py` |
| B152 짧은 로컬 GPU 분담 | 같은 B152 결과·감사, 별도 실행 장치 영수증 | `PREREGISTRATION_B152_A1_LOCAL.md`, `b152_dispatch/dispatch152.py` |
| 분산 실행 재현 원천 | 기존 B151–B153 결과·감사 및 장치 해시 | `PREREGISTRATION_B151_B153_A2_DISTRIBUTED.md`, `compute_dispatch/dispatch.py` |
| 앙상블 분산 수치 안정성 | 원래 B152 허용오차의 독립 감사 | `PREREGISTRATION_B152_A3_PRECISION.md`, `b152_precision/readout.py`; 재학습 없음 |
| 센서 이력·온도 되먹임·지연 대조 B153 | 실행 후 `docs/paper/evidence/b153_sensor_feedback.json`, `b153_checks.json`, `docs/paper/b153_sensor_feedback.md` | `PREREGISTRATION_B153.md`, `b153_sensor_feedback/{common153,run153,verify153}.py`, B152 원자료 도우미 |
| B153 실행 장소 변경 | 원래 B153 결과·감사 및 ignored A4 실행 영수증 | `PREREGISTRATION_B153_A4_ELICE.md`, `b153_elice_migration/dispatch.py`; 로컬 미완료 V1/V2를 기존 V3/V4 후 Elice에서 같은 수치 코드로 실행 |
| NN-CES 원문 | `docs/paper/references/nnces_source.md` 및 `.json` | 로컬 `data/literature/Lee2026NeuralNetworkbased.pdf` |
| 현재 LaTeX 본문·보충 | `docs/paper/manuscript.tex`, `docs/paper/supplement.tex` | `py docs/paper/build_latex.py`; `build_manuscript.py`, `manuscript_updates.py`, `build_latex.py`가 감사 JSON에서 생성. 문장 원본은 `manuscript.template.md`, `supplement.template.md`; `supplement.md`는 중간 산출물 |
| 한국어 LaTeX 열람본 | `docs/paper/manuscript_ko.tex`, `docs/paper/supplement_ko.tex` | `py docs/paper/build_korean.py`, XeLaTeX 컴파일. `manuscript_ko.template.md`·`supplement_ko.template.md`가 번역 문장 원본, 같은 이름 `.md`는 중간 산출물. `korean_provenance.json`에 영문 수치 원천·번역 해시 보존; 새 과학 실행 없음 |
| 방법론 그림 | `docs/paper/figures/{method_overview,tcn_architecture,validation_protocol,cross_design_ensemble}_{en,ko}.pdf` | `py docs/paper/build_method_figures.py`; 실제 코드의 텐서·잔차·캐시 구조와 고정 분할 배정. [원천 해시](figures/provenance.json). TCN·TSMixer·PatchTST 원문 Figure 1을 참고하여 새로 그림. 재생성에는 ignored `data/maintenance/diagram_references_20261207/split_memberships.json`의 고정 배정 스냅샷이 필요하며 없으면 중단. 실제 관측값·새 성능 수치 없음 |
| 영문 시나리오 그림 | 로컬 `data/current/figures/manuscript/{tcn_zero_overview_en,tcn_zero_detail_en}.pdf`와 `provenance.json` | `py docs/paper/build_trace_figures.py`; 원래 선택 명세·저장 예측의 해시를 검증하고 같은 구간을 영문으로 재도식화. 선택·추론·채점·재표집 없음 |
| 학습 규모·센서 구성 | [validation_support.json](data/validation_support.json), [acquisition_setup.json](data/acquisition_setup.json) | 전송 검증한 고정 분할·B136 fit audit/complete JSON에서 배정 파일·epoch당 지도 행·적응 epoch 생성. 센서 식별자·상대 위치는 원래 저자 문서 해시를 검증하여 추출. 개별 센서 절대 좌표는 미제공 |
| 검증·진단 문헌 재확인 | [revision_sources_20261207.json](references/revision_sources_20261207.json) | 원문·출판사·저자 원문 확인 범위, EpICL 실제 서지, 구조적 분할·선택 편향·적은 군집의 해석 근거 |
| V1–V4 기존 모델 앙상블 B154 | 감사 후 `docs/paper/evidence/b154_cross_design.json`, `b154_checks.json`, `docs/paper/b154_cross_design.md` | `PREREGISTRATION_B154.md`, `b154_cross_design/{run154,verify154}.py`; 네 B136 ZERO TCN을 고정한 공통 미학습 방전 평가 |
| B154 정규화 원천 확인 | 같은 B154 결과·감사 | `PREREGISTRATION_B154_A1_PREPARED.md`, `b154_prepared154/{run154_a1,verify154_a1}.py`; 없는 sidecar 대신 원래 해시 검증 prepared 통계를 사용하며 통계를 다시 적합하지 않음 |
| 취득 위치·자료 처리 명세 | `docs/paper/data/acquisition_setup.json` | 저자 제공 문서의 채널·반경·캠페인 설명 및 고정 코드의 처리 환경. 결과 수치가 아닌 실험 명세, 원문 해시 보존 |
| 독립 PPCF 평가 | `docs/paper/review/ppcf_20261207.md`, `.json` | 고정 `GRADER_PROMPT.md`와 저장소 밖 동결 PDF 두 개만 제공한 새 에이전트. 평가 대상 커밋·PDF 해시·독립성 한계·주관 확률 원천 보존 |
| 시나리오 그림 | 로컬 `data/current/figures/manifest.json`, `tcn_zero_overview.png`, `tcn_zero_detail.png` | `ces_prediction/experiments/b146_figures/plot.py` |

원천 경로와 해시는 `summary.json`에 생성한다. 현재 결과·감사는 `docs/paper/evidence/`, 문헌 근거는 `docs/paper/references/`, 자료 정의는 `docs/paper/data/`에 실제로 이동했다. 현재 결과에 묶인 고정 코드·등록 경로는 유지했다. 비활성 코드·등록·이전 문서는 `archive/`로 옮겼고 바뀐 경로는 `archive/layout_manifest.json`에 있다. 과거 전체 실행은 기록된 정리 직전 커밋과 원자료로 재현한다.

이전 거대한 README·인수인계·연구 기록·이전 정리 문서는 [보관 색인](../../archive/research_history/README.md)으로 이동했다. 현재 과제의 근거와 옛 과제를 혼합하지 않는다.

로컬 원자료·체크포인트·이전 data 경로는 [DATA.md](DATA.md)와 ignored `data/layout_manifest.json`에서 확인한다. Elice에서 수신한 결과·모델·예측 파일은 `data/current/elice_results_20261207/`에 별도 보관하며, 파일별 전송 검증은 그 안의 `verification.json`과 `manifest.json`을 따른다. 현재 논문 요약의 결과 수치는 수신 전후 동일하다.

B197 exploratory Ti audit: `ces_prediction/experiments/PREREGISTRATION_B197.md`, `ces_prediction/experiments/b197.py`, `docs/paper/evidence/b197.json`.

B198 MAST campaign ridge: `ces_prediction/experiments/PREREGISTRATION_B198.md`, `ces_prediction/experiments/b198.py`, `docs/paper/evidence/b198.json`.

B199 MAST GPU: `ces_prediction/experiments/PREREGISTRATION_B199.md`, `ces_prediction/experiments/b199.py`, `docs/paper/evidence/b199.json`.

B200 MAST GPU signals and campaign transfer: `ces_prediction/experiments/PREREGISTRATION_B200.md`, `ces_prediction/experiments/b200.py`, Elice `mast198/gpu200/report.json`.

B201 FAIR MAST BES inventory and download: ces_prediction/experiments/PREREGISTRATION_B201.md, ces_prediction/experiments/b201.py.

B202 MAST KSTAR architecture controls: ces_prediction/experiments/PREREGISTRATION_B202.md, ces_prediction/experiments/b202.py.

B203 BES windows and storage-limited streaming: ces_prediction/experiments/PREREGISTRATION_B203.md, ces_prediction/experiments/b203.py.

B204 MAST ACT recovery: ces_prediction/experiments/PREREGISTRATION_B204.md, ces_prediction/experiments/b204.py.

B205 B200 diagnostic: ces_prediction/experiments/PREREGISTRATION_B205.md, ces_prediction/experiments/b205.py.

B206 KSTAR cleaning sensitivity on MAST: ces_prediction/experiments/PREREGISTRATION_B206.md, ces_prediction/experiments/b206.py.

B207 BES cohort verification: ces_prediction/experiments/PREREGISTRATION_B207.md, ces_prediction/experiments/b207.py.

B208 MAST BES history and campaign controls: ces_prediction/experiments/PREREGISTRATION_B208.md, ces_prediction/experiments/b208.py.

B209 BES matched update campaign transfer: ces_prediction/experiments/PREREGISTRATION_B209.md, ces_prediction/experiments/b209.py.

B210 BES channel loss sensitivity: ces_prediction/experiments/PREREGISTRATION_B210.md, ces_prediction/experiments/b210.py.

B211 MAST spectrum provenance and recovery: ces_prediction/experiments/PREREGISTRATION_B211.md, ces_prediction/experiments/b211.py.

B212 Causal BES dynamics and radial ACT targets: ces_prediction/experiments/PREREGISTRATION_B212.md, ces_prediction/experiments/b212.py.

B213 Carbon spectral shape and velocity moment reconstruction: ces_prediction/experiments/PREREGISTRATION_B213.md, ces_prediction/experiments/b213.py.

B214 MAST time radial and spectral dynamics: ces_prediction/experiments/PREREGISTRATION_B214.md, ces_prediction/experiments/b214.py.

B215 Spectral shape versus Gaussian and carbon velocity sensitivity: ces_prediction/experiments/PREREGISTRATION_B215.md, ces_prediction/experiments/b215.py.

B216 BES neighbour structure screening: ces_prediction/experiments/PREREGISTRATION_B216.md, ces_prediction/experiments/b216.py.

B217 Directional geometry experts on MAST BES: ces_prediction/experiments/PREREGISTRATION_B217.md, ces_prediction/experiments/b217.py.

B218 Operating state and diagnostic resolution interactions: ces_prediction/experiments/PREREGISTRATION_B218.md, ces_prediction/experiments/b218.py.

B219 Joint multiscale geometry and state MoE: ces_prediction/experiments/PREREGISTRATION_B219.md, ces_prediction/experiments/b219.py.

B220 Geometry gate replay by operating state: ces_prediction/experiments/PREREGISTRATION_B220.md, ces_prediction/experiments/b220.py.

B220_A1 Verify all B217 arms on Elice GPU: ces_prediction/experiments/PREREGISTRATION_B220_A1.md, ces_prediction/experiments/b220_A1.py.

B221 Simultaneous uncertainty and influence audit: ces_prediction/experiments/PREREGISTRATION_B221.md, ces_prediction/experiments/b221.py.

B220_A2 B217 replay report schema correction: ces_prediction/experiments/PREREGISTRATION_B220_A2.md, ces_prediction/experiments/b220_A2.py.

B220_A3 Exact full-batch replay before state selection: ces_prediction/experiments/PREREGISTRATION_B220_A3.md, ces_prediction/experiments/b220_A3.py.

B220_A4 Restore replay accumulators: ces_prediction/experiments/PREREGISTRATION_B220_A4.md, ces_prediction/experiments/b220_A4.py.

B222-B224 MAST D-alpha attribution, timing and stability. Under `ces_prediction/experiments/` see `PREREGISTRATION_B222.md`, `PREREGISTRATION_B223.md`, `PREREGISTRATION_B224.md`, `b222_224.py` and `queue222_224.sh`. Elice mast198 requires TRAIN checks and queue222_224.sha256 before launch.

B225-B228 MAST equilibrium, kinetic inputs, expert routing and KSTAR-inspired trend tests. Under `ces_prediction/experiments/` see `PREREGISTRATION_B225.md`, `PREREGISTRATION_B226.md`, `PREREGISTRATION_B227.md`, `PREREGISTRATION_B228.md`, `efm225.py`, `b225_228.py` and `queue225_228.sh`. Elice mast198 requires TRAIN checks, queue225_228.sha256 and successful B224.

B226 and B227 AYC source correction in `ces_prediction/experiments/PREREGISTRATION_B226_A1.md` and `ces_prediction/experiments/PREREGISTRATION_B227_A1.md`. Keep the failed ATM check separately.

B229 frozen accuracy audit under ces_prediction/experiments/PREREGISTRATION_B229.md and ces_prediction/experiments/b229.py.

B230-B239 MAST accuracy audits and fits in ces_prediction/experiments/ including b230_239.py, queue230_239.sh and PREREGISTRATION_B230.md, PREREGISTRATION_B231.md, PREREGISTRATION_B232.md, PREREGISTRATION_B233.md, PREREGISTRATION_B234.md, PREREGISTRATION_B235.md, PREREGISTRATION_B236.md, PREREGISTRATION_B237.md, PREREGISTRATION_B238.md, PREREGISTRATION_B239.md.

B240-B255 MAST accuracy tests in ces_prediction/experiments/ including b240_255.py, queue240_255.sh and PREREGISTRATION_B240.md, PREREGISTRATION_B241.md, PREREGISTRATION_B242.md, PREREGISTRATION_B243.md, PREREGISTRATION_B244.md, PREREGISTRATION_B245.md, PREREGISTRATION_B246.md, PREREGISTRATION_B247.md, PREREGISTRATION_B248.md, PREREGISTRATION_B249.md, PREREGISTRATION_B250.md, PREREGISTRATION_B251.md, PREREGISTRATION_B252.md, PREREGISTRATION_B253.md, PREREGISTRATION_B254.md, PREREGISTRATION_B255.md.
