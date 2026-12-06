# 필요한 출처만 열기

기본 결과와 계획은 이 폴더의 README/RESULTS/NEXT에 있다. 아래 경로는 수치·코드·문헌을 확인할 때만 연다. 모든 과거 배치를 먼저 읽을 필요는 없다.

| 확인할 내용 | 원천과 독립 감사 | 실행 코드·등록 |
|---|---|---|
| 무CES TCN·LSTM·부스팅 | `docs/paper/b136_enhance.json`, `b136_checks.json` | `ces_prediction/experiments/b135_zero_ces/`, `b136_enhance/`, 해당 PREREGISTRATION |
| RTCAKENN식 적용판·CPU 단일 질의 지연 | `docs/paper/b147_rtstyle.json`, `b147_checks.json` | `ces_prediction/experiments/b147_rtstyle/`, `PREREGISTRATION_B147.md` |
| EpICL | `docs/paper/b144_epicl.json`, `b144_checks.json` | `ces_prediction/experiments/b144_epicl/`, `elice_epicl_import/`, 해당 등록·부록 |
| 자료 처리 | `docs/paper/dataset_ledger.md`, `file_rules.md` | 원래 처리 계약 및 각 등록의 명시 CES 환경 |
| 현재 문헌 비교 | `docs/reference/realtime_ion_comparison_20261206.md` | 원문 및 로컬 문헌 색인 |
| NN-CES 원문 | `docs/reference/nnces_source.md` 및 `.json` | 로컬 `data/literature/Lee2026NeuralNetworkbased.pdf` |
| 시나리오 그림 | 로컬 `data/.b146/manifest.json`, `tcn_zero_overview.png`, `tcn_zero_detail.png` | `ces_prediction/experiments/b146_figures/plot.py` |

원천 경로와 해시는 `summary.json`에 생성한다. 코드·등록·감사·결과 JSON은 재현성과 기존 해시 참조를 위해 원래 경로에 유지했다. 일상적인 텍스트 탐색에서는 `.rgignore`로 제외한다. 필요할 때 명시 경로를 열거나 `rg --no-ignore`를 사용한다.

이전 거대한 README·인수인계·연구 기록·이전 정리 문서는 [보관 색인](../archive/research_history/README.md)으로 이동했다. 현재 과제의 근거와 옛 과제를 혼합하지 않는다.
