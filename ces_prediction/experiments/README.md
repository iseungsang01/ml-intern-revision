# 현재 논문에 필요한 실험 경로

현재 독서는 저장소의 `paper/README.md`, `paper/RESULTS.md`, `paper/NEXT.md`에서 시작한다. 이 색인은 구현·출처를 확인할 때만 읽는다. 배치 번호는 추적용이다.

| 내용 | 구현·등록 | 결과·감사 |
|---|---|---|
| 무CES TCN/LSTM·fast-only 부스팅 | `b135_zero_ces/`, `b136_enhance/`, 해당 PREREGISTRATION | `paper/evidence/b136_enhance.json`, `b136_checks.json` |
| RTCAKENN식 적용판 | `b147_rtstyle/`, `PREREGISTRATION_B147.md` | `paper/evidence/b147_rtstyle.json`, `b147_checks.json` |
| EpICL | `b144_epicl/`, `elice_epicl_import/`, 해당 등록·부록 | `paper/evidence/b144_epicl.json`, `b144_checks.json` |
| 저장된 시나리오 그림 | `b146_figures/`, 해당 등록 | 로컬 `data/.b146/` |

위 비교는 모두 완료·독립 감사됐다. 원래 코드·등록·결과 경로는 해시와 상대 import를 보존하기 위해 유지한다. 공통 지원 코드가 필요하면 import 또는 원천 기록을 따라 해당 파일만 연다. 기타 배치를 자동 재개하지 않는다.

## 저자 요청 후속 실행

B148: `PREREGISTRATION_B148.md`, `b148_targeted/common148.py`, `run148.py`, `verify148.py`. 기존 TCN을 고정한 TRAIN 전용 출력 보정·느린 센서 상태·군집 균형과 ridge 시간/센서 정보 대조. 등록 커밋 뒤 Elice에서 실행한다. 결과는 검증 후 `paper/evidence/b148_targeted.json`, `b148_checks.json`, `paper/b148_targeted.md`에 생성한다. 현재 수치에 대한 완료·감사 판정은 새 결과의 검증 기록을 따른다.

B149: `PREREGISTRATION_B149.md`, `b149_neural/common149.py`, `run149.py`, `verify149.py`. 저자 요청 장기 TCN/LSTM 여섯 학습 경로, 네 설계, 고정 학습 경과 체크포인트. B148 검증 완료 뒤 Elice에서 실행하며 결과는 `paper/evidence/b149_neural.json`, `b149_checks.json`, `paper/b149_neural.md`로 생성한다. 로컬 학습이나 과거 중단 배치 재개는 하지 않는다.

전체 옛 배선과 배치 상태 목록은 `archive/research_history/2026-12-07/ces_prediction/experiments/README.md`에 보관했다. 이 문서의 경로는 저장소 루트 기준이다.
