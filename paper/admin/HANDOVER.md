# 현재 인수인계

저자 지정 과제: 현재 방전 CES 없이 시작하는 Ti 추정. 기본 문맥은 `paper/README.md`, `paper/RESULTS.md`, `paper/NEXT.md`뿐이다. 방법 변경 때 `paper/METHODS.md`와 해당 원천만 읽는다.

## 상태

- TCN·LSTM 무CES 비교, RTCAKENN식 적용판, EpICL 모두 학습/평가·독립 감사 완료. 이 정리 시점에 남은 예약 모델 작업은 없다.
- 현재 작업은 논문 범위 압축이다. 새 학습·기존 중단 배치의 재개는 예약하지 않는다.
- Ti가 본문 표적이며 회전의 동일 무CES 비교는 미실행이다. 회전은 결과가 있을 때 보충, 없으면 향후 과제로 둔다.
- 전 방전 무중단 운용 확인과 같은 조건의 센서 제거 대조가 남아 있다. 현재 결과를 이 두 검증까지 끝난 것으로 확대하지 않는다.
- 과거 LaTeX 원고는 현재 범위로 전면 개정되지 않았다.

## 필요한 경로만

| 작업 | 경로 |
|---|---|
| 현재 결과 재생성 | `py paper/build_results.py` |
| 압축·보관 무결성 확인 | `py tools/check_paper_workspace.py` |
| 원천 확인 | `paper/SOURCES.md` |
| Elice 현재 실행 기록 | 서버는 기존 `data/.b144/queue.json`, `data/.b147/status.json`에서 조회. 이번 data 재배치는 로컬에만 적용 |
| 로컬 data 배치 | `paper/DATA.md`, ignored `data/layout_manifest.json`; 로컬 보유분과 원격 체크포인트를 구분 |
| 접속 가이드 | 같은 PC의 인접 `2026_cvpr/experiments/45_parallel_safety/ELICE_SHARED_GPU_GUIDE.md`; 키 내용을 출력하지 않음 |
| 데이터·옛 배치 절차 | 필요할 때만 `archive/research_history/2026-12-07/HANDOVER.md`의 해당 절 |

Windows PowerShell, 루트에서 `py`. 콘솔 print는 ASCII. GPU 작업은 Elice만 사용하며 다른 프로세스를 중단하지 않는다. 미커밋 사용자 파일은 건드리지 않는다.

과거 실행 실패·수정·재개 로그와 계획은 보관 색인에서만 확인한다. 그 안의 RUNNING/QUEUED 문장은 현재 상태가 아니다. Claude 공식 API의 앞선 인증 실패와 no_retry 기록은 `data/archive/runs/b138/review/`에 보존돼 있다. 자문·승인을 확보한 것으로 쓰지 않는다.
