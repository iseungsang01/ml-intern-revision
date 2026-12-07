# 현재 인수인계

저자 지정 과제: 현재 방전 CES 없이 시작하는 Ti 추정. 기본 문맥은 `docs/paper/README.md`, `docs/paper/RESULTS.md`, `docs/paper/NEXT.md`뿐이다. 방법 변경 때 `docs/paper/METHODS.md`와 해당 원천만 읽는다.

## 연구 범위

- Ti가 본문 표적이며 회전의 동일 무CES 비교는 미실행이다. 회전은 결과가 있을 때 보충, 없으면 향후 과제로 둔다.
- 전 방전 무중단 운용 확인과 같은 조건의 센서 제거 대조가 남아 있다. 현재 결과를 이 두 검증까지 끝난 것으로 확대하지 않는다.
- 과거 LaTeX 원고는 현재 범위로 전면 개정되지 않았다.

## 필요한 경로만

| 작업 | 경로 |
|---|---|
| 현재 결과 재생성 | `py docs/paper/build_results.py` |
| 압축·보관 무결성 확인 | `py tools/check_paper_workspace.py` |
| 원천 확인 | `docs/paper/SOURCES.md` |
| 로컬 data 배치 | `docs/paper/DATA.md`, ignored `data/layout_manifest.json`; 로컬 보유분과 원격 체크포인트를 구분 |
| 데이터·옛 배치 절차 | 필요할 때만 `archive/research_history/2026-12-07/HANDOVER.md`의 해당 절 |


과거 실행 실패·수정·재개 로그와 계획은 보관 색인에서만 확인한다. 그 안의 RUNNING/QUEUED 문장은 현재 상태가 아니다. Claude 공식 API의 앞선 인증 실패와 no_retry 기록은 `data/archive/runs/b138/review/`에 보존돼 있다. 자문·승인을 확보한 것으로 쓰지 않는다.
