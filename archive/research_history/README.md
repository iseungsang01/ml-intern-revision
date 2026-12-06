# 연구 이력 보관

현재 논문 작업은 [paper/README.md](../../paper/README.md)에서 시작한다. 이 보관소 전체를 기본 문맥으로 읽지 않는다.

## 옮겨 보관한 원문

`2026-12-07/` 아래에 정리 직전 커밋의 대형 진입 문서·전체 연구 기록·이전 요약을 바이트 그대로 보관했다. 원래 경로, 원천 커밋, SHA-256과 크기는 [archive_manifest.json](archive_manifest.json)에 있다. 원문 안의 상대 경로는 당시 저장소 루트를 기준으로 해석한다.

| 찾는 내용 | 원문 |
|---|---|
| 전체 배선과 과거 상태 | [README](2026-12-07/README.md), [HANDOVER](2026-12-07/HANDOVER.md) |
| 옛 논문 설계·용어 | [PAPER_DESIGN](2026-12-07/PAPER_DESIGN.md) |
| 전체 결과 기록 | [PROJECT_KNOWLEDGE](2026-12-07/PROJECT_KNOWLEDGE.md), [THESIS_RESULTS](2026-12-07/THESIS_RESULTS.md) |
| 모든 배치 색인 | [experiments README](2026-12-07/ces_prediction/experiments/README.md) |
| 기존 상세 에이전트·코어 모델 계약 | [AGENTS](2026-12-07/AGENTS.md), [CLAUDE](2026-12-07/CLAUDE.md) |
| 직전 요약 | [이전 SUMMARY](2026-12-07/docs/paper/research_focus/SUMMARY.md) |

## 원래 위치에서 보관하는 의존성

`ces_prediction/experiments/`의 기존 코드·변경 불가 사전등록, `docs/paper/`의 결과 JSON·감사·과거 원고, `docs/reference/`의 문헌 근거는 원래 경로를 유지한다. 실행 코드의 상대 import와 출처 해시를 보존하기 위해서다. 이 파일들도 기본 독서 대상에서는 제외하며, 필요한 원천은 [paper/SOURCES.md](../../paper/SOURCES.md)에서만 찾아간다.

루트 `.rgignore`는 일반 `rg` 탐색에서 보관 자료를 제외한다. Git에는 그대로 남고, 필요하면 `rg --no-ignore`와 명시 경로로 확인할 수 있다. 별도 언급이 없는 과거 상태·실험 계획은 현재 지시가 아니다.

수치가 좋지 않은 결과나 무효화·실행 오류 이력도 보존했다. 현재 비교의 선별은 연구 질문·입력 조건에 따른 것이며 불리한 결과를 삭제한 것이 아니다.
