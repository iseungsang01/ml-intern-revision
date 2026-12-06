# KSTAR Ti 논문 작업

현재 과제는 **현재 방전의 CES 초기값·후속 측정 없이, 빠른 센서로 가장자리 측정선의 Ti를 인과적으로 추정하는 것**이다. 본문은 Ti와 최소 대조·검증에 집중한다.

**시작: [paper/README.md](paper/README.md) → [현재 결과](paper/RESULTS.md) → [남은 최소 작업](paper/NEXT.md).** 기본적으로 이 경로만 읽는다.

| 경로 | 용도 |
|---|---|
| `paper/` | 현재 연구 질문, 결과, 방법, 최소 다음 작업 |
| `paper/build_results.py` | 검증된 결과 JSON → `paper/RESULTS.md`, `summary.json` |
| `paper/SOURCES.md` | 필요할 때만 여는 코드·원천·문헌 경로 |
| `AGENTS.md`, `CLAUDE.md` | 짧은 현재 작업 지침 |
| `paper/admin/` | 현재 상태·연구 계약·인수인계 |
| `paper/evidence/`, `paper/references/`, `paper/data/` | 현재 결과·감사, 문헌, 자료 정의 |
| `data/` | [로컬 데이터 구조·이전 경로 호환](paper/DATA.md): 원자료·현재 자료·과거 실험·문헌·분할·관리·전송 |
| `ces_prediction/`, `tests/`, `tools/` | 현재 의존 코드·등록·검사 도구 |
| `archive/` | 옛 원고·발표·연구 도구·분리한 실험·작업 산출물 |

```powershell
py paper/build_results.py
py tools/check_paper_workspace.py
py ces_prediction/check_records.py
py -m pytest -q
```

기존 LaTeX/PDF는 `archive/legacy_docs/paper/ppcf/`에 보관했다. 현재 범위로 전면 재작성되지 않은 과거 초안이다. 모델 학습은 Elice에서만 수행하며 새 실행은 저자 지시와 사전등록을 따른다. 최신 모델 비교의 학습·독립 감사는 완료했다.

실제로 이동한 파일과 정리 직전 커밋은 `archive/layout_manifest.json`에서 찾는다. 현재 결과가 참조하는 고정 소스는 원래 경로에 남겼고, 사용하지 않는 코드·등록은 바이트를 바꾸지 않고 보관했다. 과거 전체 실행을 재현할 때에는 manifest의 정리 직전 커밋과 원자료를 사용한다.

기본 `rg` 탐색은 `.rgignore`에 따라 현재 논문 범위로 좁힌다. 출처 확인이 필요할 때 `rg --no-ignore <pattern> <path>` 또는 명시 파일 경로를 사용한다. 원자료와 기존 미커밋 작업은 보존했다.

이전 전체 배선은 [보관 색인](archive/research_history/README.md)을 통해서만 확인한다. 과거 문서의 재개 지시는 자동 실행하지 않는다.
