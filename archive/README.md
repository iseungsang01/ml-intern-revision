# 보관 폴더

현재 논문 작업은 [paper/README.md](../paper/README.md)에서 시작한다. 이 보관소를 기본 문맥으로 읽지 않는다.

| 폴더 | 보관 내용 |
|---|---|
| `legacy_docs/` | 실제로 옮긴 이전 docs 트리: 과거 원고·결과 보고·발표·참고자료 |
| `experiments/` | 현재 결과·테스트 의존성에서 분리한 실험 코드 |
| `registrations/` | 현재 의존성이 없는 사전등록. 내용 변경 없음 |
| `research_tools/` | 이전 문헌 조사·API 검토·논문 보조 도구 |
| `formal/` | 기존 형식 검증 자료 |
| `research_history/` | 이전 대형 진입 문서의 정확한 원문·해시 |
| `local_work/` | 로컬의 미추적 작업 스크립트·렌더·빌드 출력·도구 설정과 캐시. Git에 새로 올리지 않음 |

[layout_manifest.json](layout_manifest.json)은 원래 경로 → 새 경로, 원래 Git blob과 정리 직전 커밋을 기록한다. 기존 미커밋 내용은 새 경로에서도 보존했다. 로컬 파일의 이동 전후 해시 검사는 ignored `data/maintenance/migrations/physical_cleanup/`에 있다. data 폴더 자체의 새 배치는 [paper/DATA.md](../paper/DATA.md)와 로컬 `data/layout_manifest.json`에서 확인한다.

현재 논문 결과가 참조하는 고정 소스는 원래 경로에 남겨 두었다. 과거 전체 파이프라인을 재현할 때는 manifest의 정리 직전 커밋을 별도 checkout하고 실제 원자료를 연결한다. 보관한 코드의 옛 상대 경로를 현재 논문 경로로 임의 수정하지 않는다. 이 보관 작업으로 새 학습은 시작하지 않았다.
