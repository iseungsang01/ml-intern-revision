# 로컬 data 폴더

현재 논문용 정리를 위해 로컬 파일을 아래 범주로 실제 이동했다. 원자료 값·모델 가중치·기존 결과 JSON은 수정하지 않는다. 서버의 체크포인트를 다운로드했다는 의미는 아니며, 로컬에 있던 파일만 정리한다.

| 경로 | 내용 |
|---|---|
| `data/raw/ces/` | 원래 방전 CSV |
| `data/raw/nbi/`, `fast_diagnostics/`, `external/` | 추가 진단·원시 신호·외부 자료 |
| `data/current/` | 현재 비교 관련 로컬 보유 자료·매핑·그림. 전체 완료 모델이 로컬에 존재한다는 뜻은 아님 |
| `data/archive/` | 과거 실험·캐시·로그·집계·검토 이력. 기본 독서 제외 |
| `data/literature/` | 기존 논문 원문·색인. PDF의 기존 경로 유지 |
| `data/splits/` | Git 추적 중인 기존 분할 정의. 경로·내용 유지 |
| `data/maintenance/` | 실행·연결·이동 기록과 작업용 스크립트 |
| `data/transfer/` | 서버 전송용 bundle·압축 파일 |

## 이전 경로와 검증

정확한 이전 경로 → 새 경로는 로컬 `data/layout_manifest.json`에 있다. 전체 파일의 ID·크기·수정시각을 이동 전후 대조하며, 원본 CES CSV와 현재 자료의 체크포인트·배열·메타데이터에는 SHA-256 검사도 수행한다. 원자료/체크포인트를 다시 저장하거나 압축 형식을 바꾸지 않는다.

```powershell
py tools/data_layout.py verify
py tools/data_layout.py verify --full-hash
```

이동 기록·데이터·개인 연결 설정은 ignored `data/` 안에 보관하며 Git에 올리지 않는다. 검증은 실제 로컬 파일만 사용한다. 파일이 없으면 대체 데이터를 만들지 않고 실패한다.

## 현재 코드에서 읽기

새 코드는 `tools/data_layout.py`의 `resolve_data()`로 과거 논리 경로를 해석하거나 현재 경로를 명시한다. 원래 CSV 경로가 필요한 데이터셋에는 `CES_DATA_DIR`를 실제 `data/raw/ces/`로 지정한다. 기존 데이터셋은 이 폴더 아래에 디스크 캐시를 다시 만들 수 있으며 원본 CSV는 변경하지 않는다.

고정된 예전 코드가 `data/.b...` 또는 루트 CSV 경로를 요구하면 다음 호환 실행기를 사용한다. 실행 동안 원래 경로에 디렉터리 junction/symlink와 파일 hardlink를 만들고, 끝나면 실행기가 만든 링크만 제거한다. 실제 대상 데이터는 삭제하지 않는다. 새 학습을 허가하는 명령은 아니며 저자 승인·사전등록은 그대로 필요하다.

```powershell
py tools/data_layout.py run -- path/to/authorized_script.py
```

`py tools/data_layout.py smoke`는 실제 원본 CSV와 기존 그림 폴더의 링크 읽기·정리만 검사하며 모델은 실행하지 않는다. 비정상 종료 시에는 `data/maintenance/migrations/data_layout_20261207/legacy_links.json`을 확인하고 임의로 데이터 폴더를 재귀 삭제하지 않는다.

이 실행기는 data 경로만 호환한다. 과거 전체 파이프라인을 재현할 때에는 `archive/layout_manifest.json`에 기록된 저장소 정리 직전 커밋의 코드 배치도 함께 사용한다. 호환 실행은 동시에 한 개만 허용한다.
