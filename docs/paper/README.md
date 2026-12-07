# 현재 논문 작업

**현재 방전의 CES를 처음부터 입력하지 않고, 빠른 센서로 KSTAR 가장자리 측정선의 이온 온도 Ti를 인과적으로 추정한다.** 본문은 Ti와 핵심 대조·검증에 집중한다. 회전은 같은 조건의 결과가 있으면 보충, 없으면 향후 과제로 둔다.

기본적으로 아래 세 문서만 읽는다. 과거 배치 목록·재개 로그·옛 원고는 자동으로 읽지 않는다.

| 읽는 순서 | 파일 | 내용 |
|---|---|---|
| 논문 PDF | [영문 v2](pdf/v2.pdf) · [한국어 v2](pdf/v2_ko.pdf) | 로컬 생성 PDF. 보충은 `pdf/v2_supp.pdf`, `pdf/v2_supp_ko.pdf`. 이전 v1 보존 |
| 영문 원고 | [manuscript.tex](manuscript.tex) · [보충](supplement.tex) | PPCF용 LaTeX 본문·보충. B152까지 감사 수치 자동 생성 |
| 한국어 열람본 | [manuscript_ko.tex](manuscript_ko.tex) · [보충](supplement_ko.tex) | 영문판과 같은 감사 수치·표·그림을 사용한 한국어판 |
| 결과 확인 | [RESULTS.md](RESULTS.md) | 완료된 정확도·구간·처리 시간, 예시 그림 |
| 개선 실험 | [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) | V3 원인 분석 → 표적 수정 → 같은 조건의 재검증 |
| 다음 작업 | [NEXT.md](NEXT.md) | 논문 완성에 필요한 최소 확인 |
| 독립 평가 | [PPCF 검토](review/ppcf_20261207.md) | 동결 본문·보충 PDF만 받은 독립 평가. 공식 심사 결정이 아님 |
| 방법 작성 시 | [METHODS.md](METHODS.md) | 입력·표적·모델·검증·서술 계약 |
| 데이터 위치 확인 시 | [DATA.md](DATA.md) | 실제 로컬 폴더 구조와 옛 경로 호환 실행 |

출처나 재현을 확인할 때만 [SOURCES.md](SOURCES.md)를 열고 필요한 파일 한두 개를 따라간다. 결과 문서는 `py docs/paper/build_results.py`로 검증된 집계 JSON에서 생성한다.

영문 원고는 `py docs/paper/build_latex.py`, 한국어는 `py docs/paper/build_korean.py`로 생성한다. LaTeX 본문·보충을 컴파일한 최종본은 `pdf/`에 버전별로 보존한다. 문장 원본과 중간 Markdown은 재생성용이다. `manuscript_provenance.json`은 감사 수치·원천 해시를 보존한다. 생성기는 새 학습·추론·채점·재표집을 하지 않는다. 저자·소속·연구비는 확인 후 추가한다.

## 본문에 남길 내용

- 문제: CES가 현재 방전에서 입력되지 않는 조건의 Ti 추정.
- 방법 및 대조: TCN, fast-only 부스팅, RTCAKENN식 센서 결합 적용판. LSTM·EpICL은 압축 비교로 모두 보고한다.
- 결과: 네 검증 설계, 군집 구간, 연속 운용의 시간별 오차와 방전별 분포.
- 실행 가능성: 측정된 단일 질의 지연과 전체 실시간 파이프라인의 남은 검증을 구분한다.
- 한계: 실제 결측 위치의 정답 부재, CES 보고값의 산포, 실패 구간, 내부 검증 자료 재사용.

새 알고리즘이나 새 물리 법칙을 전제하지 않는다. 보유 센서·시간 정보가 이 측정선의 추정에 제공하는 정량적 기여를 결과가 허용하는 범위에서 설명한다.

## 원고 상태

`manuscript.tex`는 무CES Ti 시나리오와 센서 시간정보·모달리티 기여 중심의 현재 초안이다. B148–B152 완료·감사 결과를 통합했고, 미보고 B153과 별도 검증은 보충 S6에 구분했다. 기존 `archive/legacy_docs/paper/ppcf/`의 LaTeX/PDF는 과거 과제의 보관 초안이다.

과거 문서가 필요할 때만 [보관 색인](../../archive/research_history/README.md)을 연다. 과거 문서의 RUNNING/QUEUED 표시는 현재 실행 지시나 상태가 아니다.
