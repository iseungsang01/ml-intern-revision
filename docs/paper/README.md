# 현재 논문 작업

**현재 방전 CES의 초기값·후속 측정 없이 BES/ECEI로 KSTAR 가장자리 Ti를 추정한다.** 본문은 공통 시간순 평가와 조건을 맞춘 정보 기여 대조를 중심으로 구성한다. 회전·온도 되먹임·불확도는 별도 질문이다.

| 문서 | 용도 |
|---|---|
| [연구 주장·하위 실험 트리](research_tree.html) | 질문 → 판별 대조 → 확인 결과 → 남은 검증을 펼쳐 보는 HTML. [생성기](build_research_tree.py)는 검증 JSON을 읽으며, 학습 상태는 생성 시점 스냅샷 |
| [영문 통합본 v16](pdf/v16_full.pdf) · [한국어 통합본 v16](pdf/v16_full_ko.pdf) | 단일 단 합본. 고속 BES의 점예측 분석과 참고문헌 뒤 부록 S1–S5를 포함 |
| [영문 본문](pdf/v16.pdf) · [한국어 본문](pdf/v16_ko.pdf) | 본문·참고문헌 열람용 |
| [영문 부록](pdf/v16_supp.pdf) · [한국어 부록](pdf/v16_supp_ko.pdf) | 부록 열람용. 통합본에도 동일 내용 포함 |
| [방법 계약](METHODS.md) | 공통 시간순 집합, 내부 선택, 처음부터 학습하는 비교 |
| [현재 결과](RESULTS.md) | 검증된 주 평가 상태와 과거 V1–V4 결과를 구분 |
| [주장별 근거](CLAIMS.md) | 각 주장의 정확한 질문·하위 대조·확인된 효과·남은 작동 범위 |
| [TCN 하위 실험과 GP 사례](SUBEXPERIMENTS.md) | 조건별 정보 제거·TCN＋LSTM 평균·전체 GP 참조·그림 두 개 |
| [다음 작업](NEXT.md) | 고정된 실험 완료·검증 후 원고 반영 |
| [원천 색인](SOURCES.md) | 필요한 등록·코드·자료·문헌만 열기 |

본문 문장 원본은 `manuscript.template.md`, 번역은 `manuscript_ko.template.md`다. 부록은 `supplement.template.md`·`supplement_ko.template.md`를 사용한다. `primary155.py`가 고정 프로토콜 JSON과 검증된 결과에서 수치 토큰을 생성한다. 주 평가 보고·검증 파일 중 하나만 있거나 해시가 맞지 않으면 생성은 실패한다.

방법 도식은 `py docs/paper/build_primary_figures.py`, 결과 그림은 [build_baseline_figures.py](build_baseline_figures.py)로 생성한다. 결과 그림과 방전 파형은 로컬 `data/current/figures/paper_baselines/`에 보관한다. 그림 1은 같은 폴더의 저자 제공 원본 `author_diagnostic_layout.png`를 사용한다. 영문은 `py docs/paper/build_latex.py`, 한국어는 `py docs/paper/build_korean.py`로 생성한다. PDF는 `pdf/`에 버전별로 보존한다.

새 방법론의 핵심은 같은 후기 방전에서 비교하는 하나의 평가 경계, 개발 내부의 공통 종료점 선택, 무작위 초기화·매개변수 규모·질의/업데이트 예산의 일치다. 최종 결합은 같은 개발 집합의 seed 평균이며 과거 V1–V4 모델 평균과 다르다. 기존 캠페인의 재검증을 독립 캠페인 검증으로 부르지 않는다.

고속 BES 피크 시각 대조 그림은 [build_native_bes_figure.py](build_native_bes_figure.py)로 생성한다. 검증된 로컬 B171·B172·B174 결과는 `py docs/paper/build_research_tree.py`를 실행하면 연구 트리의 추정 정확도 절에 표시된다.

고속 BES의 99% 목표 구간 그림은 [별도 분석 생성기](build_bes_p99_figure.py)에 보존한다. 재현된 B175 점예측 수치만 영문·국문 본문에 반영한다.

고정 배수 허용범위 그림은 검증된 B177 결과에서 [build_bes_tolerance_figure.py](build_bes_tolerance_figure.py)로 생성한다.

급상승 파형 사례는 검증된 B184 결과에 사례가 있을 때만 [build_rise_case_figure.py](build_rise_case_figure.py)로 생성한다.

첫 CES 한 점의 경과 시간별 효과는 검증된 B186 결과에서 [build_one_ces_figure.py](build_one_ces_figure.py)로 생성한다.

시간순 평가의 #32027 파형은 B185의 저장 예측을 대조해 [build_rolling_case_figure.py](build_rolling_case_figure.py)로 생성한다.

고속 원자료의 학습·평가 수와 시계열 결과 문장은 [rolling_paper_results.py](rolling_paper_results.py)가 검증된 B185 집계와 파형 자료에서 생성한다.

[#32097 고속 BES 그림](build_native_peak_case.py)은 저장 예측과 두 채점 시각 직전의 BES 원파형을 대조한다.
