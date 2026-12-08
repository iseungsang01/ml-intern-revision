"""Korean LaTeX reading edition; reuse the English paper's audited tokens."""
import hashlib
import json
import re
from pathlib import Path

import build_latex

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

PREAMBLE_KO = r'''\documentclass[11pt,a4paper]{article}
\usepackage{fontspec}
\usepackage{kotex}
\setmainfont{Times New Roman}
\setsansfont{Arial}
\setmainhangulfont{Malgun Gothic}
\setsanshangulfont{Malgun Gothic}
\usepackage[a4paper,margin=24mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,longtable,array,lscape}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\definecolor{sectionblue}{RGB}{23,54,78}
\definecolor{effectneg}{HTML}{00796B}
\definecolor{effectpos}{HTML}{B5472B}
\definecolor{effectzero}{HTML}{292D31}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\emergencystretch}{3em}
\linespread{1.12}
\renewcommand{\arraystretch}{1.26}
\newcommand{\papertitle}[1]{\noindent\rule{\linewidth}{0.6pt}\par\vspace{3pt}{\LARGE\bfseries #1\par}\vspace{8pt}}
\begin{document}
'''

LABELS = {
    'Estimator / persistence':'추정기 / persistence','Snapshot MLP':'순간값 MLP',
    'Input support':'입력 지지집합','Large-error / scored rows':'큰 오차 / 채점 행','Large-error rate':'큰 오차 비율',
    'TRAIN-support near':'TRAIN에 가까운 입력','TRAIN-support distant':'TRAIN에서 먼 입력',
    'Removed information':'제거한 정보','Removal MSE change (%)':'제거 후 MSE 변화율 (%)','Past sensor samples':'과거 센서 값',
    'Reference':'기준 모델','Mixture / reference MSE change (%)':'결합 / 기준 MSE 변화율 (%)',
    'History removal - BES removal':'과거 센서 제거 - BES 제거',
    'History removal - ECEI removal':'과거 센서 제거 - ECEI 제거',
    'BES removal - ECEI removal':'BES 제거 - ECEI 제거',
    'Paired removal contrast':'대응 제거 대조',
    'Penalty difference (percentage points)':'제거 손실 차이 (%p)',
    'Setting':'설정','Value':'값','Optimizer':'최적화기',
    'Initial learning rate':'초기 학습률','Cosine learning-rate floor':'Cosine 학습률 하한',
    'Weight decay':'가중치 감쇠','Gradient clipping':'기울기 clipping',
    'Batch size':'배치 크기','Dropout':'Dropout',
    'Candidate epochs':'학습 epoch 후보','Random seeds':'무작위 seed',
    'Parameter-count tolerance':'매개변수 수 허용 차이','Context rows':'문맥 행 수',
    'TCN width':'TCN 폭','TCN kernel size':'TCN 커널 크기','TCN dilations':'TCN 팽창률',
    'Sensor-history TCN': '센서 이력 TCN', 'Current-sensor TCN': '현재 센서 TCN',
    'Control 1: BES/ECEI snapshot': '대조군 1: BES/ECEI 순간값',
    'Control 2: BES/ECEI history summary': '대조군 2: BES/ECEI 이력 요약',
    'Stage': '단계', 'Cohort': '집합', 'Run groups': '군집', 'Labelled shots': '유효 표적 방전', 'Labelled rows': '유효 표적 행', 'F rows': '표적 행',
    'Inner ': '내부 ', 'Final refit': '최종 재학습', 'Locked evaluation': '고정 평가',
    'Chronological TEST': '시간순 TEST', 'Development': '개발 전체',
    'Structure': '구조', 'Parameters': '매개변수',
    'Single recurrent layer; width ': '단일 순환층; 폭 ',
    'Time/feature MLP; width ': '시간·특징 MLP; 폭 ', 'Current-row MLP; width ': '순간값 MLP; 폭 ',
    ' residual blocks; width ': '개 잔차 블록; 폭 ',
    'Estimator': '추정기', 'Initialization': '초기화', 'Temperature-training epochs': '온도 학습 epoch',
    'TRAIN-fitted temporal model': 'TRAIN 시간 모델', 'Random initialization': '무작위 초기화',
    'Representative TCN': '대표 TCN', 'Adapted LSTM': '적응 LSTM',
    ' adaptation': ' 적응', ' additional': ' 추가',
    'TRAIN files': 'TRAIN 파일', 'TRAIN F rows/epoch': 'TRAIN 표적 행/epoch',
    'VAL files': 'VAL 파일', 'Scored VAL rows': 'VAL 채점 행', 'Scored shots': '채점 방전',
    'Clusters': '군집', 'Scalar fusion / TCN': '진단 결합 / TCN',
    '; excludes zero': '; 0 배제', '; includes zero': '; 0 포함',
    '; yes': '; 0 배제', '; no': '; 0 포함',
    'Design': '설계', 'Scored rows': '채점 행', 'Discharges': '방전 수',
    'Resampling clusters': '재표집 군집', 'Earlier LSTM': '초기 LSTM',
    'Continued LSTM': '추가 학습 LSTM', 'Fast-feature boosting': '고속 특징 부스팅',
    'TCN / boosting MSE change': 'TCN / 부스팅 MSE 변화',
    'Interval': '구간', 'Median (ms)': '중앙값 (ms)',
    'excludes zero': '0 배제', 'includes zero': '0 포함',
    'History / snapshot': '이력 / 순간값', 'Both / BES': '결합 / BES',
    'Both / ECEI': '결합 / ECEI', 'Slow / zero-input branch': '느린 상태 / 0 입력 분기',
    'Continued / stored TCN': '추가 학습 / 저장 TCN', 'Mixer / stored TCN': 'Mixer / 저장 TCN',
    'Half TCN-Mixer / TCN': 'Half / TCN', 'Half / Mixer': 'Half / Mixer',
    'Gate / uniform': '게이트 / 균등 평균',
    'Mirnov minus BE NLL': 'Mirnov 추가 NLL 차이', 'BE coverage (%)': 'BE 포함률 (%)',
    'BE+Mirnov coverage (%)': 'BE+Mirnov 포함률 (%)',
    'Offset': '상수 보정', 'Residual readout': '잔차 출력층',
    'Readout + slow state': '출력층 + 느린 상태', 'Balanced readout': '균등 출력층',
    'TRAIN-selected': 'TRAIN 선택',
    'BE width (eV)': 'BE 폭 (eV)', 'BE+Mirnov width (eV)': 'BE+Mirnov 폭 (eV)',
    'Width difference (eV)': '폭 차이 (eV)', 'Ensemble coverage (%)': '앙상블 포함률 (%)',
    'Scientific question': '연구 질문', 'Existing evidence': '기존 근거',
    'Remaining boundary': '남은 검증 범위',
}


def keep_small_tables(text):
    """Keep short Korean tables and their captions on one page."""
    pattern = (r'(?P<caption>\\textbf\{표 [^\n]*\n\s*)?'
               r'(?P<style>\{\\small\\setlength\{\\tabcolsep\}\{2pt\})'
               r'\\begin\{longtable\}(?P<spec>[^\n]+)\n\\toprule\n'
               r'(?P<header>[^\n]+)\n\\midrule\\endfirsthead\n\\toprule\n'
               r'[^\n]+\n\\midrule\\endhead\n\\bottomrule\\endfoot\n'
               r'(?P<body>.*?)\\end\{longtable\}\}')

    def box(m):
        if m['body'].count(r'\\') > 10:
            return m[0]
        return (r'\par\medskip\noindent\begin{minipage}{\linewidth}'+'\n'
                +(m['caption'] or '')+m['style']+r'\begin{tabular}'+m['spec']+'\n'
                +r'\toprule'+'\n'+m['header']+'\n'+r'\midrule'+'\n'+m['body']
                +r'\bottomrule\end{tabular}}\end{minipage}\par'+'\n')

    return re.sub(pattern, box, text, flags=re.DOTALL)


def main():
    original = HERE/'manuscript_provenance.json'
    receipt = json.loads(original.read_text(encoding='utf8'))
    # Ensure the shared numerical composition has not silently become stale.
    for rel, expected in receipt['sources_sha256'].items():
        raw = (ROOT/rel).read_bytes()
        lf = raw.replace(b'\r\n', b'\n')
        assert expected in {hashlib.sha256(x).hexdigest() for x in (raw, lf, lf.replace(b'\n', b'\r\n'))}, rel
    tokens = dict(receipt['generated_tokens'])
    used = {}
    for key, value in tokens.items():
        if key.endswith(('_TABLE','_TABLE_KO')) or key in ('PRIMARY_RESULTS_KO','PRIMARY_DETAILS_KO','PRIMARY_ARCHITECTURE_METRICS','CURRENT_TCN_RESULTS_KO','REFERENCE_RESULTS_KO','PERSISTENCE_RESULTS_KO','SUPPORT_RESULTS_KO'):
            translated = value
            for a, b in LABELS.items():
                translated = translated.replace(a, b)
            # Signs, decimal metric values and interval endpoints are identical.
            metric = r'[-+]?\d+\.\d+'
            assert re.findall(metric, translated) == re.findall(metric, value), key
            tokens[key] = translated.replace('Mean bias (eV)', '평균 편향 (eV)')
    tokens['HORIZON_READING'] = (
        'V1·V2·V4의 시간대별 RMSE 점추정은 단조 증가하지 않는다. V3에서는 후기 TCN 점추정이 크고 '
        '초기 LSTM의 후기 점추정은 더 작다(전체 집계 비교는 표 2). '
        '시간대별 평가 집단이 다르고 구간이 겹치므로 이 집계만으로 누적 표류나 원인을 식별할 수 없다.')
    tokens['CASE_DESCRIPTION'] = tokens['CASE_DESCRIPTION'].replace('discharge', '방전').replace('retained duration', '보존 길이')
    english = (HERE/'manuscript.template.md').read_text(encoding='utf8')
    tokens['REFERENCES_EN'] = english.split('## References\n', 1)[1].strip()
    for stem in ('manuscript', 'supplement'):
        template = HERE/(stem+'_ko.template.md')
        source = template.read_text(encoding='utf8')
        keys = set(re.findall(r'\{\{([A-Z0-9_]+)\}\}', source))
        assert keys <= tokens.keys()
        text = re.sub(r'\{\{([A-Z0-9_]+)\}\}', lambda m: tokens[m[1]], source)
        if stem == 'manuscript':
            from build_manuscript import renumber_references
            text = renumber_references(english, text, '참고문헌')
        assert '{{' not in text
        md = HERE/(stem+'_ko.md')
        tex = HERE/(stem+'_ko.tex')
        md.write_text(text, encoding='utf8')
        build_latex.render(md, tex)
        rendered = tex.read_text(encoding='utf8').replace(build_latex.PREAMBLE, PREAMBLE_KO, 1)
        for heading in ('초록', '자료 이용', '부록 안내', '참고문헌'):
            rendered = rendered.replace(r'\section{'+heading+'}', r'\section*{'+heading+'}')
        rendered = rendered.replace(r'\pdfpageattr{/Rotate 90}', r'\special{pdf:put @thispage << /Rotate 90 >>}')
        rendered = rendered.replace(r'\pdfpageattr{}', '')
        rendered = rendered.replace('Estimator / interval', '모델 / 구간')
        rendered = rendered.replace('Scientific question', '연구 질문').replace('Existing evidence', '기존 근거').replace('Remaining boundary', '남은 검증 범위')
        rendered = keep_small_tables(rendered)
        tex.write_text(rendered, encoding='utf8')
        used[template.name] = hashlib.sha256(template.read_bytes()).hexdigest()
        used[tex.name] = hashlib.sha256(tex.read_bytes()).hexdigest()
    used[Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE/'korean_provenance.json').write_text(json.dumps({
        'scope': 'Korean reading edition of current English paper; no new scientific claims or runs',
        'numeric_source': 'manuscript_provenance.json generated_tokens; all decimal table metrics checked identical',
        'english_provenance_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
        'new_fit_prediction_scoring_or_bootstrap': False,
        'independent_grading_of_translation': 'NOT RUN; existing review concerns the recorded English PDFs only',
        'sha256': used,
    }, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print('Generated Korean manuscript and supplement LaTeX; shared audited numerical tokens')


if __name__ == '__main__':
    main()
