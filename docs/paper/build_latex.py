"""Build publication-style LaTeX from the audited manuscript composition.

No fitting or scientific scoring occurs here. Generated .tex files are the
author-facing paper; Markdown remains an internal composition source.
"""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def escape(s):
    s = s.translate(str.maketrans({'−': '-', '–': '--', '—': '---',
                                 '≥': r'$\geq$', '≤': r'$\leq$',
                                 '×': r'$\times$', 'α': r'$\alpha$'}))
    return ''.join({'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
                    '_': r'\_', '{': r'\{', '}': r'\}',
                    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
                    '\\': r'\textbackslash{}'}.get(c, c) for c in s)


def inline(s):
    if s.startswith('**Interval colours:**'):
        return (r'\textbf{Interval colours:} '
                r'\textcolor{effectneg}{negative throughout}; '
                r'\textcolor{effectpos}{positive throughout}; '
                r'\textcolor{effectzero}{includes zero}.')
    if s.startswith('**구간 색상:**'):
        return (r'\textbf{구간 색상:} '
                r'\textcolor{effectneg}{구간 전체 음수}; '
                r'\textcolor{effectpos}{구간 전체 양수}; '
                r'\textcolor{effectzero}{0 포함}.')
    protected = []

    def keep(match):
        protected.append(match[0])
        return f'ZZMATH{len(protected)-1}ZZ'

    s = re.sub(r'\\\(.*?\\\)', keep, s)
    # Protect links before escaping; labels are escaped separately.
    links = []

    def link(m):
        links.append(r'\href{' + m[2].replace('%', r'\%') + '}{' + escape(m[1]) + '}')
        return f'ZZLINK{len(links)-1}ZZ'

    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, s)
    s = escape(s)
    s = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', s)
    s = re.sub(r'(?<!\*)\*([^*]+)\*', r'\\emph{\1}', s)
    s = re.sub(r'`([^`]+)`', r'\\texttt{\1}', s)
    for i, v in enumerate(protected):
        s = s.replace(f'ZZMATH{i}ZZ', v)
    for i, v in enumerate(links):
        s = s.replace(f'ZZLINK{i}ZZ', v)
    return s


def table_cell(s):
    flag=re.search(r';\s*(excludes zero|includes zero|yes|no|0 배제|0 포함)\s*$',s)
    if not flag:return inline(s)
    core=s[:flag.start()]
    bounds=re.findall(r'\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]',core)
    assert bounds,'Missing interval for colour-coded contrast'
    lo,hi=map(float,bounds[-1]);excluded=flag[1] in ('excludes zero','yes','0 배제')
    assert excluded==(hi<0 or lo>0),'Rounded interval conflicts with zero status'
    color='effectneg' if hi<0 else 'effectpos' if lo>0 else 'effectzero'
    return r'\textcolor{'+color+'}{'+inline(core)+'}'


def keep_small_tables(text):
    pattern=(r'(?P<caption>\\textbf\{(?:Table |표 )[^\n]*\n\s*)?'
             r'(?P<style>\{\\small\\setlength\{\\tabcolsep\}\{2pt\})'
             r'\\begin\{longtable\}(?P<spec>[^\n]+)\n\\toprule\n'
             r'(?P<header>[^\n]+)\n\\midrule\\endfirsthead\n\\toprule\n'
             r'[^\n]+\n\\midrule\\endhead\n\\bottomrule\\endfoot\n'
             r'(?P<body>.*?)\\end\{longtable\}\}')
    def box(m):
        if m['body'].count(r'\\')>10:return m[0]
        return (r'\par\medskip\noindent\begin{minipage}{\linewidth}'+'\n'+(m['caption'] or '')
                +m['style']+r'\begin{tabular}'+m['spec']+'\n'+r'\toprule'+'\n'+m['header']+'\n'
                +r'\midrule'+'\n'+m['body']+r'\bottomrule\end{tabular}}\end{minipage}\par'+'\n')
    return re.sub(pattern,box,text,flags=re.DOTALL)


PREAMBLE = r'''\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=24mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,longtable,array,lscape}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\definecolor{sectionblue}{RGB}{23,54,78}
\definecolor{effectneg}{HTML}{00796B}
\definecolor{effectpos}{HTML}{B5472B}
\definecolor{effectzero}{HTML}{626A73}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.22}
\newcommand{\papertitle}[1]{{\LARGE\bfseries\color{sectionblue}#1\par}\vspace{8pt}}
\begin{document}
'''


def render(source, destination):
    lines = source.read_text(encoding='utf8').splitlines()
    out = [PREAMBLE]
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == r'\[':
            block = [s]
            i += 1
            while lines[i].strip() != r'\]':
                block.append(lines[i])
                i += 1
            block.append(r'\]')
            out.append('\n'.join(block))
        elif s.startswith('# '):
            out.append(r'\papertitle{' + inline(s[2:]) + '}')
            out.append(r'{\small Research manuscript prepared for Plasma Physics and Controlled Fusion.}\par')
        elif s.startswith('## '):
            heading = re.sub(r'^\d+\.\s*', '', s[3:])
            if heading in ('References','참고문헌') or heading.startswith('S5.'):
                out.append(r'\clearpage')
            if heading == 'Abstract':
                out.append(r'\section*{Abstract}')
            elif heading in ('References', 'Data availability') or heading.startswith('S'):
                out.append(r'\section*{' + inline(heading) + '}')
            else:
                out.append(r'\section{' + inline(heading) + '}')
        elif s.startswith('### '):
            heading = re.sub(r'^\d+\.\d+\.\s*', '', s[4:])
            command = r'\subsection*{' if re.match(r'^S\d', heading) else r'\subsection{'
            out.append(command + inline(heading) + '}')
        elif s.startswith('!['):
            m = re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)', s)
            image = (source.parent/m[2]).resolve().relative_to(HERE.parents[1]).as_posix()
            graphic = (r'\begin{center}\includegraphics[width=\linewidth,height=.72\textheight,keepaspectratio]{'
                       + image + r'}\end{center}')
            j = i+1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and re.match(r'\*\*(?:Figure|그림) ', lines[j].strip()):
                out.append(r'\par\medskip\noindent\begin{minipage}{\linewidth}'+'\n'+graphic+'\n'
                           +r'{\small '+inline(lines[j].strip())+r'}\end{minipage}\par')
                i = j
            else:
                out.append(graphic)
        elif s.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+', c) for c in cells):
                    rows.append(cells)
                i += 1
            i -= 1
            if rows[0][-1] in ('Interval','구간') and all(r[-1] in ('excludes zero','includes zero','0 배제','0 포함') for r in rows[1:]):
                rows=[r[:-1] if j==0 else r[:-2]+[r[-2]+'; '+r[-1]] for j,r in enumerate(rows)]
            n = len(rows[0])
            transposed = len(rows) == 5 and n > 5
            if transposed:
                support = any(c in ('TRAIN files', 'TRAIN 파일') for c in rows[0])
                first = ('자료 항목' if rows[0][0]=='설계' else 'Support measure') if support else 'Estimator / interval'
                rows = [[first]+[r[0] for r in rows[1:]]] + [
                    [rows[0][j]]+[r[j] for r in rows[1:]] for j in range(1,n)]
                n = len(rows[0])
            landscape = n > 5
            if landscape:
                out.append(r'\begin{landscape}\pdfpageattr{/Rotate 90}')
            total = (240 if landscape else 162) - 1.42*(n-1)
            widths = [12] + [(total-12)/(n-1)]*(n-1)
            if n == 4 and rows[0][0] in {'Interval', '구간'} and 'eV' in rows[0][-1]:
                widths = [total*.39, total*.17, total*.21, total*.23]
            if n == 4 and rows[0][0] in {'Lag and metric', '간격·지표'}:
                widths = [total*.24, total*.12, total*.27, total*.37]
            if n == 3 and rows[0][0] in {'Input support', '입력 지지집합'}:
                widths = [total*.30, total*.38, total*.32]
            if n == 2:
                widths = [total*.52,total*.48]
            if transposed:
                widths = [34] + [(total-34)/(n-1)]*(n-1)
            # Long route names and scientific-question columns need more room.
            if rows[0][0] == 'Scientific question':
                widths = [total*49/162, total*53/162, total*60/162]
            elif rows[0][0] in ('Stage','단계') and n==5:
                widths = [25,48,25,25,total-123]
            elif rows[0][0] in ('Estimator', '추정기') and n == 3:
                widths = [32, (total-32)/2, (total-32)/2]
            elif rows[0][0] in ('Estimator','추정기') and n == 4:
                widths = [50,48,(total-98)/2,(total-98)/2]
            elif rows[0][0] in ('Condition','조건') and n == 3:
                widths = [55,28,total-83]
            elif rows[0][0] in ('Contrast','대조') and n == 3:
                widths = [60,(total-60)/2,(total-60)/2]
            elif rows[0][1] == 'Route':
                widths = [12, 47]+[(total-59)/(n-2)]*(n-2)
            spec = '@{}' + ''.join(r'>{\raggedright\arraybackslash}p{' + f'{w:.2f}mm' + '}' for w in widths) + '@{}'
            out.append(r'{\small\setlength{\tabcolsep}{2pt}\begin{longtable}{'+spec+'}')
            header = ' & '.join(r'\textbf{'+inline(c)+'}' for c in rows[0]) + r' \\'
            out += [r'\toprule', header, r'\midrule\endfirsthead', r'\toprule', header,
                    r'\midrule\endhead', r'\bottomrule\endfoot']
            for row in rows[1:]:
                assert len(row) == n
                out.append(' & '.join(table_cell(c) for c in row) + r' \\')
            out.append(r'\end{longtable}}')
            if landscape:
                out.append(r'\end{landscape}\pdfpageattr{}')
        elif s:
            out.append(inline(s) + '\n')
        else:
            out.append('')
        i += 1
    out.append(r'\end{document}')
    destination.write_text(keep_small_tables('\n'.join(out)+'\n'), encoding='utf8')


def main():
    import build_manuscript
    build_manuscript.main()
    for stem in ('manuscript', 'supplement'):
        render(HERE/(stem+'.md'), HERE/(stem+'.tex'))
    provenance = HERE/'manuscript_provenance.json'
    record = json.loads(provenance.read_text(encoding='utf8'))
    record['author_facing_format'] = 'LaTeX; article layout, main and supplementary files'
    record['latex_sha256'] = {n: hashlib.sha256((HERE/n).read_bytes()).hexdigest()
                             for n in ('manuscript.tex', 'supplement.tex', 'build_latex.py')}
    provenance.write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    print('Generated manuscript.tex and supplement.tex from audited sources')


if __name__ == '__main__':
    main()
