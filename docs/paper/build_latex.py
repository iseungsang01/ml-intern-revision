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
            out.append(r'\begin{center}\includegraphics[width=\linewidth,height=.72\textheight,keepaspectratio]{'
                       + image + r'}\end{center}')
        elif s.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+', c) for c in cells):
                    rows.append(cells)
                i += 1
            i -= 1
            n = len(rows[0])
            transposed = len(rows) == 5 and n > 5
            if transposed:
                rows = [['Estimator / interval']+[r[0] for r in rows[1:]]] + [
                    [rows[0][j]]+[r[j] for r in rows[1:]] for j in range(1,n)]
                n = len(rows[0])
            landscape = n > 5
            if landscape:
                out.append(r'\begin{landscape}\pdfpageattr{/Rotate 90}')
            total = (240 if landscape else 162) - 1.42*(n-1)
            widths = [12] + [(total-12)/(n-1)]*(n-1)
            if transposed:
                widths = [34] + [(total-34)/(n-1)]*(n-1)
            # Long route names and scientific-question columns need more room.
            if rows[0][0] == 'Scientific question':
                widths = [total*49/162, total*53/162, total*60/162]
            elif rows[0][1] == 'Route':
                widths = [12, 47]+[(total-59)/(n-2)]*(n-2)
            spec = '@{}' + ''.join(r'>{\raggedright\arraybackslash}p{' + f'{w:.2f}mm' + '}' for w in widths) + '@{}'
            out.append(r'{\small\setlength{\tabcolsep}{2pt}\begin{longtable}{'+spec+'}')
            header = ' & '.join(r'\textbf{'+inline(c)+'}' for c in rows[0]) + r' \\'
            out += [r'\toprule', header, r'\midrule\endfirsthead', r'\toprule', header,
                    r'\midrule\endhead', r'\bottomrule\endfoot']
            for row in rows[1:]:
                assert len(row) == n
                out.append(' & '.join(inline(c).replace('; ', r'\newline ') for c in row) + r' \\')
            out.append(r'\end{longtable}}')
            if landscape:
                out.append(r'\end{landscape}\pdfpageattr{}')
        elif s:
            out.append(inline(s) + '\n')
        else:
            out.append('')
        i += 1
    out.append(r'\end{document}')
    destination.write_text('\n'.join(out)+'\n', encoding='utf8')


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
