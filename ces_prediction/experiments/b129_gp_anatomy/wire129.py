"""B129 wiring: inserts the B129 status paragraphs and the wiring-table row into README.md, HANDOVER.md and
ces_prediction/experiments/README.md.

    py ces_prediction/experiments/b129_gp_anatomy/wire129.py --prepare [--check]
    py ces_prediction/experiments/b129_gp_anatomy/wire129.py --complete [--check]

Safety: writes only when `git diff --quiet HEAD -- README.md HANDOVER.md ces_prediction/experiments/README.md`
succeeds (the three files equal HEAD, so every other session's paragraphs, such as B128, B125 or B127, are already
committed). When they differ it prints the diff stat and the added status-paragraph lines and stops, without naming a
cause it cannot know. Idempotent (a marker already
present -> no change). Keeps each file's newline bytes and BOM state. --check prints what would change and writes
nothing. --complete refuses unless both result json exist and docs/paper/b129_lead_checks.md has no FAIL, and it
replaces 'Not yet run.' in the B129 PREPARED paragraph by a pointer to the COMPLETE paragraph.
"""
import argparse
import codecs
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common129 as C  # noqa: E402

FILES = ('README.md', 'HANDOVER.md', 'ces_prediction/experiments/README.md')
EXPERIMENTS_ANCHOR = '# Experiment batches'
TABLE_HEADER = '| 실행 경로 | 읽는 것 → 만드는 것 | 사용처 |'
MARK_PREPARED = 'B129 PREPARED'
MARK_COMPLETE = 'B129 COMPLETE'
NOT_RUN = 'Not yet run.'
RUN_DONE = 'Run: see the B129 COMPLETE paragraph.'

PARAGRAPH_PREPARED = (
    'B129 PREPARED (2026-11-30): author asked why other models (for example the LSTM) do not reach below GP+fast '
    '(TX), explained through how the causal-GP posterior mean is formed, and whether something can do better. '
    'CPU only, stored results only, no new fit, no TEST constructed or scored, exploratory (the rows were read '
    'before). `ces_prediction/experiments/PREREGISTRATION_B129.md` -> `b129_gp_anatomy/` common129 (paths, '
    'registered constants, pinned CES_* env, progress, shot-cluster bootstrap helpers) -> gpw129 (causal-GP mean '
    'written as weights on the visible values; pred = H + R_c + S_c + Q_c) -> kernel_dt129 (Part K: B126 Matern 5/2 '
    'and 3/2+5/2 sum vs Matern 3/2 skill by dt bin from data/.b126/kernel_errors_val.npz, statements K1-K4; '
    'docs/paper/b129_kernel_dt.json) -> anatomy129 (Part A: replay of the stored causal GP on the stored B105 VAL '
    'rows of V1_r2_k0, V2_s1_k0, V3_q3, V4a and seven rules, weights and decomposition, hindsight grid oracle as a '
    'descriptive bound, deterministic causal variants of the GP mean (prior mean = last value, ordinary kriging, '
    'each fixed grid point; none selected), stored TX residuals, statements C1-C6 (C5/C6 judged on D10 and D300), '
    'and a descriptive LSTM table without judgement (stored B119 anchor and B117 direct LSTM VAL predictions of '
    'V1_r2_k0 from data/.b119/val and data/.b117_focused/val, rows mapped through data/colab_b111/private_map.json '
    'and gated against the stored TX rows; V2_s1_k0, V3_q3, V4a NOT RUN); '
    'docs/paper/b129_anatomy.json; cache data/.b129/) -> '
    'report129 (docs/paper/b129_gp_anatomy.md, generated) -> lead_checks/verify129 (independent recomputation; '
    'docs/paper/b129_lead_checks.md); wire129 writes these lines. Tests: tests/test_b129_gp_anatomy.py. Live '
    'status: data/.b129/progress.json, data/.b129/events.jsonl. Author plan and run commands: '
    'docs/paper/b129_plan.md. ' + NOT_RUN)

PARAGRAPH_COMPLETE = (
    'B129 COMPLETE: run by the author outside the sandbox on CPU with the registered CES_* env set explicitly '
    '(`ces_prediction/experiments/PREREGISTRATION_B129.md`). Outputs docs/paper/b129_kernel_dt.json '
    '(kernel_dt129.py), docs/paper/b129_anatomy.json (anatomy129.py), docs/paper/b129_gp_anatomy.md (report129.py, '
    'generated, not hand-edited) and docs/paper/b129_lead_checks.md (lead_checks/verify129.py, no failing check). '
    'Exploratory, VAL only, no TEST constructed or scored; Part K validation designs NOT RUN, Part A all four '
    'designs reported, none primary; the descriptive LSTM table V1_r2_k0 only, V2_s1_k0, V3_q3, V4a NOT RUN. '
    'Point estimates, 95% intervals and statuses only in the json/md. Plan: '
    'docs/paper/b129_plan.md.')

WIRING_ROW = (
    '| `b129_gp_anatomy/{common129,gpw129,kernel_dt129,anatomy129,report129,wire129}.py`, '
    '`b129_gp_anatomy/lead_checks/verify129.py` | `PREREGISTRATION_B129.md` + `data/.b126/kernel_errors_val.npz`, '
    '`docs/paper/b126_kernel.json` (Part K) and `data/.b105/trees/{unit}/{rule}__F__val.npz`, '
    '`data/.b75/inputs/{rule}.npz`, `data/.b73/rows.npz`, `data/.b73/grid.npz`, `data/.b119/val/V1_r2_k0_{rule}.npz`, '
    '`data/.b117_focused/val/V1_r2_k0_{rule}.npz`, `data/colab_b111/private_map.json` (Part A) → kernel contrasts by dt '
    'bin (K1-K4); causal-GP weights, decomposition, grid oracle, deterministic mean variants (prior mean = last '
    'value, ordinary kriging, each fixed grid point; none selected), TX vs GP residuals by input stratum, '
    'statements C1-C6 (C5/C6 on D10 and D300), descriptive LSTM vs TX vs GP table on V1_r2_k0 → generated report and '
    'independent recomputation | `data/.b129/`; `docs/paper/b129_plan.md`, `b129_kernel_dt.json`, '
    '`b129_anatomy.json`, `b129_gp_anatomy.md`, `b129_lead_checks.md`; `tests/test_b129_gp_anatomy.py` |')


def newline_of(text):
    return '\r\n' if '\r\n' in text else '\n'


def insert_paragraph(text, anchor_line, paragraph, marker=None):
    """Insert `paragraph` as its own block right after the line equal to `anchor_line`. No change if `marker`
    (default: the paragraph itself) is already in the text. The text's newline style is kept."""
    if (marker or paragraph) in text:
        return text
    nl = newline_of(text)
    lines = text.split(nl)
    if anchor_line not in lines:
        raise SystemExit('FATAL: anchor line not found: %s' % ascii(anchor_line))
    i = lines.index(anchor_line)
    block = ['', paragraph]
    if i + 1 < len(lines) and lines[i + 1] != '':
        block.append('')
    return nl.join(lines[:i + 1] + block + lines[i + 1:])


def insert_row(text, header_line, row):
    """Insert a table row right after the separator line that follows `header_line`; no change if present."""
    if row in text:
        return text
    nl = newline_of(text)
    lines = text.split(nl)
    if header_line not in lines:
        raise SystemExit('FATAL: table header not found: %s' % ascii(header_line))
    i = lines.index(header_line)
    if i + 1 >= len(lines) or not lines[i + 1].startswith('|---'):
        raise SystemExit('FATAL: no separator line after the table header')
    return nl.join(lines[:i + 2] + [row] + lines[i + 2:])


def mark_prepared_run(text):
    """In the line of the B129 PREPARED paragraph only, replace 'Not yet run.' by the pointer to the COMPLETE
    paragraph. No change if the paragraph is absent or already marked. The text's newline style is kept."""
    nl = newline_of(text)
    lines = text.split(nl)
    out = [ln.replace(NOT_RUN, RUN_DONE) if (MARK_PREPARED in ln and NOT_RUN in ln) else ln for ln in lines]
    return nl.join(out)


def read_text(path):
    data = Path(path).read_bytes()
    bom = data.startswith(codecs.BOM_UTF8)
    return (data[len(codecs.BOM_UTF8):] if bom else data).decode('utf-8'), bom


def write_text(path, text, bom):
    Path(path).write_bytes((codecs.BOM_UTF8 if bom else b'') + text.encode('utf-8'))


def first_line(text):
    return text.split(newline_of(text))[0]


def new_texts(mode):
    paragraph, marker = ((PARAGRAPH_PREPARED, MARK_PREPARED) if mode == 'prepare'
                         else (PARAGRAPH_COMPLETE, MARK_COMPLETE))
    out = {}
    for rel in FILES:
        text, bom = read_text(C.ROOT / rel)
        anchor = EXPERIMENTS_ANCHOR if rel.startswith('ces_prediction/') else first_line(text)
        new = insert_paragraph(text, anchor, paragraph, marker)
        if rel == 'README.md' and mode == 'prepare':
            new = insert_row(new, TABLE_HEADER, WIRING_ROW)
        if mode == 'complete':
            new = mark_prepared_run(new)
        out[rel] = (text, new, bom)
    return out


def git_equal_head():
    done = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *FILES], cwd=C.ROOT)
    if done.returncode not in (0, 1):
        raise SystemExit('FATAL: git diff failed (code %d)' % done.returncode)
    return done.returncode == 0


def uncommitted_paragraphs():
    """ASCII lines describing what differs from HEAD in the three files: the diff stat and the first 100 characters
    of every added line that starts a status paragraph (for example 'B128 PREPARED', 'B127 CUDA2 PREPARED'), so the
    session that wrote them can be identified instead of being guessed."""
    stat = subprocess.run(['git', 'diff', '--stat', 'HEAD', '--', *FILES], cwd=C.ROOT, capture_output=True)
    diff = subprocess.run(['git', 'diff', '-U0', 'HEAD', '--', *FILES], cwd=C.ROOT, capture_output=True)
    out = [ln for ln in stat.stdout.decode('utf-8', 'replace').splitlines() if ln.strip()]
    current = None
    for ln in diff.stdout.decode('utf-8', 'replace').splitlines():
        if ln.startswith('+++ '):
            current = ln[6:] if ln.startswith('+++ b/') else ln[4:]
        elif ln.startswith('+') and not ln.startswith('+++') and ln[1:2] == 'B' and ln[2:3].isdigit():
            out.append('  added in %s: %s' % (current, ln[1:101]))
    return [ln.encode('ascii', 'replace').decode('ascii') for ln in out]


def complete_ready():
    for p in (C.KDT_JSON, C.ANA_JSON, C.CHECKS_MD):
        if not p.is_file():
            raise SystemExit('FATAL: --complete needs %s' % ascii(str(p.relative_to(C.ROOT))))
    if 'FAIL' in C.CHECKS_MD.read_text(encoding='utf-8'):
        raise SystemExit('FATAL: docs/paper/b129_lead_checks.md reports a failing check; refusing --complete')


def main(argv=None):
    ap = argparse.ArgumentParser(description='B129 wiring of README.md, HANDOVER.md, experiments/README.md')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--complete', action='store_true')
    ap.add_argument('--check', action='store_true', help='print what would change, write nothing')
    args = ap.parse_args(argv)
    m = 'prepare' if args.prepare else 'complete'
    if m == 'complete':
        complete_ready()
    clean = git_equal_head()
    texts = new_texts(m)
    changed = [rel for rel, (old, new, _) in texts.items() if old != new]
    if args.check:
        print('B129 wire129 --%s --check: files equal HEAD: %s' % (m, 'yes' if clean else 'no'))
        for rel in FILES:
            print('  %s: %s' % (rel, 'would change' if rel in changed else 'no change'))
        if not clean:
            for ln in uncommitted_paragraphs():
                print(ln)
        return 0
    if not clean:
        for ln in uncommitted_paragraphs():
            print(ln)
        raise SystemExit('FATAL: README.md, HANDOVER.md or ces_prediction/experiments/README.md differ from HEAD '
                         '(diff listed above). The uncommitted lines belong to the session that wrote them (for '
                         'example the B128 registration, a B125 or B127 status paragraph, or another batch); have '
                         'them committed there, then rerun wire129.py. wire129.py does not commit or discard them.')
    for rel in changed:
        old, new, bom = texts[rel]
        write_text(C.ROOT / rel, new, bom)
        print('B129 wire129: updated %s' % rel)
    if not changed:
        print('B129 wire129: nothing to change (markers already present)')
    return 0


if __name__ == '__main__':
    main()
