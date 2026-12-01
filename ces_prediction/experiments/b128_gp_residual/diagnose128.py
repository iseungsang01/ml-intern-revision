"""B128 part (a): exploratory post-hoc CPU TRAIN/VAL diagnostic; no fitting, no TEST.

Scores the B117 direct LSTM, the B119 anchor LSTM (V1_r2_k0 only), GP+fast (TX) and the causal GP (all four
units) on the identical B112 common TRAIN and VAL supports of the seven rules, checks the VAL reproductions,
and writes the branch quantity G_direct of PREREGISTRATION_B128.md section 3.
"""
import os
INCOMING_CUDA_VISIBLE_DEVICES = os.environ.get('CUDA_VISIBLE_DEVICES')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '2'
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common128 as C
sys.path.insert(0, str(C.HERE.parent / 'b119_anchor_lstm'))

import torch
import data116 as D
import train116 as T
import models116 as M116
import models119 as M119
import data128 as A

torch.set_num_threads(2)

PAPER = C.ROOT / 'docs/paper'
DIAG = C.OUT / 'diagnostic'
LSTM_UNIT = 'V1_r2_k0'
METHODS = ('B117_direct_lstm', 'B119_anchor_lstm', 'GP_fast_TX', 'causal_GP')
LSTM_METHODS = METHODS[:2]
B117_BEST = C.ROOT / 'data/.b117_focused/fits/U0_lstm_s1701/best.npz'
B119_BEST = C.ROOT / 'data/.b119/fits/U0_anchor_lstm_s1701/best.npz'
HEARTBEAT_SECONDS = 30


def utc():
    return datetime.now(timezone.utc).isoformat()


def find_values(value, key):
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key:
                found.append(v)
            found.extend(find_values(v, key))
    elif isinstance(value, list):
        for v in value:
            found.extend(find_values(v, key))
    return found


def expected_hashes():
    comparison = C.read(PAPER / 'b119_comparison.json')
    b117_audit = C.read(PAPER / 'b117_audit.json')
    b119_audit = C.read(PAPER / 'b119_audit.json')
    b117 = comparison['inputs']['inherited']['B117_best_sha256']
    assert b117_audit['recovery_checkpoint']['best_sha256'] == b117, 'B117 best hash records disagree'
    b119 = comparison['fixed_checkpoint']['anchor_best_sha256']
    listed = find_values(b119_audit, 'fits/U0_anchor_lstm_s1701/best.npz')
    assert listed and all(v == b119 for v in listed), 'B119 best hash records disagree'
    return {'B117_direct_lstm': b117, 'B119_anchor_lstm': b119}


def load_model(method, expected):
    path = B117_BEST if method == 'B117_direct_lstm' else B119_BEST
    if not path.is_file():
        raise FileNotFoundError('Missing checkpoint: ' + str(path))
    assert C.sha(path) == expected, 'Checkpoint hash mismatch: ' + method
    model = M116.make_model('lstm', C.SEED) if method == 'B117_direct_lstm' else M119.make_model('anchor_lstm', C.SEED)
    weights = C.npz(path)
    model.load_state_dict({k.removeprefix('model.'): torch.as_tensor(v) for k, v in weights.items()})
    return model.eval(), {'path': path.relative_to(C.ROOT).as_posix(), 'sha256': expected}


def readable_npz(path):
    try:
        return C.npz(path)
    except (FileNotFoundError, PermissionError):
        return None


class Heartbeat:
    """Writes a progress line at least every 30 s while one long item runs."""

    def __init__(self, phase, fields):
        self.phase, self.fields = phase, dict(fields)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.start = time.monotonic()

    def run(self):
        while not self.stop.wait(HEARTBEAT_SECONDS):
            C.progress(self.phase, heartbeat=True, item_elapsed_s=time.monotonic() - self.start, **self.fields)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        return False


class Tracker:
    def __init__(self, total):
        self.total, self.done, self.rows = total, 0, 0
        self.start = time.monotonic()

    def fields(self, method, unit, split, rule):
        elapsed = time.monotonic() - self.start
        return {'method': method, 'unit': unit, 'split': split, 'rule': rule,
                'items': str(self.done) + '/' + str(self.total), 'rows_scored': self.rows,
                'elapsed_s': elapsed, 'eta_s': C.eta_seconds(self.done, self.total, elapsed)}

    def finish(self, method, unit, split, rule, rows, mse):
        self.done += 1
        self.rows += int(rows)
        C.progress('diagnostic_item', mse_eV2=mse, n=int(rows), **self.fields(method, unit, split, rule))


def score(truth, prediction):
    truth, prediction = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    assert truth.shape == prediction.shape and len(truth) and np.isfinite(prediction).all()
    return float(np.mean((prediction - truth) ** 2)), int(len(truth))


def write_prediction(method, unit, split, rule, idx, prediction, files):
    path = DIAG / (method + '_' + unit + '_' + split + '_' + rule + '.npz')
    C.atomic_npz(path, {'idx': np.asarray(idx, dtype=np.int64), 'prediction': np.asarray(prediction, dtype=np.float64)})
    files[path.relative_to(C.OUT).as_posix()] = C.sha(path)


def lstm_items(method, expected, tracker, results, checks, files):
    model, checkpoint = load_model(method, expected[method])
    prepared = D.load_prepared(LSTM_UNIT)
    stats = prepared['identity']['stats']
    with torch.no_grad():
        for split in A.SPLITS:
            for rule in C.TRAIN_RULES:
                fields = tracker.fields(method, LSTM_UNIT, split, rule)
                with Heartbeat('diagnostic_running', fields):
                    support = D.common_row_support(LSTM_UNIT, rule, split)
                    prediction = T.predict_rows(model, prepared[split][rule], support, stats, 'cpu')
                mse, n = score(support['truth'], prediction)
                results[method][LSTM_UNIT][split][rule] = {'mse_eV2': mse, 'n': n}
                write_prediction(method, LSTM_UNIT, split, rule, support['idx'], prediction, files)
                if split == 'val':
                    checks[method][rule] = val_check(method, rule, support, prediction, mse)
                tracker.finish(method, LSTM_UNIT, split, rule, n, mse)
    return checkpoint


PREDICTION_ATOL_EV, PREDICTION_RTOL, MSE_RTOL = .05, 1e-4, 1e-4
STORED_VAL = {'B117_direct_lstm': (C.ROOT / 'data/.b117_focused', 'b117_audit.json'),
              'B119_anchor_lstm': (C.ROOT / 'data/.b119', 'b119_audit.json')}


def reference_by_rule(method):
    if method == 'B117_direct_lstm':
        return C.read(PAPER / 'b117_training.json')['focused']['best_val_by_rule']
    return C.read(PAPER / 'b119_comparison.json')['learning']['anchor_B119']['best_val_by_rule']


def reference_mean(method):
    if method == 'B117_direct_lstm':
        return float(C.read(PAPER / 'b117_training.json')['focused']['best_val_mse_eV2'])
    return float(C.read(PAPER / 'b119_comparison.json')['learning']['anchor_B119']['best_val_mse_eV2'])


def val_check(method, rule, support, prediction, mse):
    """Registered gate: stored predictions (when readable) at atol 0.05 eV / rtol 1e-4, and MSE at rtol 1e-4."""
    ref = float(reference_by_rule(method)[rule])
    assert np.isclose(mse, ref, rtol=MSE_RTOL, atol=0), method + ' VAL MSE not reproduced: ' + rule
    record = {'reference_eV2': ref, 'abs_diff_eV2': abs(mse - ref), 'rel_diff': abs(mse - ref) / abs(ref),
              'mse_rtol': MSE_RTOL, 'stored_predictions_readable': False}
    folder, audit_name = STORED_VAL[method]
    rel = 'val/' + LSTM_UNIT + '_' + rule + '.npz'
    path = folder / rel
    stored = readable_npz(path)
    if stored is not None:
        listed = find_values(C.read(PAPER / audit_name), rel) if method == 'B119_anchor_lstm' else []
        if listed:
            assert all(v == C.sha(path) for v in listed), method + ' stored VAL hash mismatch: ' + rel
        assert np.array_equal(stored['idx'], support['idx']), method + ' stored VAL rows differ: ' + rule
        difference = np.abs(prediction - stored['prediction'])
        assert np.allclose(prediction, stored['prediction'], atol=PREDICTION_ATOL_EV, rtol=PREDICTION_RTOL), \
            method + ' VAL predictions not reproduced: ' + rule
        record.update({'stored_predictions_readable': True, 'file': path.relative_to(C.ROOT).as_posix(),
                       'file_sha256': C.sha(path), 'hash_listed_in_audit': bool(listed),
                       'max_abs_eV': float(difference.max()),
                       'max_rel': float(np.max(difference / np.maximum(np.abs(stored['prediction']), 1e-12))),
                       'atol_eV': PREDICTION_ATOL_EV, 'rtol': PREDICTION_RTOL})
    return record


def mean_check(method, results):
    value = float(np.mean([results[method][LSTM_UNIT]['val'][r]['mse_eV2'] for r in C.TRAIN_RULES]))
    ref = reference_mean(method)
    assert np.isclose(value, ref, rtol=MSE_RTOL, atol=0), method + ' seven-rule VAL mean not reproduced'
    return {'reference_eV2': ref, 'value_eV2': value, 'abs_diff_eV2': abs(value - ref),
            'rel_diff': abs(value - ref) / abs(ref), 'mse_rtol': MSE_RTOL}


def tree_items(unit, tracker, results, checks, gp_diff, files):
    """TX and causal GP items of one design, rule by rule, with the anchors of each rule built while its causal GP
    is cached (data128._matrices holds one rule), so each causal GP is computed once per design."""
    parts = {}
    for rule in C.TRAIN_RULES:
        for split in A.SPLITS:
            fields = tracker.fields('GP_fast_TX', unit, split, rule)
            with Heartbeat('diagnostic_running', fields):
                support = D.common_row_support(unit, rule, split)
                rows = A.tx_predictions(unit, rule, split)
                tx = A.align(rows['idx'], rows['tx'], support, rows['truth'])
                gp = A.align(rows['idx'], rows['gp'], support, rows['truth'])
            if rows['reproduction'] is not None:
                checks['GP_fast_TX'][unit + '/' + rule] = rows['reproduction']
            finite = np.isfinite(support['gp'])
            gp_diff[unit + '/' + split + '/' + rule] = {
                'compared_rows': int(finite.sum()),
                'max_abs_eV': float(np.max(np.abs(gp[finite] - support['gp'][finite]))) if finite.any() else None}
            for method, prediction in (('GP_fast_TX', tx), ('causal_GP', gp)):
                mse, n = score(support['truth'], prediction)
                results[method][unit][split][rule] = {'mse_eV2': mse, 'n': n}
                write_prediction(method, unit, split, rule, support['idx'], prediction, files)
                tracker.finish(method, unit, split, rule, n, mse)
        fields = tracker.fields('anchors', unit, '-', rule)
        with Heartbeat('diagnostic_running', fields):
            parts[rule] = A.rule_anchors(unit, rule)
    return parts


def summarize(results):
    means, ratios = {}, {}
    for method, by_unit in results.items():
        for unit, by_split in by_unit.items():
            if not all(len(by_split[s]) == len(C.TRAIN_RULES) for s in A.SPLITS):
                continue
            m = {s: float(np.mean([by_split[s][r]['mse_eV2'] for r in C.TRAIN_RULES])) for s in A.SPLITS}
            means.setdefault(method, {})[unit] = {'train_seven_rule_mean_eV2': m['train'],
                                                  'val_seven_rule_mean_eV2': m['val']}
            ratios.setdefault(method, {})[unit] = m['train'] / m['val']
    return means, ratios


def designs():
    return {unit: {method: ('RUN' if method not in LSTM_METHODS or unit == LSTM_UNIT else 'NOT RUN (no checkpoint)')
                   for method in METHODS} for unit in C.UNITS}


def markdown(z):
    lines = ['# B128 part (a): TRAIN/VAL diagnostic (exploratory, post-hoc)', '',
             'Generated by `ces_prediction/experiments/b128_gp_residual/diagnose128.py` from `data/.b128/diagnostic.json`; '
             'do not edit by hand. Registration: `ces_prediction/experiments/PREREGISTRATION_B128.md` section 2.', '',
             '- Exploratory and post-hoc: the B117 and B119 results had been read before this diagnostic was registered.',
             '- TRAIN scores are in-sample for every fitted method: the trees and the LSTMs were fitted on these rows.',
             '- Fixed weights, eval mode, CPU, no fitting, no TEST rows. Descriptive only; no interval.',
             '- Rows: B112 common support of each split and rule; every method is scored on the same rows.', '',
             '## Four validation designs (none primary)', '',
             '| design | ' + ' | '.join(METHODS) + ' |', '|---|' + '---|' * len(METHODS)]
    for unit, row in z['designs'].items():
        lines.append('| ' + unit + ' | ' + ' | '.join(row[m] for m in METHODS) + ' |')
    lines += ['', '## Seven-rule mean MSE and ratio G = TRAIN / VAL', '',
              '| method | design | TRAIN mean MSE (eV^2) | VAL mean MSE (eV^2) | G |', '|---|---|---|---|---|']
    for method in METHODS:
        for unit in C.UNITS:
            if unit in z['seven_rule_means'].get(method, {}):
                m = z['seven_rule_means'][method][unit]
                lines.append('| %s | %s | %.1f | %.1f | %.4f |' % (method, unit, m['train_seven_rule_mean_eV2'],
                             m['val_seven_rule_mean_eV2'], z['ratios'][method][unit]))
            else:
                lines.append('| %s | %s | NOT RUN | NOT RUN | NOT RUN |' % (method, unit))
    lines += ['', '## Per-rule MSE (eV^2) and n', '',
              '| method | design | split | ' + ' | '.join(C.TRAIN_RULES) + ' |', '|---|---|---|' + '---|' * len(C.TRAIN_RULES)]
    for method in METHODS:
        for unit in C.UNITS:
            for split in A.SPLITS:
                cells = z['results'][method][unit][split]
                if len(cells) != len(C.TRAIN_RULES):
                    continue
                lines.append('| %s | %s | %s | ' % (method, unit, split) + ' | '.join(
                    '%.1f (n=%d)' % (cells[r]['mse_eV2'], cells[r]['n']) for r in C.TRAIN_RULES) + ' |')
    lines += ['', '## Branch rule (registration section 3)', '',
              '- G_direct (B117 direct LSTM, V1_r2_k0) = %.6f' % z['G_direct'],
              '- Rule: ' + z['branch_rule'],
              '- Branch applied by train128: `' + z['branch'] + '`', '',
              '## Reproduction checks', '',
              '- B117 and B119 VAL: stored V1_r2_k0 VAL predictions, when readable, within atol 0.05 eV and rtol 1e-4; '
              'per-rule MSE and the seven-rule mean against `docs/paper/b117_training.json` (focused) and '
              '`docs/paper/b119_comparison.json` (learning.anchor_B119) within rtol 1e-4; maximum differences recorded.',
              '- GP+fast VAL: stored `{rule}__F__val.npz`, same rows, maximum absolute difference <= 1e-9 eV.', '']
    return '\n'.join(lines)


def main():
    env = C.configure_env()
    sources = C.source_guard()
    for target in (C.OUT / 'diagnostic.json', PAPER / 'b128_diagnostic.json', PAPER / 'b128_diagnostic.md'):
        assert not target.exists(), 'Refusing to overwrite a complete diagnostic: ' + str(target)
    started = time.monotonic()
    expected = expected_hashes()
    total = int(2 * len(A.SPLITS) * len(C.TRAIN_RULES) + 2 * len(C.UNITS) * len(A.SPLITS) * len(C.TRAIN_RULES)
                + len(C.UNITS))
    tracker = Tracker(total)
    C.progress('diagnostic_start', items='0/' + str(total), cuda_visible_devices='-1', threads=2)
    results = {m: {u: {s: {} for s in A.SPLITS} for u in C.UNITS} for m in METHODS}
    checks = {m: {} for m in ('B117_direct_lstm', 'B119_anchor_lstm', 'GP_fast_TX')}
    gp_diff, files, checkpoints, anchors, prepared_sha = {}, {}, {}, {}, {}
    for method in LSTM_METHODS:
        checkpoints[method] = lstm_items(method, expected, tracker, results, checks, files)
        checks[method]['seven_rule_mean'] = mean_check(method, results)
    for unit in C.UNITS:
        parts = tree_items(unit, tracker, results, checks, gp_diff, files)
        fields = tracker.fields('anchors', unit, '-', '-')
        with Heartbeat('diagnostic_running', fields):
            _, receipt = A.anchors(unit, parts=parts)
        prepared_sha[unit] = D.load_prepared(unit)['artifact_sha256']
        anchors[unit] = {'file': 'anchors/' + unit + '.npz', 'sha256': receipt['sha256'],
                         'receipt_sha256': C.sha(A.ANCHORS / (unit + '.json'))}
        tracker.done += 1
        C.progress('diagnostic_item', **tracker.fields('anchors', unit, '-', '-'))
    assert tracker.done == total
    means, ratios = summarize(results)
    g_direct = ratios['B117_direct_lstm'][LSTM_UNIT]
    branch = C.branch_from_ratio(g_direct)
    tree_files = {}
    for unit in C.UNITS:
        folder, done = A.tree_receipt(unit)
        tree_files[unit] = {'complete_json_sha256': C.sha(folder / 'complete.json'),
                            'specialized_F': {r + '__F.joblib': done['files'][r + '__F.joblib'] for r in C.TRAIN_RULES}}
    assert C.same_code(C.source_guard(), sources)
    z = {'batch': 'B128', 'part': 'a', 'label': 'exploratory_post_hoc', 'train_scores_in_sample': True,
         'TEST_accessed': False, 'fits': 0, 'optimizer_updates': 0, 'device': 'cpu', 'threads': 2,
         'cuda_visible_devices': '-1', 'incoming_cuda_visible_devices': INCOMING_CUDA_VISIBLE_DEVICES,
         'env': env, 'sources': sources, 'utc': utc(), 'seconds': time.monotonic() - started,
         'checkpoints': checkpoints, 'tree_inputs': tree_files, 'anchors': anchors,
         'b112_manifest_sha256': C.sha(C.ROOT / 'data/colab_b112/bundle/manifest.json'),
         'prepared_artifact_sha256': prepared_sha,
         'methods': list(METHODS), 'designs': designs(), 'results': results,
         'seven_rule_means': means, 'ratios': ratios, 'reproduction': checks,
         'gp_vs_b112_support_gp_recorded_not_gated': gp_diff,
         'G_direct': g_direct, 'branch': branch,
         'branch_rule': 'G_direct <= 0.80 -> regularized (dropout 0.2 on LSTM hidden output, AdamW weight decay 1e-3); '
                        'otherwise base (no dropout, AdamW weight decay 1e-4)',
         'files': files}
    C.save(C.OUT / 'diagnostic.json', z)
    C.save(PAPER / 'b128_diagnostic.json', z)
    assert C.sha(C.OUT / 'diagnostic.json') == C.sha(PAPER / 'b128_diagnostic.json')
    (PAPER / 'b128_diagnostic.md').write_bytes(markdown(z).encode('utf8'))
    C.progress('diagnostic_complete', items=str(total) + '/' + str(total), G_direct=g_direct, branch=branch,
               elapsed_s=time.monotonic() - started)


if __name__ == '__main__':
    main()
