"""B128 independent CPU audit: receipts, history/scheduler/stop arithmetic, NumPy LSTM replay, statements R1-R3 and M.

Does not import models128, train128, train116 or models116. The replay is a float64 functional LSTM (gate order i, f, g,
o as torch.nn.LSTM; LayerNorm eps 1e-5; exact erf GELU) plus the causal GP anchor. Statements use a paired 20,000-draw
shot-cluster bootstrap (PREREGISTRATION_B128.md section 7). TRAIN/VAL only; no TEST row is constructed or scored.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '2'
import hashlib
import json
import math
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common128 as C

ATOL, RTOL = .05, 1e-4
DRAWS, BOOT_SEED, CHUNK = 20000, 20261201, 500
HIDDEN = 64
LR0, FACTOR, PATIENCE, MIN_LR, THRESHOLD = 1e-3, .5, 3, 1e-5, 1e-4
PAPER = C.ROOT / 'docs/paper'
COMPARATORS = {'R1': 'GP_fast_TX', 'R2': 'causal_GP'}
R3_COMPARATORS = ('B117_direct_lstm', 'B119_anchor_lstm')
R3_UNIT = 'V1_r2_k0'


# ---------------------------------------------------------------- pure functions (tests import these)

def _erf(x):
    try:
        from scipy.special import erf
        return erf(x)
    except ImportError:
        return np.vectorize(math.erf, otypes=[np.float64])(x)


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def layer_norm(x, weight, bias, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_delta(weights, x):
    """Float64 functional LSTM + readout. weights: 'model.'-prefixed (or bare) state arrays; x (B, T, 35)."""
    p = {k.removeprefix('model.'): np.asarray(v, dtype=np.float64) for k, v in weights.items()}
    x = np.asarray(x, dtype=np.float64)
    w_ih, w_hh = p['recurrent.weight_ih_l0'], p['recurrent.weight_hh_l0']
    bias = p['recurrent.bias_ih_l0'] + p['recurrent.bias_hh_l0']
    n = w_hh.shape[1]
    h, c = np.zeros((x.shape[0], n)), np.zeros((x.shape[0], n))
    xw = x @ w_ih.T + bias
    out = np.empty(x.shape[:2])
    for t in range(x.shape[1]):
        gates = xw[:, t] + h @ w_hh.T
        i, f, g, o = (gates[:, k * n:(k + 1) * n] for k in range(4))
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
        v = layer_norm(h, p['readout.0.weight'], p['readout.0.bias'])
        v = gelu(v @ p['readout.1.weight'].T + p['readout.1.bias'])
        out[:, t] = (v @ p['readout.3.weight'].T + p['readout.3.bias'])[:, 0]
    return out


def scheduler_lrs(scores):
    """ReduceLROnPlateau(mode min, threshold 1e-4 rel, patience 3, factor 0.5, min_lr 1e-5, eps 1e-8, cooldown 0)."""
    best, bad, lr, used, following = float('inf'), 0, LR0, [], []
    for score in scores:
        used.append(lr)
        if score < best * (1 - THRESHOLD):
            best, bad = score, 0
        else:
            bad += 1
        if bad > PATIENCE:
            proposed = max(lr * FACTOR, MIN_LR)
            if lr - proposed > 1e-8:
                lr = proposed
            bad = 0
        following.append(lr)
    return used, following, best, bad


def stop_arithmetic(scores, lrs_used):
    """Independent restatement of the B117/B119 stop rule: min 50 epochs, 10 epochs at lr <= 1e-5, 20 since 0.999."""
    reference, last, streak, out = float('inf'), 0, 0, []
    for epoch, (score, lr) in enumerate(zip(scores, lrs_used), 1):
        if score < reference * .999:
            reference, last = score, epoch
        streak = streak + 1 if lr <= 1e-5 else 0
        out.append((reference, last, streak, epoch - last, epoch >= 50 and streak >= 10 and epoch - last >= 20))
    return out


def paired_bootstrap(cells, seed, draws=DRAWS, chunk=CHUNK, max_generated=None):
    """Relative change 100*(cand/ref - 1) of the equal-weight rule-mean MSE; one cluster resample per draw for all rules.

    cells: list of (cluster ids, squared error candidate, squared error reference), one per rule. A draw in which
    any rule receives no row is rejected and redrawn, as in the B116/B118 audits; the rejections are counted and
    the function stops once more than 100 * draws draws were generated (registration section 7).
    """
    clusters = np.unique(np.concatenate([np.asarray(c[0]) for c in cells]))
    nc = len(clusters)
    limit = 100 * int(draws) if max_generated is None else int(max_generated)
    sums = []
    for cluster, se_c, se_r in cells:
        pos = np.searchsorted(clusters, np.asarray(cluster))
        sums.append((np.bincount(pos, np.asarray(se_c, dtype=np.float64), nc),
                     np.bincount(pos, np.asarray(se_r, dtype=np.float64), nc),
                     np.bincount(pos, minlength=nc).astype(np.float64)))
    cand = np.mean([sc.sum() / n.sum() for sc, _, n in sums])
    ref = np.mean([sr.sum() / n.sum() for _, sr, n in sums])
    point = 100.0 * (cand / ref - 1.0)
    rng = np.random.default_rng(int(seed))
    values, accepted, generated, rejected = [], 0, 0, 0
    while accepted < draws:
        m = min(chunk, draws - accepted)
        picks = rng.integers(0, nc, size=(m, nc)) + np.arange(m)[:, None] * nc
        weight = np.bincount(picks.ravel(), minlength=m * nc).reshape(m, nc).astype(np.float64)
        denominators = np.column_stack([weight @ n for _, _, n in sums])
        keep = (denominators > 0).all(axis=1)
        generated += m
        rejected += int((~keep).sum())
        assert generated <= limit, 'Bootstrap rejected too many draws (a rule covers too few clusters)'
        if not keep.any():
            continue
        w = weight[keep]
        c_mean = sum((w @ sc) / denominators[keep, i] for i, (sc, _, _) in enumerate(sums))
        r_mean = sum((w @ sr) / denominators[keep, i] for i, (_, sr, _) in enumerate(sums))
        values.append(100.0 * (c_mean / r_mean - 1.0))
        accepted += int(keep.sum())
    values = np.concatenate(values)
    assert values.shape == (draws,) and np.isfinite(values).all()
    lo, hi = (float(v) for v in np.percentile(values, [2.5, 97.5]))
    reading = 'lower_error_established' if hi < 0 else 'higher_error_established' if lo > 0 else 'no_difference_established'
    return {'point_percent': float(point), 'ci95_percent': [lo, hi], 'excludes_zero': bool(lo > 0 or hi < 0),
            'reading': reading, 'candidate_mse_eV2': float(cand), 'reference_mse_eV2': float(ref),
            'clusters': int(nc), 'draws': int(draws), 'generated': int(generated),
            'zero_support_redraws': int(rejected), 'seed': int(seed)}


def design_label(unit, status):
    """Design name with the M label of section 7: a non-converged fit is written '<design> (not converged)'."""
    assert status[unit] in ('CONVERGED', 'SAFETY_CAPPED_NOT_CONVERGED'), 'Unknown fit status: ' + unit
    return unit if status[unit] == 'CONVERGED' else unit + ' (not converged)'


def paper_sentence(r1, status):
    """Registered sentence of section 7 from the R1 statements (dict unit -> statement) and the M labels
    (dict unit -> CONVERGED or SAFETY_CAPPED_NOT_CONVERGED) of the four designs."""
    lower = [u for u in C.UNITS if r1[u]['reading'] == 'lower_error_established']
    name = {u: design_label(u, status) for u in C.UNITS}
    numbers = '; '.join(name[u] + ' ' + fmt_statement(r1[u]) for u in C.UNITS)
    if len(lower) == len(C.UNITS):
        return ('On reused validation rows, a recurrent residual on the causal GP changed GP+fast MSE by '
                + numbers + ' in each of four designs; the comparison remains exploratory.')
    if lower:
        rest = [u for u in C.UNITS if u not in lower]
        return ('On reused validation rows, a recurrent residual on the causal GP established a lower error than '
                'GP+fast in ' + ', '.join(name[u] for u in lower) + ' and did not in '
                + ', '.join(name[u] for u in rest) + ' (' + numbers + '); the comparison remains exploratory.')
    capped = [u for u in C.UNITS if status[u] != 'CONVERGED']
    return ('A recurrent residual on the causal GP did not establish a lower error than GP+fast in any of the four '
            'designs' + (' (not converged: ' + ', '.join(capped) + ')' if capped else '')
            + ' under the evaluated causal contract; matched refits on an untouched campaign with repeated '
            'seeds would test whether this holds.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------- data checks

def checked(folder, files):
    for rel, expected in files.items():
        assert C.sha(Path(folder) / rel) == expected, 'Hash mismatch: ' + rel


def py_sources(sources):
    return {k: v for k, v in sources.items() if k.endswith('.py')}


def diagnostic():
    path = C.OUT / 'diagnostic.json'
    digest_ = C.sha(path)
    assert digest_ == C.sha(PAPER / 'b128_diagnostic.json')
    z = C.read(path)
    assert not z['TEST_accessed'] and z['fits'] == 0
    checked(C.OUT, z['files'])
    m = z['seven_rule_means']['B117_direct_lstm'][R3_UNIT]
    g = m['train_seven_rule_mean_eV2'] / m['val_seven_rule_mean_eV2']
    assert math.isclose(g, z['G_direct'], rel_tol=1e-12) and C.branch_from_ratio(g) == z['branch']
    return z, digest_


def history_checks(unit, history, params, prepared, val_counts):
    import data116 as D
    assert 1 <= len(history) == params['completed_epochs'] <= C.MAX_EPOCHS
    scores = [h['seven_rule_mean_mse'] for h in history]
    assert np.isfinite(scores).all()
    assert params['best_epoch'] == int(np.argmin(scores)) + 1 and params['best_val_mse'] == min(scores)
    used, following, sched_best, sched_bad = scheduler_lrs(scores)
    keys = sorted((int(s['fidx']), int(s['segment'])) for s in prepared['train'][C.TRAIN_RULES[0]])
    elapsed = 0.0
    for epoch, h in enumerate(history, 1):
        assert h['epoch'] == epoch and set(h['val']) == set(C.TRAIN_RULES)
        for rule in C.TRAIN_RULES:
            v = h['val'][rule]
            assert v['count'] == val_counts[rule] and np.isclose(v['mse'], v['sse'] / v['count'], rtol=1e-12)
        assert np.isclose(h['seven_rule_mean_mse'], np.mean([h['val'][r]['mse'] for r in C.TRAIN_RULES]), rtol=1e-14)
        assert np.isclose(h['lr_used'], used[epoch - 1], rtol=0, atol=1e-14)
        assert np.isclose(h['lr_next'], following[epoch - 1], rtol=0, atol=1e-14)
        assert h['best_epoch'] == int(np.argmin(scores[:epoch])) + 1
        assert h['updates'] > 0 and h['train_count'] > 0
        assert np.isclose(h['train_normalized_mse'], h['train_normalized_sse'] / h['train_count'], rtol=1e-14)
        assert elapsed <= h['elapsed_seconds']
        elapsed = h['elapsed_seconds']
        rng = np.random.default_rng([C.SEED, epoch, zlib.crc32(unit.encode())])
        choices = rng.integers(0, len(C.TRAIN_RULES), len(keys))
        assert h['assignment_sha256'] == digest([(f, s, C.TRAIN_RULES[int(i)]) for (f, s), i in zip(keys, choices)])
    tracking = stop_arithmetic(scores, [h['lr_used'] for h in history])
    for h, (reference, last, streak, since, _) in zip(history, tracking):
        assert (h['significant_best'], h['last_significant_epoch'], h['low_lr_streak'],
                h['epochs_since_significant']) == (reference, last, streak, since)
    first = [i for i, t in enumerate(tracking, 1) if t[4]]
    assert not first or first[0] == len(history), 'Fit continued after the stop rule fired'
    converged = params['converged']
    assert params['status'] == ('CONVERGED' if converged else 'SAFETY_CAPPED_NOT_CONVERGED')
    if converged:
        assert tracking[-1][4] and params['stop_reason'] == 'registered_statistical_stop'
    else:
        assert params['stop_reason'] in ('max_epochs_safety', 'wall_safety', 'wall_safety_incomplete_epoch',
                                         'wall_safety_incomplete_validation', 'wall_safety_after_complete_validation')
        assert len(history) == C.MAX_EPOCHS or params['actual_seconds'] >= params['budget_seconds'] - 1e-6
    assert params['total_updates'] == sum(h['updates'] for h in history) + params['discarded_partial_updates']
    return {'epochs': len(history), 'converged': converged, 'status': params['status'],
            'scheduler_best': sched_best, 'scheduler_bad_epochs': sched_bad,
            'stop_rule_first_epoch': first[0] if first else None}


def recovery_checks(folder, history, params, branch):
    import torch
    torch.set_num_threads(2)
    latest = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=False)
    assert latest['epoch'] == len(history) and latest['next_epoch'] == len(history) + 1 and latest['validated']
    assert latest['history'] == history and latest['history_sha256'] == C.sha(folder / 'history.json')
    assert latest['best_epoch'] == params['best_epoch'] and latest['best_val_mse'] == params['best_val_mse']
    weights = C.npz(folder / 'best.npz')
    assert set(latest['best_model_state']) == set(weights)
    for key, value in weights.items():
        assert np.array_equal(np.asarray(latest['best_model_state'][key]), value)
    recovery = C.read(folder / 'recovery.json')
    for key, name in (('latest_sha256', 'latest.pt'), ('best_sha256', 'best.npz'), ('history_sha256', 'history.json')):
        assert recovery[key] == C.sha(folder / name)
    updates = sum(h['updates'] for h in history)
    assert latest['global_updates'] == updates
    group = latest['optimizer']['param_groups'][0]
    assert group['lr'] == history[-1]['lr_next'] and group['weight_decay'] == branch['weight_decay']
    for state in latest['optimizer']['state'].values():
        assert int(state['step']) == updates
    _, _, best, bad = scheduler_lrs([h['seven_rule_mean_mse'] for h in history])
    scheduler = latest['scheduler']
    assert scheduler['last_epoch'] == len(history) and scheduler['best'] == best and scheduler['num_bad_epochs'] == bad
    assert scheduler['patience'] == PATIENCE and scheduler['factor'] == FACTOR and scheduler['min_lrs'] == [MIN_LR]
    return {'latest_sha256': C.sha(folder / 'latest.pt'), 'best_sha256': C.sha(folder / 'best.npz'),
            'validated_updates': updates}


def initial_weights_check(weights, smoke):
    assert set(weights) == set(smoke)
    for key, value in weights.items():
        if key in ('model.readout.3.weight', 'model.readout.3.bias'):
            assert np.count_nonzero(value) == 0
        else:
            assert np.array_equal(value, smoke[key]), 'Non-head initialization differs: ' + key


def qualification_check(sources):
    q = C.read(C.OUT / 'qualify.json')
    assert q['all_pass'] and q['optimizer_updates'] == 0 and not q['TEST_accessed']
    assert py_sources(q['sources']) == py_sources(sources)
    checked(C.OUT, q['files'])
    smoke = C.npz(C.ROOT / 'data/.b117_focused/smoke/weights.npz')
    assert C.sha(C.ROOT / 'data/.b117_focused/smoke/weights.npz') == q['smoke_weights_sha256']
    weights = C.npz(C.OUT / 'qualify/weights.npz')
    initial_weights_check(weights, smoke)
    prefix = C.npz(C.OUT / 'qualify/prefix.npz')
    assert np.array_equal(prefix['pred'], prefix['anchor']), 'Initialized output differs from the anchor'
    delta = lstm_delta(weights, prefix['x'])
    assert np.count_nonzero(delta) == 0
    return {'all_pass': True, 'qualify_sha256': C.sha(C.OUT / 'qualify.json'), 'rows': int(prefix['mask'].size)}


def replay_rule(unit, rule, weights, prepared, anchors, exported):
    import data116 as D
    import data128 as A
    support = D.common_row_support(unit, rule, 'val')
    for key in ('idx', 'truth', 'cluster', 'discharge'):
        assert np.array_equal(exported[key], support[key]), unit + '/' + rule + '/' + key
    stats = prepared['identity']['stats']
    mu, sd = float(stats['ti_mu']), float(stats['ti_sd'])
    segments = prepared['val'][rule]
    ids, values, raw = [], [], []
    for start, batch in zip(range(0, len(segments), 16), D.batches(segments, 'cpu', batch_size=16)):
        chosen = segments[start:start + 16]
        assert batch['fidx'] == [int(s['fidx']) for s in chosen]
        anchor_eV = np.full(tuple(batch['y'].shape), np.nan)
        for j, s in enumerate(chosen):
            a = anchors[A.anchor_key('val', rule, s['fidx'], s['segment'])]
            anchor_eV[j, :len(a)] = a
        finite = np.isfinite(anchor_eV)
        anchor = np.where(finite, (np.where(finite, anchor_eV, 0.0) - mu) / sd, 0.0)
        prediction = anchor + lstm_delta(weights, batch['x'].numpy())
        anon = D.anonymous_indices(batch['gi'].numpy())
        take = batch['mask'].numpy() & np.isin(anon, support['idx'])
        assert finite[take].all()
        ids.extend(anon[take].tolist())
        values.extend((prediction[take] * sd + mu).tolist())
        raw.extend(anchor_eV[take].tolist())
    ids, values, raw = np.asarray(ids), np.asarray(values), np.asarray(raw)
    order = np.argsort(ids)
    assert np.array_equal(ids[order], np.sort(support['idx']))
    pos = np.searchsorted(ids[order], support['idx'])
    independent, anchor_eV = values[order][pos], raw[order][pos]
    saved = exported['prediction']
    assert np.allclose(independent, saved, atol=ATOL, rtol=RTOL), unit + '/' + rule + ': NumPy replay differs'
    assert np.array_equal(anchor_eV, exported['anchor_eV']), unit + '/' + rule + ': exported anchor differs'
    return support, {'rows': int(len(saved)), 'max_abs_eV': float(np.max(np.abs(independent - saved))),
                     'independent_mse_eV2': float(np.mean((independent - support['truth']) ** 2)),
                     'saved_mse_eV2': float(np.mean((saved - support['truth']) ** 2)), 'atol_eV': ATOL, 'rtol': RTOL}


def comparator(method, unit, rule, z, support):
    rel = 'diagnostic/' + method + '_' + unit + '_val_' + rule + '.npz'
    assert C.sha(C.OUT / rel) == z['files'][rel], 'Diagnostic file hash: ' + rel
    arr = C.npz(C.OUT / rel)
    assert np.array_equal(arr['idx'], support['idx']), 'Diagnostic rows differ: ' + rel
    return arr['prediction']


def audit_unit(unit, z, diag_sha, sources, branch):
    import data116 as D
    import data128 as A
    started = time.monotonic()
    folder = C.OUT / 'fits' / unit
    complete = C.read(C.OUT / ('fit_complete_' + unit + '.json'))
    assert complete['all_pass'] and complete['production_fits'] == 1 and not complete['TEST_accessed']
    assert complete['diagnostic_sha256'] == diag_sha and complete['branch'] == branch['branch']
    assert py_sources(complete['sources']) == py_sources(sources)
    checked(C.OUT, complete['files'])
    params, history = C.read(folder / 'params.json'), C.read(folder / 'history.json')
    assert C.sha(folder / 'params.json') == complete['params_sha256']
    assert params['dropout'] == branch['dropout'] and params['optimizer']['weight_decay'] == branch['weight_decay']
    assert params['env'] == C.ENV and not params['TEST_accessed']
    prepared = D.load_prepared(unit)
    assert params['prepared_artifact_sha256'] == prepared['artifact_sha256']
    anchors, receipt = A.anchors(unit)
    assert receipt['sha256'] == params['anchor_receipt_sha256'] == z['anchors'][unit]['sha256']
    val_counts = {r: int(len(D.common_row_support(unit, r, 'val')['idx'])) for r in C.TRAIN_RULES}
    assert params['val_support_rows'] == val_counts
    tracking = history_checks(unit, history, params, prepared, val_counts)
    recovery = recovery_checks(folder, history, params, branch)
    weights = C.npz(folder / 'best.npz')
    replay, cells, gp_checks = {}, {k: [] for k in ('R1', 'R2', *R3_COMPARATORS)}, {}
    for rule in C.TRAIN_RULES:
        C.progress('audit_replay', unit=unit, rule=rule, elapsed_s=time.monotonic() - started)
        rel = 'val/' + unit + '_' + rule + '.npz'
        exported = C.npz(C.OUT / rel)
        support, replay[rule] = replay_rule(unit, rule, weights, prepared, anchors, exported)
        target = history[params['best_epoch'] - 1]['val'][rule]['mse']
        assert np.isclose(replay[rule]['saved_mse_eV2'], target, rtol=1e-6), 'Exported VAL MSE differs: ' + rule
        se = (exported['prediction'] - support['truth']) ** 2
        tx = comparator('GP_fast_TX', unit, rule, z, support)
        rows = A.tx_predictions(unit, rule, 'val')
        recomputed = A.align(rows['idx'], rows['tx'], support, rows['truth'])
        assert np.max(np.abs(recomputed - tx)) <= 1e-9, 'TX VAL recomputation differs: ' + unit + '/' + rule
        gp = comparator('causal_GP', unit, rule, z, support)
        gp_checks[rule] = float(np.max(np.abs(gp - exported['anchor_eV'])))
        assert gp_checks[rule] <= 1e-6, 'Anchor differs from the causal GP comparator: ' + rule
        cells['R1'].append((support['cluster'], se, (tx - support['truth']) ** 2))
        cells['R2'].append((support['cluster'], se, (gp - support['truth']) ** 2))
        if unit == R3_UNIT:
            for method in R3_COMPARATORS:
                other = comparator(method, unit, rule, z, support)
                cells[method].append((support['cluster'], se, (other - support['truth']) ** 2))
    mean = float(np.mean([replay[r]['saved_mse_eV2'] for r in C.TRAIN_RULES]))
    assert np.isclose(mean, params['best_val_mse'], rtol=1e-6)
    seed = BOOT_SEED + C.UNITS.index(unit)
    statements = {key: paired_bootstrap(cells[key], seed) for key in ('R1', 'R2')}
    if unit == R3_UNIT:
        statements['R3'] = {method: paired_bootstrap(cells[method], seed) for method in R3_COMPARATORS}
    else:
        statements['R3'] = 'NOT RUN (no comparator checkpoints)'
    statements['M'] = params['status']
    return {'all_pass': True, 'status': params['status'], 'stop_reason': params['stop_reason'],
            'best_epoch': params['best_epoch'], 'completed_epochs': params['completed_epochs'],
            'best_val_mse_eV2': params['best_val_mse'], 'history': tracking, 'recovery': recovery,
            'replay': replay, 'anchor_vs_causal_GP_max_abs_eV': gp_checks, 'statements': statements,
            'bootstrap_seed': seed, 'seconds': time.monotonic() - started}


def fmt_statement(s):
    return '%+.2f %% [%+.2f, %+.2f] (%s)' % (s['point_percent'], s['ci95_percent'][0], s['ci95_percent'][1],
                                             'zero excluded' if s['excludes_zero'] else 'zero not excluded')


def markdown(result):
    lines = ['# B128 part (b): GP-anchored residual LSTM (TRAIN/VAL only, exploratory)', '',
             'Generated by `ces_prediction/experiments/b128_gp_residual/audit128.py` from `data/.b128/audit.json`; '
             'do not edit by hand. Registration: `ces_prediction/experiments/PREREGISTRATION_B128.md`.', '',
             '- Branch: `%s` (G_direct = %.6f, dropout %.1f, AdamW weight decay %g).' % (
                 result['branch']['branch'], result['branch']['G_direct'], result['branch']['dropout'],
                 result['branch']['weight_decay']),
             '- Relative change = 100 * (MSE_GP-residual-LSTM / MSE_reference - 1) of the equal-weight seven-rule '
             'physical VAL MSE on the B112 common VAL support; paired 20,000-draw shot-cluster bootstrap 95 % interval.',
             '- VAL was used for checkpoint selection; the comparisons are exploratory. Intervals condition on the fitted '
             'weights and omit retraining and selection uncertainty. No TEST row was constructed or scored.',
             '- All four validation designs are reported; none is primary.', '',
             '| design | M | R1 vs GP+fast | R2 vs causal GP | R3 vs B117 direct | R3 vs B119 anchor |',
             '|---|---|---|---|---|---|']
    for unit in C.UNITS:
        s = result['units'][unit]['statements']
        r3 = s['R3']
        cells = ([fmt_statement(r3[m]) for m in R3_COMPARATORS] if isinstance(r3, dict) else [r3, r3])
        lines.append('| %s | %s | %s | %s | %s | %s |' % (unit, s['M'], fmt_statement(s['R1']),
                     fmt_statement(s['R2']), cells[0], cells[1]))
    redraws = []
    for unit in C.UNITS:
        s = result['units'][unit]['statements']
        found = [('R1', s['R1']), ('R2', s['R2'])]
        if isinstance(s['R3'], dict):
            found += [('R3 ' + m, s['R3'][m]) for m in R3_COMPARATORS]
        redraws.append(unit + ' ' + ', '.join(k + ' ' + str(v['zero_support_redraws']) for k, v in found))
    lines += ['', 'Rejected bootstrap draws with a rule left without rows (redrawn; 20,000 accepted each): '
              + '; '.join(redraws) + '.']
    lines += ['', 'Four-design arithmetic average of the relative change (descriptive, no interval): R1 %+.2f %%, '
              'R2 %+.2f %%.' % (result['four_design_average_percent']['R1'],
                                result['four_design_average_percent']['R2']), '',
              'Paper sentence (registration section 7): ' + result['paper_sentence'], '',
              'Measurement that would overturn a negative result: ' + result['overturn'], '']
    return '\n'.join(lines)


def publication_record(result):
    parts = []
    for unit in C.UNITS:
        s = result['units'][unit]['statements']
        parts.append(unit + ' ' + s['M'] + ': vs GP+fast ' + fmt_statement(s['R1']) + '; vs causal GP '
                     + fmt_statement(s['R2']))
    r3 = result['units'][R3_UNIT]['statements']['R3']
    return ('B128 COMPLETE / independently audited (' + result['utc'][:10] + '): GP-anchored residual LSTM '
            '(seeded B116 LSTM core, zero head, causal GP anchor on the output only), branch `'
            + result['branch']['branch'] + '`, four fits seed 1701, all selected VAL predictions replayed with NumPy. '
            'Relative change of equal-seven-rule VAL MSE, 95 % shot-cluster interval: ' + '; '.join(parts)
            + '; V1_r2_k0 vs B117 direct ' + fmt_statement(r3['B117_direct_lstm']) + ', vs B119 anchor '
            + fmt_statement(r3['B119_anchor_lstm']) + '. Exploratory (VAL reused for selection); no TEST constructed '
            'or scored. Source docs/paper/b128_gp_residual.json/md; diagnostic docs/paper/b128_diagnostic.md.')


def main():
    started = time.time()
    sources = C.source_guard()
    env = C.configure_env()
    assert not (C.OUT / 'audit.json').exists(), 'Audit already complete; never overwritten'
    z, diag_sha = diagnostic()
    branch = {'branch': z['branch'], 'G_direct': z['G_direct'], **C.BRANCHES[z['branch']]}
    qualification = qualification_check(sources)
    units = {}
    for unit in C.UNITS:
        units[unit] = audit_unit(unit, z, diag_sha, sources, branch)
        C.progress('audit_unit_complete', unit=unit, units=str(len(units)) + '/' + str(len(C.UNITS)),
                   elapsed_s=time.time() - started,
                   eta_s=C.eta_seconds(len(units), len(C.UNITS), time.time() - started))
    average = {key: float(np.mean([units[u]['statements'][key]['point_percent'] for u in C.UNITS]))
               for key in ('R1', 'R2')}
    r1 = {u: units[u]['statements']['R1'] for u in C.UNITS}
    lower = [u for u in C.UNITS if r1[u]['reading'] == 'lower_error_established']
    lower_all = len(lower) == len(C.UNITS)
    sentence = paper_sentence(r1, {u: units[u]['statements']['M'] for u in C.UNITS})
    assert py_sources(C.source_guard()) == py_sources(sources)
    result = {'all_pass': True, 'batch': 'B128', 'part': 'b', 'TEST_accessed': False, 'utc': utc(),
              'sources': sources, 'env': env, 'diagnostic_sha256': diag_sha, 'branch': branch,
              'qualification': qualification, 'units': units, 'designs': {u: 'RUN' for u in C.UNITS},
              'primary_design': None, 'four_design_average_percent': average,
              'four_design_average_note': 'descriptive arithmetic mean of the per-design points; no interval',
              'R1_lower_error_in_all_four_designs': lower_all, 'R1_designs_lower_error_established': lower,
              'R2_R3_paper_role': 'table rows only; no registered paper sentence', 'paper_sentence': sentence,
              'overturn': 'matched refits of the GP-residual LSTM and GP+fast on an untouched campaign with '
                          'repeated seeds, scored on identical rows',
              'interval_scope': 'fixed fits and selected checkpoints; VAL reused for selection; exploratory',
              'atol_eV': ATOL, 'rtol': RTOL, 'seconds': time.time() - started}
    result['publication_record'] = publication_record(result)
    C.save(C.OUT / 'audit.json', result)
    C.save(PAPER / 'b128_gp_residual.json', result)
    (PAPER / 'b128_gp_residual.md').write_bytes(markdown(result).encode('utf8'))
    C.progress('audit_complete', all_pass=True, elapsed_s=time.time() - started)


if __name__ == '__main__':
    main()
