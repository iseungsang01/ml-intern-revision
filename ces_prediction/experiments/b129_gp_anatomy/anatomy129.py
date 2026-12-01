"""B129 Part A: anatomy of the causal-GP posterior mean on the stored B105 VAL rows (PREREGISTRATION_B129.md).

CPU only, stored results only: no new fit, no TEST, exploratory (the VAL rows were already used for selection).

Stage 1 (replay, cached in data/.b129/weights_{rule}.npz + receipt json): for each rule the union U of the VAL rows of
the four designs; per file the visible neighbour sets exactly as b75_availability/common75.file_inputs builds them
(stage_inputs.run_rule slicing); per row the frozen predict_gp_causal is recomputed (gate: equal to the stored
inputs G, and the last value and its age equal to the stored H and age, within REPLAY_ATOL_EV) and gpw129 writes the
same mean as weights (gate: weight form and decomposition identity within WEIGHT_ATOL_EV).
Stage 2 (readout per design x rule, VAL rows of that design): errors of the last value H, the causal GP, the stored
GP+fast (TX), the hindsight grid oracle and the deterministic causal mean variants of gpw129.mean_variants (prior mean
= last value, ordinary kriging; on D10 also every one of the 20 grid points as a fixed choice, all reported, none
selected); strata from inputs/estimates only (never from the scored value); statements C1-C6 on rule D10 for each
design, and C5/C6 again on the second judged rule D300 (common129.VARIANT_RULES; json keys C5_D300, C6_D300).
Descriptive LSTM readout (json key 'lstm', no judgement): on V1_r2_k0 (common129.LSTM_UNIT, the only design with
stored LSTM VAL predictions) the stored B119 anchor LSTM and B117 direct LSTM VAL predictions are aligned to the same
rows (row hash, truth, cluster and discharge grouping gated) and their errors set beside TX and the causal GP by input
stratum and on the C1/C3 rows.

    py ces_prediction/experiments/b129_gp_anatomy/anatomy129.py
Output: docs/paper/b129_anatomy.json; cache data/.b129/; progress in data/.b129/progress.json and events.jsonl.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common129 as C  # noqa: E402
import gpw129 as W  # noqa: E402
import baselines_interpolation as BI  # noqa: E402

CASE_CODES = {'gp': 0, 'constant': 1, 'fallback_single': 2, 'fallback_nonfinite': 3, 'no_past': 4, 'no_visible': 5}
CASE_NAMES = {v: k for k, v in CASE_CODES.items()}
NG = len(W.GRID)
NMAX = BI._GP_MAX_SIDE
SCALARS = ('age_ms', 'mu', 'sd', 'H', 'v2', 'ls', 'noise', 'sumw', 'w1', 'w2', 'a', 'b', 'R_c', 'S_c', 'Q_c',
           'identity', 'pred', 'pred_w', 'm_gls', 'pred_hprior', 'pred_ok')
PROGRESS_ROWS = 2000
CODE_FILES = ('ces_prediction/experiments/b129_gp_anatomy/common129.py',
              'ces_prediction/experiments/b129_gp_anatomy/gpw129.py',
              'ces_prediction/experiments/b129_gp_anatomy/anatomy129.py',
              'ces_prediction/baselines_interpolation.py',
              'ces_prediction/experiments/b75_availability/common75.py')


# ------------------------------------------------------------------------------------------ stage 1
def file_weights(tm, ti, seg, rows, rule):
    """Per row of one file: the visible neighbour set of common75.file_inputs (line by line), the frozen
    predict_gp_causal on it, and the gpw129 weights and components on the same set."""
    import common75 as K
    obs = np.flatnonzero(np.isfinite(ti))
    tobs = tm[obs]
    lim, _ = K.limit_stamps(tm, seg, rows, rule)
    n_all = len(tm)
    newblk = np.concatenate(([True], seg[1:] != seg[:-1]))
    first = np.maximum.accumulate(np.where(newblk, np.arange(n_all), 0))
    n = len(rows)
    out = {k: np.full(n, np.nan) for k in SCALARS}
    out['case'] = np.full(n, CASE_CODES['no_visible'], dtype=np.int8)
    out['nvis'] = np.zeros(n, dtype=np.int64)
    out['grid_index'] = np.full(n, -1, dtype=np.int8)
    out['pred_grid'] = np.full((n, NG), np.nan)
    out['nbr'] = np.full((n, NMAX), -1, dtype=np.int64)
    out['w'] = np.full((n, NMAX), np.nan)
    p_all = np.searchsorted(tobs, lim + K.TOL, side='right')
    b_all = np.searchsorted(obs, first[rows], side='left')
    for q in range(n):
        t = int(rows[q])
        p, b = int(p_all[q]), int(b_all[q])
        if p > b and obs[p - 1] >= t:
            raise SystemExit(f'FATAL: a visible value at or after row {t} under {rule}')
        nv = p - b
        out['nvis'][q] = max(nv, 0)
        if nv <= 0:
            continue
        last = obs[p - 1]
        out['age_ms'][q] = (tm[t] - tm[last]) * 1000.0
        g16 = obs[max(p - 16, b):p]
        tt, vv, target = tm[g16], ti[g16], tm[t]
        out['pred'][q] = BI.predict_gp_causal(tt, vv, target)
        cw = W.causal_weights(tt, vv, target)
        case = cw['case']
        pred_form = cw['pred_w'] if case == 'gp' else cw['pred']
        comp = W.components(cw['t'], cw['v'], cw['w'], cw['mu'], pred_form, case=case)
        out['case'][q] = CASE_CODES[case]
        for k in ('mu', 'sd', 'ls', 'noise'):
            out[k][q] = cw[k]
        out['pred_w'][q] = pred_form
        out['grid_index'][q] = cw['grid_index']
        out['pred_grid'][q] = cw['pred_grid']
        k = len(cw['keep'])
        out['nbr'][q, :k] = g16[cw['keep']]
        out['w'][q, :k] = cw['w']
        for key in ('H', 'v2', 'sumw', 'w1', 'w2', 'a', 'b', 'R_c', 'S_c', 'Q_c'):
            out[key][q] = comp[key]
        out['identity'][q] = comp['identity_residual']
        mv = W.mean_variants(cw['t'], cw['v'], cw['w'], cw['u1'], pred_form, case=case)
        for key in ('m_gls', 'pred_hprior', 'pred_ok'):
            out[key][q] = mv[key]
    return out


def _first_violation(diff, tol):
    bad = np.flatnonzero(~(diff <= tol))
    return (int(bad[0]), float(diff[bad[0]])) if len(bad) else None


def _nan_equal_diff(x, ref):
    both_nan = np.isnan(x) & np.isnan(ref)
    return np.where(both_nan, 0.0, np.abs(x - ref))


def replay_gates(res, stored, rule, fidx, rrows):
    """Gates of one file; `stored` holds the stored inputs G, H, age (ms) of the same rows. SystemExit naming rule,
    file, row and difference."""
    pred = res['pred']
    d_rep = _nan_equal_diff(pred, stored['G'])
    for name, d in (('replay of stored G', d_rep), ('stored H', _nan_equal_diff(res['H'], stored['H'])),
                    ('stored age', _nan_equal_diff(res['age_ms'], stored['age']))):
        v = _first_violation(d, C.REPLAY_ATOL_EV)
        if v:
            raise SystemExit('FATAL: %s failed: rule %s file %d R row %d |diff| %.3e'
                             % (name, rule, fidx, int(rrows[v[0]]), v[1]))
    gp = res['case'] == CASE_CODES['gp']
    d_w = np.abs(res['pred_w'] - pred)
    d_id = np.abs(res['identity'])
    gi = res['grid_index'].astype(np.int64)
    sel_pred = np.where(gp, res['pred_grid'][np.arange(len(gp)), np.maximum(gi, 0)], np.nan)
    d_g = np.abs(sel_pred - pred)
    for name, d, tol in (('weight form', d_w, C.WEIGHT_ATOL_EV), ('identity residual', d_id, C.WEIGHT_ATOL_EV),
                         ('selected grid prediction', d_g, C.REPLAY_ATOL_EV)):
        v = _first_violation(np.where(gp, d, 0.0), tol)
        if v:
            raise SystemExit('FATAL: %s gate failed: rule %s file %d R row %d |diff| %.3e eV'
                             % (name, rule, fidx, int(rrows[v[0]]), v[1]))
    return {'max_abs_replay_eV': float(np.max(d_rep)) if len(d_rep) else 0.0,
            'max_abs_H_eV': float(np.max(_nan_equal_diff(res['H'], stored['H']))) if len(d_rep) else 0.0,
            'max_abs_age_ms': float(np.max(_nan_equal_diff(res['age_ms'], stored['age']))) if len(d_rep) else 0.0,
            'max_abs_weight_form_eV': float(np.max(np.where(gp, d_w, 0.0))) if len(gp) else 0.0,
            'max_abs_identity_eV': float(np.max(np.where(gp, d_id, 0.0))) if len(gp) else 0.0}


def stage1(rule, U, R, Gd, stored, receipt_inputs, t0, k_rule):
    """stored = {'G', 'H', 'age'} of data/.b75/inputs/{rule}.npz over the R rows."""
    path = C.OUT / ('weights_%s.npz' % rule)
    rec_path = C.OUT / ('weights_%s.json' % rule)
    if path.exists() and rec_path.exists():
        rec = C.load_json(rec_path)
        if rec.get('inputs') == receipt_inputs and rec.get('sha256') == C.sha256(path):
            with np.load(path, allow_pickle=False) as z:
                cached = {k: z[k].copy() for k in z.files}
            if np.array_equal(cached['U'], U):
                C.progress('A_replay', len(U), len(U), t0, rule=rule, rule_k='%d/%d' % (k_rule, len(C.RULES)),
                           cache='reused')
                return cached, rec['gates']
        C.progress('A_replay', 0, len(U), t0, rule=rule, cache='stale_recompute')
    off, tm, ti, seg = Gd['off'], Gd['time'], Gd['ti'], Gd['seg']
    n = len(U)
    arr = {k: np.full(n, np.nan) for k in SCALARS}
    arr['case'] = np.full(n, CASE_CODES['no_visible'], dtype=np.int8)
    arr['nvis'] = np.zeros(n, dtype=np.int64)
    arr['grid_index'] = np.full(n, -1, dtype=np.int8)
    arr['pred_grid'] = np.full((n, NG), np.nan)
    arr['nbr'] = np.full((n, NMAX), -1, dtype=np.int64)
    arr['w'] = np.full((n, NMAX), np.nan)
    fid_u = R['fidx'][U]
    order = np.argsort(fid_u, kind='stable')
    files, starts = np.unique(fid_u[order], return_index=True)
    bounds = list(starts) + [n]
    gmax = {'max_abs_replay_eV': 0.0, 'max_abs_H_eV': 0.0, 'max_abs_age_ms': 0.0, 'max_abs_weight_form_eV': 0.0,
            'max_abs_identity_eV': 0.0}
    t_rule = time.time()
    done, last_report = 0, 0
    for j, i in enumerate(files):
        m = order[bounds[j]:bounds[j + 1]]                  # positions in U of the rows of file i
        q = U[m]
        a, b = int(off[i]), int(off[i + 1])
        rows = R['grow'][q].astype(np.int64)
        if not np.array_equal(R['gi'][q], a + rows):
            raise SystemExit('FATAL: rows.npz gi != off + grow for file %d' % int(i))
        res = file_weights(tm[a:b], ti[a:b], seg[a:b], rows, rule)
        g = replay_gates(res, {k: stored[k][q] for k in ('G', 'H', 'age')}, rule, int(i), q)
        for k in gmax:
            gmax[k] = max(gmax[k], g[k])
        for k in SCALARS + ('case', 'nvis', 'grid_index'):
            arr[k][m] = res[k]
        arr['pred_grid'][m] = res['pred_grid']
        arr['nbr'][m] = np.where(res['nbr'] >= 0, res['nbr'] + a, -1)
        arr['w'][m] = res['w']
        done += len(m)
        if done - last_report >= PROGRESS_ROWS or j == len(files) - 1:
            last_report = done
            el = time.time() - t_rule
            C.progress('A_replay', done, n, t_rule, rule=rule, rule_k='%d/%d' % (k_rule, len(C.RULES)),
                       files='%d/%d' % (j + 1, len(files)), rows_per_s=(done / el if el > 0 else None),
                       total_elapsed_s=time.time() - t0)
    arr['U'] = U
    cases = {CASE_NAMES[c]: int((arr['case'] == c).sum()) for c in CASE_NAMES}
    gates = {**gmax, 'rows': int(n), 'files': int(len(files)), 'cases': cases,
             'tolerances': {'replay_eV': C.REPLAY_ATOL_EV, 'H_eV': C.REPLAY_ATOL_EV, 'age_ms': C.REPLAY_ATOL_EV,
                            'weight_eV': C.WEIGHT_ATOL_EV}, 'passed': True}
    C.OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **arr)
    tmp.replace(path)
    C.save_json(rec_path, {'rule': rule, 'sha256': C.sha256(path), 'inputs': receipt_inputs, 'gates': gates,
                           'definition': 'per U row (sorted R rows, union of the four designs VAL rows): '
                                         'gpw129 weights of the common75.file_inputs neighbour set'})
    return arr, gates


# ------------------------------------------------------------------------------------------ inputs
def load_tx(unit, rule, n_rows):
    folder = C.TREES / unit
    complete = C.require(folder / 'complete.json')
    done = C.load_json(complete)
    name = '%s__F__val.npz' % rule
    path = C.no_test(folder / name)
    C.require(path)
    files = done.get('files') if isinstance(done, dict) else None
    if not isinstance(files, dict) or name not in files:
        raise SystemExit('FATAL: %s/complete.json has no hash for %s' % (unit, name))
    h = C.sha256(path)
    if h != files[name]:
        raise SystemExit('FATAL: stored TX hash mismatch: %s/%s' % (unit, name))
    with np.load(path, allow_pickle=False) as z:
        if 'idx' not in z.files or 'est' not in z.files:
            raise SystemExit('FATAL: %s/%s lacks idx/est' % (unit, name))
        idx = np.asarray(z['idx']).astype(np.int64)
        est = np.asarray(z['est'], dtype=np.float64)
    est = est[:, 0] if est.ndim == 2 else est
    if idx.ndim != 1 or len(idx) != len(est):
        raise SystemExit('FATAL: %s/%s idx/est shapes differ' % (unit, name))
    if len(np.unique(idx)) != len(idx) or not np.isfinite(est).all():
        raise SystemExit('FATAL: %s/%s duplicate idx or non-finite est' % (unit, name))
    if len(idx) == 0 or idx.min() < 0 or idx.max() >= n_rows:
        raise SystemExit('FATAL: %s/%s idx outside the R rows' % (unit, name))
    return {'idx': idx, 'est': est, 'sha256': h, 'complete_sha256': C.sha256(complete),
            'file': 'data/.b105/trees/%s/%s' % (unit, name)}


# ------------------------------------------------------------------------------------------ stage 2
def _mean(x):
    return float(np.mean(x)) if len(x) else None


def readable(n_rows, n_clusters):
    """Interval threshold of the strata and of C1-C3: rows and shot clusters (the resampled unit)."""
    return int(n_rows) >= C.A_MIN_ROWS and int(n_clusters) >= C.A_MIN_CLUSTERS


def stratum(label, sel, X, name):
    n = int(sel.sum())
    tot_gp = float(X['se_gp'].sum())
    tot_diff = float((X['se_gp'] - X['se_tx']).sum())
    rec = {'label': label, 'n_rows': n, 'n_clusters': int(len(np.unique(X['clus'][sel]))),
           'n_discharges': int(len(np.unique(X['dis'][sel]))), 'share_rows': n / len(sel),
           'share_gp_se': float(X['se_gp'][sel].sum()) / tot_gp if tot_gp > 0 else None,
           'share_gp_minus_tx_se': float((X['se_gp'] - X['se_tx'])[sel].sum()) / tot_diff if tot_diff != 0 else None,
           'mse_gp': _mean(X['se_gp'][sel]), 'mse_tx': _mean(X['se_tx'][sel]), 'mse_oracle': _mean(X['se_or'][sel]),
           'mse_hprior': _mean(X['se_hprior'][sel]), 'mse_ok': _mean(X['se_ok'][sel]),
           'mean_e_gp': _mean(X['e_gp'][sel]), 'mean_e_tx': _mean(X['e_tx'][sel])}
    if readable(n, rec['n_clusters']):
        rec['skill_tx_over_gp'] = C.dual_ci(C.ratio_ci, name + '|' + label, X['clus'][sel], X['dis'][sel],
                                            X['se_tx'][sel], X['se_gp'][sel])
    else:
        rec['skill_tx_over_gp'] = 'NOT READ'
    return rec


def strata_masks(X):
    """(family, label, row mask) of every input stratum (3.3 of the registration), in the fixed order of the json."""
    gp = X['case'] == CASE_CODES['gp']
    out = []
    idx, labels = C.bin_index(X['age_ms'], C.AGE_EDGES_MS)
    out += [('age_ms', lb, idx == j) for j, lb in enumerate(labels)]
    if (idx < 0).any():
        out.append(('age_ms', 'undefined', idx < 0))
    idx, labels = C.bin_index(X['sumw'], C.SUMW_EDGES, lo=float('-inf'))
    out += [('sumw', lb, idx == j) for j, lb in enumerate(labels)]
    out.append(('sumw', 'undefined (constant)', idx < 0))
    for comp in ('R_c', 'S_c'):
        idx, labels = C.bin_index(np.abs(X[comp]), C.COMP_EDGES_EV, lo=0.0, lowest_closed_at=0.0)
        out += [('abs_' + comp, lb, idx == j) for j, lb in enumerate(labels)]
    out += [('ls', 'ls=%g s' % v, gp & (X['ls'] == v)) for v in BI._GP_LS_GRID]
    out.append(('ls', 'not gp', ~gp))
    out += [('noise', 'noise=%g' % v, gp & (X['noise'] == v)) for v in BI._GP_NOISE_GRID]
    out.append(('noise', 'not gp', ~gp))
    return out


def strata(X, name):
    out = {}
    for family, label, sel in strata_masks(X):
        out.setdefault(family, []).append(stratum(label, sel, X, name + '|' + family))
    return out


def shares(values, keys, sel):
    n = int(sel.sum())
    return {('%g' % k if isinstance(k, float) else str(k)): (int((sel & (values == k)).sum()) / n if n else None)
            for k in keys}


def readout(unit, rule, tx, A, R, stored_G):
    U = A['U']
    idx = tx['idx']
    pos = np.searchsorted(U, idx)
    if not ((pos < len(U)).all() and np.array_equal(U[np.minimum(pos, len(U) - 1)], idx)):
        raise SystemExit('FATAL: TX rows of %s/%s are not a subset of U' % (unit, rule))
    X = {k: A[k][pos] for k in SCALARS + ('case', 'grid_index')}
    X['pred_grid'] = A['pred_grid'][pos]
    y = np.asarray(R['tg_F'], dtype=np.float64)[idx]
    G = np.asarray(stored_G, dtype=np.float64)[idx]
    TX = tx['est']
    H = X['H']
    for nm, arr in (('truth', y), ('G', G), ('TX', TX), ('H', H)):
        if not np.isfinite(arr).all():
            raise SystemExit('FATAL: non-finite %s on %s/%s VAL rows' % (nm, unit, rule))
    X['clus'] = np.asarray(R['clus'])[idx]
    X['dis'] = np.asarray(R['fidx'])[idx]
    X['e_gp'] = G - y
    X['e_tx'] = TX - y
    X['e_h'] = H - y
    X['se_gp'] = X['e_gp'] ** 2
    X['se_tx'] = X['e_tx'] ** 2
    X['se_h'] = X['e_h'] ** 2
    gp = X['case'] == CASE_CODES['gp']
    se_or = X['se_gp'].copy()
    if gp.any():
        se_or[gp] = np.nanmin((X['pred_grid'][gp] - y[gp, None]) ** 2, axis=1)
    X['se_or'] = se_or
    for key in W.VARIANTS:
        p = np.where(gp, X['pred_' + key], G)
        if not np.isfinite(p).all():
            raise SystemExit('FATAL: non-finite mean variant %s on %s/%s VAL rows' % (key, unit, rule))
        X['se_' + key] = (p - y) ** 2
    corr = TX - G
    name = '%s|%s' % (unit, rule)
    res = {'n_rows': int(len(idx)), 'n_clusters': int(len(np.unique(X['clus']))),
           'n_discharges': int(len(np.unique(X['dis']))), 'tx_file': tx['file'], 'tx_sha256': tx['sha256'],
           'mse': {'H': float(X['se_h'].mean()), 'GP': float(X['se_gp'].mean()), 'TX': float(X['se_tx'].mean()),
                   'oracle': float(X['se_or'].mean())},
           'skill_tx_over_gp': C.dual_ci(C.ratio_ci, name + '|skill_tx_over_gp', X['clus'], X['dis'],
                                         X['se_tx'], X['se_gp']),
           'skill_oracle_over_gp': C.dual_ci(C.ratio_ci, name + '|skill_oracle_over_gp', X['clus'], X['dis'],
                                             X['se_or'], X['se_gp']),
           'skill_gp_over_h': C.dual_ci(C.ratio_ci, name + '|skill_gp_over_h', X['clus'], X['dis'],
                                        X['se_gp'], X['se_h']),
           'case_share': {CASE_NAMES[c]: float((X['case'] == c).mean()) for c in CASE_NAMES},
           'ls_share_of_gp_rows': shares(X['ls'], BI._GP_LS_GRID, gp),
           'noise_share_of_gp_rows': shares(X['noise'], BI._GP_NOISE_GRID, gp),
           'quartiles': {'sumw': C.quartiles(X['sumw']), 'a': C.quartiles(X['a'][gp]), 'b': C.quartiles(X['b'][gp]),
                         'abs_R_c': C.quartiles(np.abs(X['R_c'])), 'abs_S_c': C.quartiles(np.abs(X['S_c'])),
                         'abs_Q_c': C.quartiles(np.abs(X['Q_c'])), 'age_ms': C.quartiles(X['age_ms']),
                         'tx_minus_gp': C.quartiles(corr), 'abs_tx_minus_gp': C.quartiles(np.abs(corr))},
           'mean_signed': {'e_gp': float(X['e_gp'].mean()), 'e_tx': float(X['e_tx'].mean()),
                           'e_h': float(X['e_h'].mean())},
           'mean_variants': mean_variants_table(X, name),
           'strata': strata(X, name + '|stratum')}
    if rule == C.STATEMENT_RULE:
        res['fixed_grid'] = fixed_grid_table(X, y, G, name)
    return res, X


def mean_variants_table(X, name):
    """Deterministic causal variants of the GP mean (gpw129.mean_variants): MSE and skill over GP and over TX."""
    out = {'mse': {k: float(X['se_' + k].mean()) for k in W.VARIANTS}}
    for k in W.VARIANTS:
        for base in ('gp', 'tx'):
            q = 'skill_%s_over_%s' % (k, base)
            out[q] = C.dual_ci(C.ratio_ci, name + '|' + q, X['clus'], X['dis'], X['se_' + k], X['se_' + base])
    return out


def fixed_grid_table(X, y, G, name):
    """Every one of the 20 grid points as a fixed (ls, noise) for all rows: no selection, all reported. Rows that are
    not 'gp' (or whose grid prediction is not finite) keep the stored G."""
    gp = X['case'] == CASE_CODES['gp']
    out = []
    for g, (ls, noise) in enumerate(W.GRID):
        pg = X['pred_grid'][:, g]
        use = gp & np.isfinite(pg)
        se = (np.where(use, pg, G) - y) ** 2
        out.append({'grid_index': g, 'ls': float(ls), 'noise': float(noise), 'n_rows_grid_value': int(use.sum()),
                    'mse': float(se.mean()),
                    'skill_over_gp': C.dual_ci(C.ratio_ci, '%s|fixed_grid|%d|over_gp' % (name, g), X['clus'],
                                               X['dis'], se, X['se_gp']),
                    'skill_over_tx': C.dual_ci(C.ratio_ci, '%s|fixed_grid|%d|over_tx' % (name, g), X['clus'],
                                               X['dis'], se, X['se_tx'])})
    return out


C4_LABELS = ('TX_BEYOND_GRID', 'GRID_BEYOND_TX', 'NULL')
VS_TX_LABELS = ('LOWER_MSE_THAN_TX', 'HIGHER_MSE_THAN_TX', 'NULL')
VARIANT_STATEMENTS = (('C5', 'hprior'), ('C6', 'ok'))


def statement_key(key, rule):
    """json key of a variant statement: 'C5' on STATEMENT_RULE, 'C5_D300' on the second judged rule."""
    return key if rule == C.STATEMENT_RULE else '%s_%s' % (key, rule)


VARIANT_KEYS = tuple(statement_key(k, r) for r in C.VARIANT_RULES for k, _ in VARIANT_STATEMENTS)

_DEFS_D10 = {
    'C1': {'definition': 'rows with |R_c| > 30 eV and a < 1 (pull towards the neighbour mean): clustered mean of '
                         'e_GP * sign(R_c)',
           'prediction': 'over-reversion, the error has the sign of the pull: mean > 0 (HOLDS if lower > 0)',
           'predicted': 'positive'},
    'C2': {'definition': 'rows of C1: clustered mean of (e_TX - e_GP) * sign(R_c)',
           'prediction': 'TX moves the estimate back against the pull: mean < 0 (HOLDS if upper < 0)',
           'predicted': 'negative'},
    'C3': {'definition': 'rows with |S_c| > 30 eV and b > 0 (slope carried forward): clustered mean of '
                         'e_GP * sign(S_c)',
           'prediction': 'slope overshoot, the error has the sign of the carried slope: mean > 0 (HOLDS if lower > 0)',
           'predicted': 'positive'},
    'C4': {'definition': 'all D10 rows: (sum SE_oracle - sum SE_TX) / sum SE_GP '
                         '(= skill TX over GP minus skill oracle over GP)',
           'prediction': 'reading TX_BEYOND_GRID if lower > 0, GRID_BEYOND_TX if upper < 0, NULL otherwise',
           'predicted': 'positive'},
    'C5': {'definition': 'all D10 rows: skill of the prior-mean-equal-last-value variant (frozen ls, noise and '
                         'weights) over the causal GP, 1 - sum SE_hprior / sum SE_GP; beside it the skill over TX',
           'prediction': 'mean > 0 (HOLDS if lower > 0); beside it LOWER_MSE_THAN_TX if lower > 0, '
                         'HIGHER_MSE_THAN_TX if upper < 0, NULL otherwise', 'predicted': 'positive'},
    'C6': {'definition': 'all D10 rows: skill of the ordinary-kriging variant (frozen ls, noise and weights) over '
                         'the causal GP, 1 - sum SE_ok / sum SE_GP; beside it the skill over TX',
           'prediction': 'mean > 0 (HOLDS if lower > 0); beside it LOWER_MSE_THAN_TX if lower > 0, '
                         'HIGHER_MSE_THAN_TX if upper < 0, NULL otherwise', 'predicted': 'positive'},
}


def _statement_defs():
    """C1-C6 on STATEMENT_RULE; C5/C6 again on every further rule of VARIANT_RULES (same interval rule)."""
    out = {k: {**d, 'rule': C.STATEMENT_RULE} for k, d in _DEFS_D10.items()}
    for rule in C.VARIANT_RULES:
        if rule == C.STATEMENT_RULE:
            continue
        for key, _ in VARIANT_STATEMENTS:
            d = _DEFS_D10[key]
            out[statement_key(key, rule)] = {
                **d, 'rule': rule,
                'definition': d['definition'].replace('all D10 rows', 'all %s rows' % rule)
                + ' (registered second judged rule, a stale availability rule)'}
    return out


STATEMENT_DEFS = _statement_defs()


def statement_rows(X):
    """Row selection and signed quantity of C1-C3, plus the rows the sign condition excludes."""
    r_thr = np.abs(X['R_c']) > C.C_THRESHOLD_EV
    s_thr = np.abs(X['S_c']) > C.C_THRESHOLD_EV
    r_sel = r_thr & (X['a'] < 1.0)
    s_sel = s_thr & (X['b'] > 0.0)
    sr, ss = np.sign(X['R_c']), np.sign(X['S_c'])
    return {'C1': (r_sel, r_thr, X['e_gp'] * sr, 'a >= 1'),
            'C2': (r_sel, r_thr, (X['e_tx'] - X['e_gp']) * sr, 'a >= 1'),
            'C3': (s_sel, s_thr, X['e_gp'] * ss, 'b <= 0')}


def statements_for(unit, X):
    name = '%s|%s' % (unit, C.STATEMENT_RULE)
    out = {}
    for key, (sel, thr, x, excl) in statement_rows(X).items():
        n_thr = int(thr.sum())
        n = int(sel.sum())
        n_cl = int(len(np.unique(X['clus'][sel])))
        info = {'n_rows_over_threshold': n_thr, 'excluded_condition': excl,
                'n_rows_excluded': n_thr - n, 'share_excluded': (n_thr - n) / n_thr if n_thr else None}
        if not readable(n, n_cl):
            out[key] = {'point': None, 'ci95': None, 'excludes_zero': None, 'n_rows': n, 'n_clusters': n_cl,
                        'status': 'NOT READ', 'status_discharge': 'NOT READ', **info}
            continue
        rec = C.dual_ci(C.mean_ci, name + '|' + key, X['clus'][sel], X['dis'][sel], x[sel])
        rec['status'] = C.judge(rec['ci95'], STATEMENT_DEFS[key]['predicted'])
        rec['status_discharge'] = C.judge(rec['ci95_discharge'], STATEMENT_DEFS[key]['predicted'])
        rec.update(info)
        out[key] = rec
    rec = C.dual_ci(C.ratio_ci, name + '|C4', X['clus'], X['dis'], X['se_or'] - X['se_tx'], X['se_gp'],
                    one_minus=False)
    rec['status'] = C.judge(rec['ci95'], 'positive', C4_LABELS)
    rec['status_discharge'] = C.judge(rec['ci95_discharge'], 'positive', C4_LABELS)
    out['C4'] = rec
    out.update(variant_statements_for(unit, C.STATEMENT_RULE, X))
    return out


def variant_statements_for(unit, rule, X):
    """C5/C6 on one rule of VARIANT_RULES: skill over the causal GP (judged) and, beside it, over TX (judged with
    VS_TX_LABELS). rng names '{unit}|{rule}|C5' and '{unit}|{rule}|C5|over_tx'; json keys from statement_key."""
    if rule not in C.VARIANT_RULES:
        raise ValueError('C5/C6 are judged only on VARIANT_RULES')
    name = '%s|%s' % (unit, rule)
    out = {}
    for key, var in VARIANT_STATEMENTS:
        rec = C.dual_ci(C.ratio_ci, name + '|' + key, X['clus'], X['dis'], X['se_' + var], X['se_gp'])
        rec['status'] = C.judge(rec['ci95'], 'positive')
        rec['status_discharge'] = C.judge(rec['ci95_discharge'], 'positive')
        vs = C.dual_ci(C.ratio_ci, name + '|' + key + '|over_tx', X['clus'], X['dis'], X['se_' + var], X['se_tx'])
        vs['status'] = C.judge(vs['ci95'], 'positive', VS_TX_LABELS)
        vs['status_discharge'] = C.judge(vs['ci95_discharge'], 'positive', VS_TX_LABELS)
        rec['over_tx'] = vs
        rec['rule'] = rule
        out[statement_key(key, rule)] = rec
    return out


# ------------------------------------------------------------------------------------------ stored LSTM VAL (V1_r2_k0)
LSTM_ARMS = tuple(name for name, _ in C.LSTM_MODELS)


def row_hash(rows):
    """SHA-256 of a row-index array as little-endian int64 bytes (alignment receipt)."""
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(rows, dtype='<i8')).tobytes()).hexdigest()


def load_private_map(n_rows):
    """row_inverse of the B111 private map (anonymous code -> R row), bound to the B112 copy as data116 binds it."""
    p = C.require(C.PRIVATE_MAP)
    bind = C.load_json(C.require(C.PRIVATE_BIND))
    h = C.sha256(p)
    if bind.get('mapping_source_sha256') != h:
        raise SystemExit('FATAL: data/colab_b111/private_map.json does not match mapping_source_sha256 of '
                         'data/colab_b112/private_map.json')
    m = C.load_json(p)
    codes = np.asarray(m['row_codes'], dtype=np.int64)
    inverse = np.asarray(m['row_inverse'], dtype=np.int64)
    if len(codes) != n_rows or len(inverse) != n_rows or not np.array_equal(codes[inverse], np.arange(n_rows)):
        raise SystemExit('FATAL: private map does not invert over the %d R rows' % n_rows)
    return {'inverse': inverse, 'sha256': h, 'bind_sha256': C.sha256(C.PRIVATE_BIND)}


def load_lstm(model, folder, rule, inverse):
    """Stored VAL predictions of one LSTM fit on LSTM_UNIT and one rule; hash bound to its fit_complete.json."""
    rel = 'val/%s_%s.npz' % (C.LSTM_UNIT, rule)
    root = C.ROOT / folder
    path = C.no_test(root / rel)
    C.require(path)
    complete_path = C.require(root / 'fit_complete.json')
    done = C.load_json(complete_path)
    files = done.get('files') if isinstance(done, dict) else None
    if not isinstance(files, dict) or rel not in files:
        raise SystemExit('FATAL: %s/fit_complete.json has no hash for %s' % (folder, rel))
    if done.get('TEST_accessed') is not False or done.get('all_pass') is not True:
        raise SystemExit('FATAL: %s/fit_complete.json is not all_pass with TEST_accessed false' % folder)
    h = C.sha256(path)
    if h != files[rel]:
        raise SystemExit('FATAL: stored LSTM VAL hash mismatch: %s/%s' % (folder, rel))
    with np.load(path, allow_pickle=False) as z:
        keys = sorted(z.files)
        missing = [k for k in C.LSTM_KEYS if k not in z.files]
        if missing:
            raise SystemExit('FATAL: %s/%s lacks keys %s (has %s)' % (folder, rel, ','.join(missing), ','.join(keys)))
        arr = {k: np.asarray(z[k]) for k in keys}
    idx = arr['idx'].astype(np.int64)
    n = len(idx)
    if idx.ndim != 1 or any(len(arr[k]) != n for k in C.LSTM_KEYS):
        raise SystemExit('FATAL: %s/%s arrays differ in length' % (folder, rel))
    if len(np.unique(idx)) != n or idx.min() < 0 or idx.max() >= len(inverse):
        raise SystemExit('FATAL: %s/%s idx not unique anonymous row codes' % (folder, rel))
    pred = np.asarray(arr['prediction'], dtype=np.float64)
    if not np.isfinite(pred).all():
        raise SystemExit('FATAL: %s/%s non-finite prediction' % (folder, rel))
    out = {'model': model, 'file': '%s/%s' % (folder, rel), 'sha256': h, 'complete_sha256': C.sha256(complete_path),
           'keys': keys, 'rows': inverse[idx], 'prediction': pred,
           'truth': np.asarray(arr['truth'], dtype=np.float64), 'gp': np.asarray(arr['gp'], dtype=np.float64),
           'cluster': np.asarray(arr['cluster']), 'discharge': np.asarray(arr['discharge'])}
    if 'GP_fast_boost' in arr:
        out['GP_fast_boost'] = np.asarray(arr['GP_fast_boost'], dtype=np.float64)
    return out


def _same_partition(a, b):
    """True when two label arrays define the same grouping of rows (a one-to-one relabelling)."""
    pairs = np.unique(np.stack([np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]]), axis=1)
    return pairs.shape[1] == len(np.unique(a)) == len(np.unique(b))


def _cross_check(name, stored, ref, se_ref, y):
    """Max |stored - ref| over the aligned rows; when above REPLAY_ATOL_EV both MSE values are reported."""
    d = np.abs(stored - ref)
    rec = {'quantity': name, 'max_abs_diff_eV': float(np.nanmax(d)) if len(d) else 0.0,
           'n_rows_above_tol': int(np.sum(~(d <= C.REPLAY_ATOL_EV))), 'tol_eV': C.REPLAY_ATOL_EV, 'gated': False}
    if rec['n_rows_above_tol']:
        rec['mse_in_lstm_file'] = float(np.mean((stored - y) ** 2))
        rec['mse_b129_reference'] = float(np.mean(se_ref))
    return rec


def lstm_positions(rule, tx_idx, L, R):
    """Positions into L of the rows of the stored TX file (same order as X of readout). Gates: identical row set,
    truth equal to rows.npz tg_F, and the same shot-cluster and discharge grouping; SystemExit('FATAL: ...')
    otherwise. Cheap, so main() runs it for every rule before the replay."""
    rows = L['rows']
    o = np.argsort(rows, kind='stable')
    tx_sorted = np.sort(tx_idx)
    if len(rows) != len(tx_idx) or not np.array_equal(rows[o], tx_sorted):
        raise SystemExit('FATAL: %s rows of %s/%s differ from the stored TX rows (%d vs %d)'
                         % (L['model'], C.LSTM_UNIT, rule, len(rows), len(tx_idx)))
    pos = o[np.searchsorted(rows[o], tx_idx)]
    if not np.array_equal(rows[pos], tx_idx):
        raise SystemExit('FATAL: %s/%s %s row alignment failed' % (C.LSTM_UNIT, rule, L['model']))
    y = np.asarray(R['tg_F'], dtype=np.float64)[tx_idx]
    if not np.array_equal(L['truth'][pos], y):
        raise SystemExit('FATAL: %s/%s %s truth differs from rows.npz tg_F' % (C.LSTM_UNIT, rule, L['model']))
    if not _same_partition(L['cluster'][pos], np.asarray(R['clus'])[tx_idx]):
        raise SystemExit('FATAL: %s/%s %s cluster grouping differs from rows.npz clus'
                         % (C.LSTM_UNIT, rule, L['model']))
    if not _same_partition(L['discharge'][pos], np.asarray(R['fidx'])[tx_idx]):
        raise SystemExit('FATAL: %s/%s %s discharge grouping differs from rows.npz fidx'
                         % (C.LSTM_UNIT, rule, L['model']))
    return pos, row_hash(tx_sorted), row_hash(rows[o])


def align_lstm(rule, tx_idx, L, R, stored_G, tx_est):
    """lstm_positions plus the cross-checks: the causal GP in the file against the stored inputs G and, if the file
    has it, GP_fast_boost against the stored TX (reported, both MSE values when they differ; not gated)."""
    pos, h_tx, h_lstm = lstm_positions(rule, tx_idx, L, R)
    y = np.asarray(R['tg_F'], dtype=np.float64)[tx_idx]
    G = np.asarray(stored_G, dtype=np.float64)[tx_idx]
    checks = {'rows': int(len(tx_idx)), 'rows_sha256': h_tx, 'lstm_rows_sha256': h_lstm, 'truth_equal': True,
              'cluster_grouping_equal': True, 'discharge_grouping_equal': True,
              'gp_in_file_vs_stored_G': _cross_check('gp vs data/.b75 inputs G', L['gp'][pos], G, (G - y) ** 2, y)}
    if 'GP_fast_boost' in L:
        checks['GP_fast_boost_vs_stored_TX'] = _cross_check('GP_fast_boost vs stored B105 TX',
                                                            L['GP_fast_boost'][pos], tx_est, (tx_est - y) ** 2, y)
    else:
        checks['GP_fast_boost_vs_stored_TX'] = ('not possible: the VAL file has no GP_fast_boost (keys %s); TX is '
                                                'the stored B105 VAL estimate' % ','.join(L['keys']))
    return pos, checks


def lstm_stratum(label, sel, X, E, name):
    n = int(sel.sum())
    rec = {'label': label, 'n_rows': n, 'n_clusters': int(len(np.unique(X['clus'][sel]))),
           'n_discharges': int(len(np.unique(X['dis'][sel]))), 'share_rows': n / len(sel),
           'mse_gp': _mean(X['se_gp'][sel]), 'mse_tx': _mean(X['se_tx'][sel]),
           'mean_e_gp': _mean(X['e_gp'][sel]), 'mean_e_tx': _mean(X['e_tx'][sel]), 'models': {}}
    for model in LSTM_ARMS:
        se = E[model] ** 2
        tot = float(se.sum())
        tot_diff = float((se - X['se_tx']).sum())
        m = {'mse': _mean(se[sel]), 'mean_e': _mean(E[model][sel]),
             'share_se': float(se[sel].sum()) / tot if tot > 0 else None,
             'share_se_minus_tx_se': float((se - X['se_tx'])[sel].sum()) / tot_diff if tot_diff != 0 else None}
        if readable(n, rec['n_clusters']):
            m['skill_over_tx'] = C.dual_ci(C.ratio_ci, '%s|%s|%s' % (name, model, label), X['clus'][sel],
                                           X['dis'][sel], se[sel], X['se_tx'][sel])
        else:
            m['skill_over_tx'] = 'NOT READ'
        rec['models'][model] = m
    return rec


def _signed_mean(sel, x, name, X):
    n, n_cl = int(sel.sum()), int(len(np.unique(X['clus'][sel])))
    if not readable(n, n_cl):
        return {'point': None, 'ci95': None, 'n_rows': n, 'n_clusters': n_cl, 'status': 'NOT READ'}
    return C.dual_ci(C.mean_ci, name, X['clus'][sel], X['dis'][sel], x[sel])


def lstm_statement_rows(X, E, name):
    """On the rows of C1 and C3 (D10): clustered means of e * sign(component) and (e - e_GP) * sign(component) for
    each LSTM, and for TX those not already in C1-C3 (e_TX on C1 rows; e_TX and e_TX - e_GP on C3 rows). The GP
    values are the C1 and C3 statements and C2 is TX - GP on C1 rows; they are not recomputed here."""
    rows = statement_rows(X)
    out = {}
    for key, comp in (('C1', 'R_c'), ('C3', 'S_c')):
        sel = rows[key][0]
        sg = np.sign(X[comp])
        rec = {'rows_of': key, 'n_rows': int(sel.sum()), 'n_clusters': int(len(np.unique(X['clus'][sel]))),
               'gp_reference': 'statement %s' % key, 'arms': {}}
        tx = {'e': _signed_mean(sel, X['e_tx'] * sg, '%s|%s_rows|TX|e' % (name, key), X)}
        if key == 'C3':
            tx['minus_gp'] = _signed_mean(sel, (X['e_tx'] - X['e_gp']) * sg, '%s|C3_rows|TX|minus_gp' % name, X)
        else:
            tx['minus_gp'] = 'statement C2'
        rec['arms']['TX'] = tx
        for model in LSTM_ARMS:
            rec['arms'][model] = {
                'e': _signed_mean(sel, E[model] * sg, '%s|%s_rows|%s|e' % (name, key, model), X),
                'minus_gp': _signed_mean(sel, (E[model] - X['e_gp']) * sg,
                                         '%s|%s_rows|%s|minus_gp' % (name, key, model), X)}
        out[key + '_rows'] = rec
    return out


def lstm_readout(rule, X, tx, lstm_rule, R, stored_G, t0):
    """Descriptive readout of the stored LSTM VAL predictions on the rows of X (LSTM_UNIT, one rule)."""
    name = '%s|%s|lstm' % (C.LSTM_UNIT, rule)
    y = np.asarray(R['tg_F'], dtype=np.float64)[tx['idx']]
    E, alignment, files = {}, {}, {}
    for model in LSTM_ARMS:
        L = lstm_rule[model]
        pos, checks = align_lstm(rule, tx['idx'], L, R, stored_G, tx['est'])
        E[model] = L['prediction'][pos] - y
        alignment[model] = checks
        files[model] = {'file': L['file'], 'sha256': L['sha256'], 'fit_complete_sha256': L['complete_sha256'],
                        'keys': L['keys']}
    out = {'n_rows': int(len(y)), 'n_clusters': int(len(np.unique(X['clus']))),
           'n_discharges': int(len(np.unique(X['dis']))), 'files': files, 'alignment': alignment,
           'mse': {'GP': float(X['se_gp'].mean()), 'TX': float(X['se_tx'].mean()),
                   **{m: float(np.mean(E[m] ** 2)) for m in LSTM_ARMS}},
           'mean_signed': {'e_gp': float(X['e_gp'].mean()), 'e_tx': float(X['e_tx'].mean()),
                           **{m: float(E[m].mean()) for m in LSTM_ARMS}},
           'models': {}}
    for m in LSTM_ARMS:
        se = E[m] ** 2
        out['models'][m] = {
            'skill_over_tx': C.dual_ci(C.ratio_ci, '%s|%s|over_tx' % (name, m), X['clus'], X['dis'], se, X['se_tx']),
            'skill_over_gp': C.dual_ci(C.ratio_ci, '%s|%s|over_gp' % (name, m), X['clus'], X['dis'], se, X['se_gp'])}
    st = {}
    for family, label, sel in strata_masks(X):
        st.setdefault(family, []).append(lstm_stratum(label, sel, X, E, '%s|stratum|%s' % (name, family)))
    out['strata'] = st
    if rule == C.STATEMENT_RULE:
        out['statement_rows'] = lstm_statement_rows(X, E, name)
    C.progress('A_lstm', 1, 1, t0, unit=C.LSTM_UNIT, rule=rule, n=out['n_rows'])
    return out


# ------------------------------------------------------------------------------------------ main
def c2_count(statements_unit):
    """C2 is read only where C1 HOLDS: the count is over the designs in which C1 HOLDS (registration 4.2)."""
    c1 = [u for u in C.UNITS if statements_unit[u]['C1']['status'] == 'HOLDS']
    return {'holds_in_k_of_4': sum(statements_unit[u]['C2']['status'] == 'HOLDS' for u in c1),
            'designs_where_C1_holds': c1,
            'count_rule': 'C2 HOLDS counted only in the designs where C1 HOLDS; elsewhere C2 is listed, not counted'}


def main():
    env = C.configure_env(C.ENV_A)
    if not BI._HAVE_GP:
        raise SystemExit('FATAL: scipy GP helpers unavailable')
    # Imported only after the pin check: b73_targets/common.py sets OMP/MKL/OPENBLAS threads to 2 and
    # CUDA_VISIBLE_DEVICES='' on import (CPU only either way).
    import common75 as K
    t0 = time.time()
    if Path(K.C.CACHE / 'rows.npz').resolve() != C.ROWS_NPZ.resolve() or \
            Path(K.INPUTS).resolve() != C.INPUTS_DIR.resolve():
        raise SystemExit('FATAL: common75 cache paths differ from common129 paths')
    for p in (C.ROWS_NPZ, C.GRID_NPZ):
        C.require(p)
    for rule in C.RULES:
        C.require(C.INPUTS_DIR / ('%s.npz' % rule))
    code = {rel: C.sha256(C.ROOT / rel) for rel in CODE_FILES}
    base = {'data/.b73/rows.npz': C.sha256(C.ROWS_NPZ), 'data/.b73/grid.npz': C.sha256(C.GRID_NPZ)}
    C.progress('A_inputs', 0, 1, t0, step='hashed rows and grid')
    R = K.rows_lean()
    Gd = K.grid_lean()
    n_rows = len(R['gi'])
    tx = {}
    hashes = dict(base)
    for rule in C.RULES:
        hashes['data/.b75/inputs/%s.npz' % rule] = C.sha256(C.INPUTS_DIR / ('%s.npz' % rule))
        tx[rule] = {}
        for unit in C.UNITS:
            tx[rule][unit] = load_tx(unit, rule, n_rows)
            hashes[tx[rule][unit]['file']] = tx[rule][unit]['sha256']
            hashes['data/.b105/trees/%s/complete.json' % unit] = tx[rule][unit]['complete_sha256']
    C.progress('A_inputs', 1, 1, t0, step='hashed inputs and stored TX', rows=n_rows)
    pmap = load_private_map(n_rows)
    hashes['data/colab_b111/private_map.json'] = pmap['sha256']
    hashes['data/colab_b112/private_map.json'] = pmap['bind_sha256']
    lstm = {}
    for rule in C.RULES:
        lstm[rule] = {}
        for model, folder in C.LSTM_MODELS:
            L = load_lstm(model, folder, rule, pmap['inverse'])
            lstm_positions(rule, tx[rule][C.LSTM_UNIT]['idx'], L, R)          # alignment gate before any replay
            lstm[rule][model] = L
            hashes[L['file']] = L['sha256']
            hashes[folder + '/fit_complete.json'] = L['complete_sha256']
    del pmap
    C.progress('A_inputs', 1, 1, t0, step='hashed stored LSTM VAL predictions', unit=C.LSTM_UNIT)

    gates, results, statements_unit, lstm_results = {}, {u: {} for u in C.UNITS}, {}, {}
    total = len(C.RULES) * len(C.UNITS)
    done = 0
    for k_rule, rule in enumerate(C.RULES, 1):
        I = K.load_inputs(rule)
        stored_G = np.asarray(I['G'], dtype=np.float64)
        if len(stored_G) != n_rows:
            raise SystemExit('FATAL: inputs/%s.npz G has %d rows, rows.npz %d' % (rule, len(stored_G), n_rows))
        stored = {'G': stored_G}
        for k in ('H', 'age'):
            if k not in I or len(I[k]) != n_rows:
                raise SystemExit('FATAL: inputs/%s.npz lacks %s over the R rows' % (rule, k))
            stored[k] = np.asarray(I[k], dtype=np.float64)
        U = np.unique(np.concatenate([tx[rule][u]['idx'] for u in C.UNITS]))
        receipt_inputs = {**base, 'data/.b75/inputs/%s.npz' % rule: hashes['data/.b75/inputs/%s.npz' % rule],
                          **{tx[rule][u]['file']: tx[rule][u]['sha256'] for u in C.UNITS}, 'code': code}
        A, g = stage1(rule, U, R, Gd, stored, receipt_inputs, t0, k_rule)
        gates[rule] = g
        for unit in C.UNITS:
            res, X = readout(unit, rule, tx[rule][unit], A, R, stored_G)
            results[unit][rule] = res
            if unit == C.LSTM_UNIT:
                lstm_results[rule] = lstm_readout(rule, X, tx[rule][unit], lstm[rule], R, stored_G, t0)
            if rule == C.STATEMENT_RULE:
                statements_unit.setdefault(unit, {}).update(statements_for(unit, X))
            elif rule in C.VARIANT_RULES:
                statements_unit.setdefault(unit, {}).update(variant_statements_for(unit, rule, X))
            done += 1
            C.progress('A_readout', done, total, t0, unit=unit, rule=rule, n=res['n_rows'])
        del A, I, stored_G, stored

    statements = {}
    for key, d in STATEMENT_DEFS.items():
        per = {u: statements_unit[u][key] for u in C.UNITS}
        rec = {'rule': d['rule'], 'definition': d['definition'], 'prediction': d['prediction'],
               'threshold_eV': C.C_THRESHOLD_EV if key in ('C1', 'C2', 'C3') else None, 'per_design': per,
               'interval_of_record': 'shot cluster (R clus); discharge interval beside it'}
        if key == 'C4':
            rec['readings_k_of_4'] = {lb: sum(per[u]['status'] == lb for u in C.UNITS) for lb in C4_LABELS}
        elif key == 'C2':
            rec.update(c2_count(statements_unit))
        else:
            rec['holds_in_k_of_4'] = sum(per[u]['status'] == 'HOLDS' for u in C.UNITS)
        if key in VARIANT_KEYS:
            rec['over_tx_readings_k_of_4'] = {lb: sum(per[u]['over_tx']['status'] == lb for u in C.UNITS)
                                              for lb in VS_TX_LABELS}
        statements[key] = rec

    report = {'batch': 'B129', 'part': 'A', 'registration': C.REG, 'label': C.LABEL_A,
              'validation_designs': C.LABEL_A_DESIGNS, 'target': 'F', 'split': 'val', 'env': env,
              'inputs_sha256': hashes, 'code_sha256': code, 'replay_gates': gates,
              'constants': {'STATEMENT_RULE': C.STATEMENT_RULE, 'VARIANT_RULES': list(C.VARIANT_RULES),
                            'AGE_EDGES_MS': list(C.AGE_EDGES_MS), 'SUMW_EDGES': list(C.SUMW_EDGES),
                            'COMP_EDGES_EV': list(C.COMP_EDGES_EV), 'C_THRESHOLD_EV': C.C_THRESHOLD_EV,
                            'A_BOOT_B': C.A_BOOT_B, 'A_SEED': C.A_SEED, 'A_MIN_ROWS': C.A_MIN_ROWS,
                            'A_MIN_CLUSTERS': C.A_MIN_CLUSTERS, 'REPLAY_ATOL_EV': C.REPLAY_ATOL_EV,
                            'WEIGHT_ATOL_EV': C.WEIGHT_ATOL_EV, 'grid': [list(g) for g in W.GRID]},
              'cluster_unit': 'interval of record resamples shot clusters (rows.npz clus: consecutive shot numbers '
                              'differing by at most 3); a discharge (fidx) interval is reported beside it',
              'units': list(C.UNITS), 'rules': list(C.RULES), 'results': results, 'statements': statements,
              'lstm': {'label': C.LABEL_LSTM, 'validation_designs': C.LABEL_LSTM_DESIGNS, 'unit': C.LSTM_UNIT,
                       'models': list(LSTM_ARMS), 'judgement': 'none (descriptive table)',
                       'row_alignment': 'R row = row_inverse[idx] of data/colab_b111/private_map.json (bound to '
                                        'data/colab_b112/private_map.json); same row set as the stored TX file, '
                                        'truth equal to rows.npz tg_F, same cluster and discharge grouping',
                       'per_rule': lstm_results},
              'elapsed_s': time.time() - t0}
    C.save_json(C.ANA_JSON, report)
    for key, rec in statements.items():
        line = ' '.join('%s=%s' % (u, rec['per_design'][u]['status']) for u in C.UNITS)
        print('B129 %s: %s' % (key, line), flush=True)
    print('B129 part A written: docs/paper/b129_anatomy.json', flush=True)
    return report


if __name__ == '__main__':
    main()
