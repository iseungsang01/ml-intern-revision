"""B129 Part K: the stored B126 per-sample kernel errors split by dt bin (PREREGISTRATION_B129.md).

Reads docs/paper/b126_kernel.json and data/.b126/kernel_errors_val.npz only (W2 selection-VAL, CES_TI and CES_VT;
exploratory, the rows were already read by B126). No fit, no GP evaluation, no TEST. The B126 npz holds the discharge
(file) id only, so Part K resamples discharges exactly as B126 did (bootstrap_compare._bootstrap).

    py ces_prediction/experiments/b129_gp_anatomy/kernel_dt129.py
Output: docs/paper/b129_kernel_dt.json; progress in data/.b129/progress.json and events.jsonl.
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common129 as C  # noqa: E402
import bootstrap_compare as BC  # noqa: E402

ARMS = ('matern32', 'matern52', 'matern32_plus_matern52')
CONTRASTS = (('matern52', 'matern32'), ('matern32_plus_matern52', 'matern32'))
STATEMENTS = (('K1', 'CES_TI', 0), ('K2', 'CES_VT', 0), ('K3', 'CES_TI', 1), ('K4', 'CES_VT', 1))


def contrast_key(variant, base):
    return '%s_vs_%s' % (variant, base)


def full_skill(shot, se_v, se_b):
    """Full-population skill as B126 computed it: 1 - sum se_v / sum se_b over per-shot sums."""
    _, sv, _ = BC._per_shot_sums(shot, se_v)
    _, sb, _ = BC._per_shot_sums(shot, se_b)
    return float(1.0 - sv.sum() / sb.sum())


def load_arrays(z, target, n_expected):
    keys = ['%s_shot' % target, '%s_dt_ms' % target, '%s_y_true' % target] + ['%s_se_%s' % (target, a) for a in ARMS]
    missing = [k for k in keys if k not in z.files]
    if missing:
        raise SystemExit('FATAL: B126 npz lacks keys: ' + ','.join(missing))
    arr = {k: np.asarray(z[k]) for k in keys}
    n = len(arr[keys[0]])
    if n != int(n_expected):
        raise SystemExit('FATAL: %s rows %d != B126 json n %d' % (target, n, int(n_expected)))
    for k in keys:
        if arr[k].shape != (n,):
            raise SystemExit('FATAL: %s shape %s, expected (%d,)' % (k, arr[k].shape, n))
    for k in keys[1:]:
        if not np.isfinite(arr[k].astype(np.float64)).all():
            raise SystemExit('FATAL: non-finite values in ' + k)
    if not (arr[keys[1]] > 0).all():
        raise SystemExit('FATAL: %s has dt_ms <= 0' % target)
    return {'shot': arr[keys[0]], 'dt': arr[keys[1]].astype(np.float64), 'y': arr[keys[2]].astype(np.float64),
            'se': {a: arr['%s_se_%s' % (target, a)].astype(np.float64) for a in ARMS}}


def gate(rep, data):
    """Consistency of npz and json BEFORE any binning."""
    out = {}
    for T in BC.TARGET_NAMES:
        d = data[T]
        rec = {'n': int(len(d['shot'])), 'n_shots': int(len(np.unique(d['shot']))), 'skill_point_checks': {}}
        for v, b in CONTRASTS:
            key = contrast_key(v, b)
            try:
                ref = float(rep['per_target'][T]['contrasts'][key]['skill_point'])
            except (KeyError, TypeError, ValueError):
                raise SystemExit('FATAL: B126 json lacks per_target/%s/contrasts/%s/skill_point' % (T, key))
            got = full_skill(d['shot'], d['se'][v], d['se'][b])
            diff = abs(got - ref)
            if not diff <= C.K_GATE_ATOL:
                raise SystemExit('FATAL: %s %s skill %.17g != B126 json %.17g (diff %.3e)' % (T, key, got, ref, diff))
            rec['skill_point_checks'][key] = {'recomputed': got, 'b126_json': ref, 'abs_diff': diff,
                                              'tolerance': C.K_GATE_ATOL}
        out[T] = rec
    return out


def check_env_against_b126(rep):
    env = rep.get('env')
    if not isinstance(env, dict):
        raise SystemExit('FATAL: B126 json has no env')
    compared = {}
    for k, v in C.ENV_K.items():
        if k in env:
            if str(env[k]) != v:
                raise SystemExit('FATAL: ENV_K %s=%s differs from B126 env %s' % (k, v, ascii(str(env[k]))))
            compared[k] = v
    return compared


def rmse(se):
    return float(np.sqrt(np.mean(se))) if len(se) else None


def last_readable_bin(rows):
    """Index of the longest-dt readable bin after (0,15], or None."""
    later = [j for j in range(1, len(rows)) if rows[j]['readable']]
    return later[-1] if later else None


def statement_rng(T, key):
    return np.random.default_rng([C.K_DIFF_SEED, zlib.crc32((T + key).encode())])


def read_statement(T, v, b, rows, idx, labels, d, B=None):
    """K statement: skill(last readable bin) - skill((0,15]) with joint discharge resampling of both bins."""
    B = BC.B if B is None else int(B)
    key = contrast_key(v, b)
    last = last_readable_bin(rows)
    rec = {'target': T, 'contrast': key, 'quantity': 'skill(last readable bin) - skill(bin (0,15])',
           'first_bin': labels[0], 'first_bin_readable': rows[0]['readable'],
           'last_bin': labels[last] if last is not None else None,
           'B': int(B), 'rng': [C.K_DIFF_SEED, int(zlib.crc32((T + key).encode()))],
           'cluster': 'discharge (B126 npz holds the file id only)',
           'prediction': 'D < 0 (the deficit of the variant grows with dt)'}
    if rows[0]['readable'] and last is not None:
        res = C.paired_bin_diff(d['shot'], d['se'][v], d['se'][b], idx == 0, idx == last, statement_rng(T, key), B)
        rec.update(res)
        rec['status'] = C.judge(res['ci95'], 'negative')
    else:
        rec.update({'point': None, 'ci95': None, 'excludes_zero': None, 'status': 'NOT READ'})
    return rec


def main():
    env = C.configure_env(C.ENV_K)
    t0 = time.time()
    edges_src = C.analyze_gap_edges()
    if edges_src != list(C.K_BIN_EDGES_MS) or edges_src != [15.0, 25.0, 35.0, 55.0, 105.0]:
        raise SystemExit('FATAL: analyze_gap.BIN_EDGES_MS %s differs from K_BIN_EDGES_MS' % edges_src)
    if BC.B != 10000 or BC.BOOTSTRAP_SEED != 12345:
        raise SystemExit('FATAL: bootstrap_compare B/seed changed')
    rep = C.load_json(C.B126_JSON)
    C.require(C.B126_NPZ)
    hashes = {'docs/paper/b126_kernel.json': C.sha256(C.B126_JSON),
              'data/.b126/kernel_errors_val.npz': C.sha256(C.B126_NPZ)}
    if rep.get('split') != 'val' or not rep.get('consistency_matern32_vs_predict_gp_causal', {}).get('ok'):
        raise SystemExit('FATAL: B126 json is not the val readout with a passed consistency check')
    env_compared = check_env_against_b126(rep)
    with np.load(C.B126_NPZ, allow_pickle=False) as z:
        data = {}
        for T in BC.TARGET_NAMES:
            try:
                n_expected = rep['per_target'][T]['n']
            except (KeyError, TypeError):
                raise SystemExit('FATAL: B126 json lacks per_target/%s/n' % T)
            data[T] = load_arrays(z, T, n_expected)
    gates = gate(rep, data)
    print('B129 part K: gate passed (n and full-population skills equal the B126 json)', flush=True)

    rng = np.random.default_rng(BC.BOOTSTRAP_SEED)       # ONE stream, consumed target -> contrast -> bin
    nbins = len(C.K_BIN_EDGES_MS) + 1
    total = len(BC.TARGET_NAMES) * len(CONTRASTS) * nbins + len(STATEMENTS)
    done = 0
    per_target = {}
    bin_idx = {}
    for T in BC.TARGET_NAMES:
        d = data[T]
        idx, labels = C.bin_index(d['dt'], C.K_BIN_EDGES_MS)
        if (idx < 0).any():
            raise SystemExit('FATAL: %s rows outside every dt bin' % T)
        bin_idx[T] = (idx, labels)
        per_target[T] = {'n': int(len(idx)), 'bins': labels, 'contrasts': {}}
        for v, b in CONTRASTS:
            key = contrast_key(v, b)
            rows = []
            for j, label in enumerate(labels):
                sel = idx == j
                n = int(sel.sum())
                ns = int(len(np.unique(d['shot'][sel])))
                row = {'bin_ms': label, 'n_rows': n, 'n_shots': ns,
                       'rmse': {a: rmse(d['se'][a][sel]) for a in ARMS},
                       'readable': bool(n >= C.K_MIN_ROWS and ns >= C.K_MIN_SHOTS)}
                if row['readable']:
                    res = BC._bootstrap(d['shot'][sel], d['se'][v][sel], d['se'][b][sel], rng)
                    lo, hi = res['skill_ci95']
                    res['excludes_zero'] = bool(lo > 0.0 or hi < 0.0)
                    row['bootstrap'] = res
                else:
                    row['bootstrap'] = 'NOT READ'
                rows.append(row)
                done += 1
                C.progress('K_bins', done, total, t0, target=T, contrast=key, bin=label, n=n, shots=ns)
            per_target[T]['contrasts'][key] = rows

    statements = {}
    for name, T, ci in STATEMENTS:
        v, b = CONTRASTS[ci]
        key = contrast_key(v, b)
        idx, labels = bin_idx[T]
        rec = read_statement(T, v, b, per_target[T]['contrasts'][key], idx, labels, data[T])
        statements[name] = rec
        done += 1
        C.progress('K_statements', done, total, t0, statement=name, status=rec['status'])

    report = {'batch': 'B129', 'part': 'K', 'registration': C.REG, 'label': C.LABEL_K,
              'validation_designs': C.LABEL_K_DESIGNS, 'env': env, 'env_checked_against_b126': env_compared,
              'inputs_sha256': hashes, 'gate': gates,
              'bins': {'edges_ms': list(C.K_BIN_EDGES_MS), 'closed': 'right (lo,ub], final open bin',
                       'min_rows': C.K_MIN_ROWS, 'min_shots': C.K_MIN_SHOTS},
              'bootstrap': {'per_bin': 'bootstrap_compare._bootstrap, one rng default_rng(%d) consumed target -> '
                                       'contrast -> bin' % BC.BOOTSTRAP_SEED,
                            'B': int(BC.B), 'cluster': 'discharge',
                            'difference': 'joint discharge resampling of both bins, default_rng([%d, crc32(T + '
                                          'contrast)])' % C.K_DIFF_SEED},
              'arms': list(ARMS), 'contrasts': [contrast_key(v, b) for v, b in CONTRASTS],
              'per_target': per_target, 'statements': statements,
              'elapsed_s': time.time() - t0}
    C.save_json(C.KDT_JSON, report)
    for name, rec in statements.items():
        ci = rec['ci95']
        print('B129 %s %s %s: point=%s ci95=%s status=%s' % (
            name, rec['target'], rec['contrast'], C._fmt(rec['point']),
            '-' if ci is None else '[%s, %s]' % (C._fmt(ci[0]), C._fmt(ci[1])), rec['status']), flush=True)
    print('B129 part K written: docs/paper/b129_kernel_dt.json', flush=True)
    return report


if __name__ == '__main__':
    main()
