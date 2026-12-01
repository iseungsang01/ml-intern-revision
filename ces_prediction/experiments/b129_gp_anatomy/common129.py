"""B129 paths, registered constants, pinned environment, progress and cluster-bootstrap helpers.

No data access on import: tests import this module without any shot data. The values below are copied verbatim
into PREREGISTRATION_B129.md; tests/test_b129_gp_anatomy.py checks them.
"""
import ast
import hashlib
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'ces_prediction'))
sys.path.insert(0, str(ROOT / 'ces_prediction' / 'experiments' / 'b75_availability'))
sys.path.insert(0, str(ROOT / 'ces_prediction' / 'experiments' / 'b116_temporal'))

import bootstrap_compare as BC  # noqa: E402  (numpy only)
import common116 as B116  # noqa: E402  (UNITS, TRAIN_RULES only; numpy only, no data on import)

# ------------------------------------------------------------------------------------------ paths
OUT = ROOT / 'data/.b129'
DOCS = ROOT / 'docs/paper'
B126_JSON = DOCS / 'b126_kernel.json'
B126_NPZ = ROOT / 'data/.b126/kernel_errors_val.npz'
KDT_JSON = DOCS / 'b129_kernel_dt.json'
ANA_JSON = DOCS / 'b129_anatomy.json'
REPORT_MD = DOCS / 'b129_gp_anatomy.md'
CHECKS_MD = DOCS / 'b129_lead_checks.md'
ROWS_NPZ = ROOT / 'data/.b73/rows.npz'
GRID_NPZ = ROOT / 'data/.b73/grid.npz'
INPUTS_DIR = ROOT / 'data/.b75/inputs'
TREES = ROOT / 'data/.b105/trees'
ANALYZE_GAP = ROOT / 'ces_prediction' / 'analyze_gap.py'
REG = 'ces_prediction/experiments/PREREGISTRATION_B129.md'
# Stored LSTM VAL predictions of V1_r2_k0 (descriptive readout, section 4.2 of the registration). Each file holds the
# B112 common VAL support of data116.common_row_support (idx = anonymous row code, cluster, discharge, truth, gp)
# plus 'prediction' (eV); the anonymous code of R row r is row_codes[r] of the private map, R row = row_inverse[idx].
PRIVATE_MAP = ROOT / 'data/colab_b111/private_map.json'
PRIVATE_BIND = ROOT / 'data/colab_b112/private_map.json'

# ------------------------------------------------------------------------------------------ registered constants
UNITS = ('V1_r2_k0', 'V2_s1_k0', 'V3_q3', 'V4a')
RULES = ('D10', 'D50', 'D100', 'D300', 'D650', 'D1000', 'S')
assert UNITS == B116.UNITS and RULES == B116.TRAIN_RULES
STATEMENT_RULE = 'D10'
VARIANT_RULES = ('D10', 'D300')                   # C5/C6 judged on each; C1-C4 on STATEMENT_RULE only
assert VARIANT_RULES[0] == STATEMENT_RULE and set(VARIANT_RULES) <= set(RULES)
# Equal to analyze_gap.BIN_EDGES_MS (checked from its source text by analyze_gap_edges(); analyze_gap imports torch,
# which B129 never imports). A final open bin (> last edge) is appended; bins are right-closed (lo, ub].
K_BIN_EDGES_MS = (15.0, 25.0, 35.0, 55.0, 105.0)
K_MIN_ROWS = 200
K_MIN_SHOTS = 20
AGE_EDGES_MS = (15.0, 25.0, 35.0, 55.0, 105.0, 305.0, 655.0, 1005.0)
SUMW_EDGES = (0.25, 0.5, 0.75, 0.9, 1.0)          # lowest bin (-inf, 0.25], open bin (1, inf)
COMP_EDGES_EV = (10.0, 30.0, 100.0)               # |component|; lowest bin [0, 10], open bin (100, inf)
C_THRESHOLD_EV = 30.0
A_BOOT_B = 20000
A_SEED = 129
K_DIFF_SEED = 12346
K_BOOT_B = BC.B                                    # 10000, via bootstrap_compare._bootstrap
K_BOOT_SEED = BC.BOOTSTRAP_SEED                    # 12345
K_GATE_ATOL = 1e-12                                # B126 json skill_point reproduction
REPLAY_ATOL_EV = 1e-9
WEIGHT_ATOL_EV = 1e-6
A_MIN_ROWS = K_MIN_ROWS                            # Part A strata and C1-C3: read only with >= 200 rows
A_MIN_CLUSTERS = K_MIN_SHOTS                       # ... and >= 20 shot clusters (the resampled unit)
VERIFY_RTOL = 1e-6
LSTM_UNIT = 'V1_r2_k0'                             # the only design with stored LSTM VAL predictions
LSTM_MODELS = (('B119_anchor_lstm', 'data/.b119'), ('B117_direct_lstm', 'data/.b117_focused'))
LSTM_KEYS = ('idx', 'truth', 'cluster', 'discharge', 'gp', 'prediction')
assert LSTM_UNIT in UNITS

ENV_K = {'CES_WINDOW_SIZE': '2', 'CES_DROP_STUCK_TARGETS': '1', 'CES_TI_SPIKE_CUT_EV': '3000',
         'CES_MAX_SAMPLES_PER_FILE': '500', 'CES_PER_SHOT_NORM': '0', 'CES_SEED': '42',
         'CES_MAX_VAL_SAMPLES': '40000', 'CES_SPLIT_TAG': 'val', 'CES_B129_PART': 'K'}
ENV_A = {'CES_DATA_DIR': str(ROOT / 'data'), 'CES_DROP_STUCK_TARGETS': '1', 'CES_TI_SPIKE_CUT_EV': '3000',
         'CES_PER_SHOT_NORM': '0', 'CES_B129_PART': 'A', 'CES_B129_TARGET': 'F', 'CES_B129_SPLIT': 'val'}
ENV_EXTRA = {'CUDA_VISIBLE_DEVICES': '-1'}

LABEL_K = 'exploratory: B126 selection-VAL rows already read'
LABEL_K_DESIGNS = 'validation designs V1-V4: NOT RUN (single W2 selection-VAL population)'
LABEL_A = ('exploratory: VAL rows already used for selection; no TEST constructed or scored; '
           'oracle uses the truth and is a descriptive bound, not an estimator; the mean variants (prior mean = last '
           'value, ordinary kriging, each fixed grid point) are deterministic descriptive arms with the frozen '
           'length scale, noise and weights, not selected and not estimators of record')
LABEL_A_DESIGNS = 'validation designs V1_r2_k0, V2_s1_k0, V3_q3, V4a: all reported, none primary'
LABEL_LSTM = ('exploratory and descriptive, no judgement: stored VAL predictions of the B119 anchor LSTM and the B117 '
              'direct LSTM (one fit each, seed 1701), whose checkpoints were selected on these VAL rows; same rows as '
              'the stored GP+fast (TX) and causal GP; no new fit, no TEST constructed or scored')
LABEL_LSTM_DESIGNS = ('LSTM readout: V1_r2_k0 only; V2_s1_k0, V3_q3, V4a: NOT RUN (no stored LSTM VAL predictions '
                      'for those designs)')


# ------------------------------------------------------------------------------------------ environment and files
def configure_env(env, extra=None):
    """Every pinned key must equal os.environ; any other CES_* variable is rejected. Returns the pins for the json."""
    extra = ENV_EXTRA if extra is None else extra
    pins = {**env, **extra}
    for key, value in pins.items():
        got = os.environ.get(key)
        if got != value:
            raise SystemExit('FATAL: unpinned environment %s: expected %s, got %s' % (key, ascii(value), ascii(got)))
    stray = sorted(k for k in os.environ if k.startswith('CES_') and k not in env)
    if stray:
        raise SystemExit('FATAL: unregistered CES_ variable: ' + ','.join(stray))
    return {k: os.environ[k] for k in sorted(pins)}


def require(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit('FATAL: required input missing (real data only): %s' % ascii(str(path)))
    return path


def no_test(path):
    """B129 never opens a TEST file."""
    if 'test' in Path(path).name.lower():
        raise SystemExit('FATAL: refusing to open a TEST file: %s' % ascii(str(path)))
    return Path(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def analyze_gap_edges(path=ANALYZE_GAP):
    """BIN_EDGES_MS literal of analyze_gap.py read from its source (no import: analyze_gap imports torch)."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'BIN_EDGES_MS'
                                                for t in node.targets):
            return [float(x) for x in ast.literal_eval(node.value)]
    raise SystemExit('FATAL: BIN_EDGES_MS not found in analyze_gap.py')


def _finite(value):
    if isinstance(value, np.ndarray):
        return _finite(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def save_json(path, value):
    """Atomic strict-JSON write; non-finite floats become null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(_finite(value), indent=2, allow_nan=False), encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def load_json(path):
    path = require(path)
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise SystemExit('FATAL: malformed json %s: %s' % (ascii(str(path)), ascii(str(exc))))


def save_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_bytes(text.encode('utf-8'))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------ progress
def eta_seconds(done, total, elapsed):
    """Remaining seconds at the mean pace so far; None before the first completed unit."""
    if done <= 0 or total <= 0 or elapsed < 0:
        return None
    return max(0.0, float(elapsed) / float(done) * float(total - done))


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return 'nan' if not math.isfinite(value) else ('%.6g' % value)
    if value is None:
        return '-'
    return str(value)


def console_line(phase, done, total, elapsed, eta, fields):
    parts = ['B129', 'phase=' + str(phase), 'done=%d/%d' % (done, total), 'elapsed=%.0fs' % elapsed,
             'eta=' + ('-' if eta is None else '%.0fs' % eta)]
    parts += [str(k) + '=' + _fmt(v) for k, v in fields.items() if not isinstance(v, (dict, list, tuple))]
    return ' '.join(parts).encode('ascii', 'replace').decode('ascii')


def progress(phase, done, total, t0, **fields):
    """Write OUT/progress.json, append OUT/events.jsonl and print one ASCII line."""
    elapsed = time.time() - t0
    eta = eta_seconds(done, total, elapsed)
    record = _finite({'unix': time.time(), 'phase': phase, 'done': int(done), 'total': int(total),
                      'elapsed_s': elapsed, 'eta_s': eta, **fields})
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / 'progress.json', record)
    with (OUT / 'events.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + '\n')
    print(console_line(phase, done, total, elapsed, eta, fields), flush=True)
    return record


# ------------------------------------------------------------------------------------------ bins
def bin_index(x, edges, lo=0.0, lowest_closed_at=None):
    """Right-closed bins (lo, e0], (e0, e1], ..., plus the open bin (e_last, inf), as compare_baselines.py.

    lowest_closed_at (must equal lo) makes the first bin closed on the left: [lo, e0]. Values in no bin
    (NaN, <= lo) get -1. Returns (index array, labels) with labels '(lo,ub]', '[lo,ub]' and '(last,inf)'.
    """
    x = np.asarray(x, dtype=np.float64)
    if lowest_closed_at is not None and float(lowest_closed_at) != float(lo):
        raise ValueError('lowest_closed_at must equal lo')
    bounds = [float(lo)] + [float(e) for e in edges] + [float('inf')]
    idx = np.full(x.shape, -1, dtype=np.int64)
    labels = []
    with np.errstate(invalid='ignore'):
        for j in range(len(bounds) - 1):
            low, ub = bounds[j], bounds[j + 1]
            if ub == float('inf'):
                sel = x > low
                label = '(%g,inf)' % low
            else:
                sel = (x > low) & (x <= ub)
                label = '(%g,%g]' % (low, ub)
            if j == 0 and lowest_closed_at is not None:
                sel = sel | (x == low)
                label = '[%g,%g]' % (low, ub)
            idx[sel] = j
            labels.append(label)
    return idx, labels


# ------------------------------------------------------------------------------------------ cluster bootstrap
def rng_for(name, seed=A_SEED):
    """One stream per named quantity, so results do not depend on evaluation order (pattern of common75.rng_for)."""
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


def cluster_draws(n_shots, B, rng):
    """(B, n_shots) matrix of resampled cluster positions."""
    return rng.integers(0, int(n_shots), size=(int(B), int(n_shots)))


def _summary(point, draws, n_rows, n_shots):
    draws = np.asarray(draws, dtype=np.float64)
    finite = np.isfinite(draws)
    dropped = int((~finite).sum())
    if finite.any():
        lo, hi = (float(v) for v in np.percentile(draws[finite], [2.5, 97.5]))
    else:
        lo, hi = float('nan'), float('nan')
    excludes = bool(math.isfinite(lo) and math.isfinite(hi) and (lo > 0.0 or hi < 0.0))
    return {'point': float(point), 'ci95': [lo, hi], 'n_rows': int(n_rows), 'n_shots': int(n_shots),
            'excludes_zero': excludes, 'n_nonfinite_draws_dropped': dropped}


def ratio_ci(shot, num, den, idx, one_minus=True):
    """Clustered ratio sum(num)/sum(den) over per-shot sums; with one_minus the skill 1 - sum num / sum den."""
    shots, sn, _ = BC._per_shot_sums(shot, np.asarray(num, dtype=np.float64))
    _, sd, _ = BC._per_shot_sums(shot, np.asarray(den, dtype=np.float64))
    if idx.shape[1] != len(shots):
        raise ValueError('draw matrix does not match the number of shots')
    with np.errstate(invalid='ignore', divide='ignore'):
        point = sn.sum() / sd.sum()
        draws = sn[idx].sum(axis=1) / sd[idx].sum(axis=1)
    if one_minus:
        point, draws = 1.0 - point, 1.0 - draws
    return _summary(point, draws, len(num), len(shots))


def mean_ci(shot, x, idx):
    """Clustered mean sum(x)/count over per-shot sums."""
    shots, sx, cnt = BC._per_shot_sums(shot, np.asarray(x, dtype=np.float64))
    if idx.shape[1] != len(shots):
        raise ValueError('draw matrix does not match the number of shots')
    with np.errstate(invalid='ignore', divide='ignore'):
        point = sx.sum() / cnt.sum()
        draws = sx[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return _summary(point, draws, len(x), len(shots))


def dual_ci(fn, name, clus, discharge, *arrays, B=A_BOOT_B, **kw):
    """Interval of record over shot clusters (rng name) and, beside it, over discharges (rng name + ':discharge')."""
    out = {}
    for tag, shot, suffix in (('cluster', clus, ''), ('discharge', discharge, ':discharge')):
        n = len(np.unique(shot))
        out[tag] = fn(shot, *arrays, cluster_draws(n, B, rng_for(name + suffix)), **kw)
    rec = dict(out['cluster'])
    rec['n_clusters'] = rec.pop('n_shots')
    rec['ci95_discharge'] = out['discharge']['ci95']
    rec['excludes_zero_discharge'] = out['discharge']['excludes_zero']
    rec['n_discharges'] = out['discharge']['n_shots']
    rec['n_nonfinite_draws_dropped_discharge'] = out['discharge']['n_nonfinite_draws_dropped']
    rec['rng'] = name
    rec['B'] = int(B)
    return rec


def paired_bin_diff(shot, se_v, se_b, sel_first, sel_last, rng, B):
    """skill(last bin) - skill(first bin), skill = 1 - sum se_v / sum se_b, with shots resampled jointly for both
    bins (a shot absent from a bin contributes zero sums to it)."""
    sel_first = np.asarray(sel_first, dtype=bool)
    sel_last = np.asarray(sel_last, dtype=bool)
    if (sel_first & sel_last).any():
        raise ValueError('bins overlap')
    u = sel_first | sel_last
    shots, inv = np.unique(np.asarray(shot)[u], return_inverse=True)
    n = len(shots)
    f, l = sel_first[u], sel_last[u]
    v = np.asarray(se_v, dtype=np.float64)[u]
    b = np.asarray(se_b, dtype=np.float64)[u]
    vf = np.bincount(inv, weights=np.where(f, v, 0.0), minlength=n)
    bf = np.bincount(inv, weights=np.where(f, b, 0.0), minlength=n)
    vl = np.bincount(inv, weights=np.where(l, v, 0.0), minlength=n)
    bl = np.bincount(inv, weights=np.where(l, b, 0.0), minlength=n)
    with np.errstate(invalid='ignore', divide='ignore'):
        point = (1.0 - vl.sum() / bl.sum()) - (1.0 - vf.sum() / bf.sum())
        idx = rng.integers(0, n, size=(int(B), n))
        draws = (1.0 - vl[idx].sum(1) / bl[idx].sum(1)) - (1.0 - vf[idx].sum(1) / bf[idx].sum(1))
    return _summary(point, draws, int(u.sum()), n)


def judge(ci, predicted='negative', labels=('HOLDS', 'DOES NOT HOLD', 'NULL')):
    """Map a 95% interval to a status: labels[0] if it lies on the predicted side of zero, labels[1] if on the
    other side, labels[2] if it contains zero, 'NOT READ' if missing or non-finite."""
    if ci is None or len(ci) != 2 or any(v is None for v in ci):
        return 'NOT READ'
    lo, hi = float(ci[0]), float(ci[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return 'NOT READ'
    neg, pos = hi < 0.0, lo > 0.0
    if predicted == 'negative':
        return labels[0] if neg else (labels[1] if pos else labels[2])
    if predicted == 'positive':
        return labels[0] if pos else (labels[1] if neg else labels[2])
    raise ValueError('predicted must be negative or positive')


def quartiles(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'q25': None, 'median': None, 'q75': None, 'n_finite': 0}
    q25, med, q75 = (float(v) for v in np.percentile(x, [25.0, 50.0, 75.0]))
    return {'q25': q25, 'median': med, 'q75': q75, 'n_finite': int(len(x))}
