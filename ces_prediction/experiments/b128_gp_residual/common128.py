"""B128 paths, pinned environment, source guard and progress reporting; no data access on import."""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'b116_temporal'))
import common116 as B

OUT = ROOT / 'data/.b128'
UNITS = B.UNITS
TRAIN_RULES = B.TRAIN_RULES
SEED = 1701
BRANCH_THRESHOLD = 0.80
BRANCHES = {'regularized': {'dropout': 0.2, 'weight_decay': 1e-3},
            'base': {'dropout': 0.0, 'weight_decay': 1e-4}}
ENV = {**B.ENV_PINS, 'CES_B128_TARGET': 'F',
       'CES_B128_SCOPE': 'GP_ANCHORED_RESIDUAL_LSTM_TRAIN_VAL',
       'CES_B128_SEED': str(SEED), 'CES_B128_OUTPUT': str(OUT)}
DIAGNOSTIC_EXTRA = {'CUDA_VISIBLE_DEVICES': '-1'}
PLAN = ROOT / 'docs/paper/b128_plan.md'
FROZEN = ('ces_prediction/experiments/b116_temporal/common116.py',
          'ces_prediction/experiments/b116_temporal/data116.py',
          'ces_prediction/experiments/b116_temporal/models116.py',
          'ces_prediction/experiments/b116_temporal/train116.py',
          'ces_prediction/experiments/b119_anchor_lstm/common119.py',
          'ces_prediction/experiments/b119_anchor_lstm/models119.py',
          'ces_prediction/experiments/b105_merit/trees105.py',
          'ces_prediction/experiments/b75_availability/stage_fits.py',
          'ces_prediction/experiments/b75_availability/common75.py')

read, sha, npz = B.read, B.sha, B.npz


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if hasattr(value, 'item') and getattr(value, 'ndim', 1) == 0:
        return _finite(value.item())
    return value


def save(path, value):
    """Atomic JSON write; non-finite floats become null so the file stays strict JSON."""
    B.save(path, _finite(value))


def atomic_npz(path, values):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def committed_sha(rel):
    done = subprocess.run(['git', 'show', 'HEAD:' + rel], cwd=ROOT, capture_output=True)
    # A guarded file that exists but is not in HEAD (for example a draft addendum saved in place) fails here;
    # registration section 9: drafts are written outside ces_prediction/experiments/ and copied in at commit time.
    assert done.returncode == 0, 'Guarded source not in HEAD: ' + rel
    return hashlib.sha256(done.stdout).hexdigest()


def source_guard():
    """Every B128 file and every imported frozen file must equal its committed blob."""
    import data116
    registration = HERE.parent / 'PREREGISTRATION_B128.md'
    assert registration.is_file(), 'Committed B128 registration required'
    assert PLAN.is_file(), 'Committed B128 plan required'
    paths = [*sorted(HERE.glob('*.py')), *sorted(HERE.parent.glob('PREREGISTRATION_B128*.md')), PLAN,
             *(ROOT / rel for rel in FROZEN)]
    result = {}
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        assert committed_sha(rel) == sha(path), 'Uncommitted source: ' + rel
        result[rel] = sha(path)
    frozen = data116.source_guard()
    return {**{'frozen_b105:' + k: v for k, v in frozen.items()}, **result}


def py_sources(sources):
    """The .py part of a source_guard() record. Stages compare only this part (registration section 9), so that
    committing PREREGISTRATION_B128_ADDENDUM1.md or the plan while the chain runs does not stop it."""
    return {k: v for k, v in sources.items() if k.endswith('.py')}


def same_code(recorded, current):
    return py_sources(recorded) == py_sources(current)


def child_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith('CES_')}
    env.update(ENV)
    env.update(extra or {})
    return env


def configure_env(extra=None):
    for key, value in {**ENV, **(extra or {})}.items():
        assert os.environ.get(key) == value, 'Unpinned environment: ' + key
    stray = sorted(k for k in os.environ if k.startswith('CES_') and k not in ENV)
    assert not stray, 'Unregistered CES_ variable: ' + ','.join(stray)
    return {k: os.environ[k] for k in sorted({**ENV, **(extra or {})})}


def eta_seconds(done, total, elapsed):
    """Remaining seconds at the mean pace so far; None before the first completed unit."""
    if done <= 0 or total <= 0 or elapsed < 0:
        return None
    return max(0.0, float(elapsed) / float(done) * float(total - done))


def branch_from_ratio(g):
    """Registered branch rule: G_direct <= 0.80 -> regularized, otherwise base."""
    g = float(g)
    if not math.isfinite(g) or g <= 0:
        raise ValueError('G_direct must be finite and positive')
    return 'regularized' if g <= BRANCH_THRESHOLD else 'base'


MIN_EPOCHS, MAX_EPOCHS, FIT_SECONDS = 50, 200, 6 * 3600
LOW_LR, LOW_LR_STREAK, PATIENCE_EPOCHS, SIGNIFICANT = 1e-5, 10, 20, 0.999


def stop_counters(scores, lrs_used):
    """B117/B119 stopping rule per completed epoch (pure; scores are seven-rule VAL MSE, lrs the lr actually used)."""
    assert len(scores) == len(lrs_used)
    significant_best, last_significant, streak, rows = float('inf'), 0, 0, []
    for epoch, (score, lr) in enumerate(zip(scores, lrs_used), 1):
        score = float(score)
        if score < significant_best * SIGNIFICANT:
            significant_best, last_significant = score, epoch
        streak = streak + 1 if float(lr) <= LOW_LR else 0
        since = epoch - last_significant
        rows.append({'epoch': epoch, 'significant_best': significant_best, 'last_significant_epoch': last_significant,
                     'low_lr_streak': streak, 'epochs_since_significant': since,
                     'converged': epoch >= MIN_EPOCHS and streak >= LOW_LR_STREAK and since >= PATIENCE_EPOCHS})
    return rows


def epoch_etas(completed_epochs, epoch_seconds, elapsed, budget_seconds):
    """ETA to the minimum-epoch boundary and to the safety cap from the mean completed epoch time."""
    if completed_epochs <= 0:
        return {'mean_epoch_s': None, 'eta_min_epochs_s': None, 'eta_cap_s': None}
    mean = float(epoch_seconds) / completed_epochs
    to_cap = min(mean * max(0, MAX_EPOCHS - completed_epochs), max(0.0, budget_seconds - elapsed))
    return {'mean_epoch_s': mean, 'eta_min_epochs_s': mean * max(0, MIN_EPOCHS - completed_epochs),
            'eta_cap_s': to_cap}


def _fmt(value):
    if isinstance(value, float):
        return 'nan' if not math.isfinite(value) else ('%.6g' % value)
    if value is None:
        return '-'
    return str(value)


def console_line(phase, fields):
    parts = ['B128', 'phase=' + str(phase)]
    parts += [str(k) + '=' + _fmt(v) for k, v in fields.items() if not isinstance(v, (dict, list, tuple))]
    return ' '.join(parts).encode('ascii', 'replace').decode('ascii')


def progress(phase, **fields):
    record = _finite({'unix': time.time(), 'phase': phase, **fields})
    OUT.mkdir(parents=True, exist_ok=True)
    B.save(OUT / 'progress.json', record)
    with (OUT / 'events.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + '\n')
    print(console_line(phase, fields), flush=True)
    return record
