"""B128 read-only data: causal GP anchors per prepared segment, GP+fast (TX) predictions, row alignment.

The causal GP and the TX trees are rebuilt exactly as b105_merit/trees105.py builds them. The .b105 tree VAL
files store R-row indices; R row r maps to the anonymous B112 identity codes[r]. Nothing here fits a model,
and nothing reads TEST rows. Missing files and hash drift fail loudly.
"""
import sys
from functools import lru_cache

import numpy as np

import common128 as C
import data116 as D

sys.path.insert(0, str(C.HERE.parent / 'b75_availability'))
sys.path.insert(0, str(C.HERE.parent / 'b78_sparse'))

SPLITS = ('train', 'val')
TREES = C.ROOT / 'data/.b105/trees'
ANCHORS = C.OUT / 'anchors'


def _require(path):
    if not path.is_file():
        raise FileNotFoundError('Missing real data file: ' + str(path))
    return path


@lru_cache(maxsize=1)
def _ctx():
    import stage_fits as SF
    ctx = SF.Ctx()
    _, raw_rows = D.raw_sources()
    assert np.array_equal(np.asarray(ctx.R['gi']), np.asarray(raw_rows['gi'])), 'R rows differ from raw sources'
    _, codes = D._row_mapping()
    assert len(codes) == len(ctx.R['gi'])
    return ctx


@lru_cache(maxsize=1)
def _unit(unit):
    assert unit in C.UNITS
    manifest = D.load_prepared(unit)['identity']['manifest']
    ctx = _ctx()
    f8, mb, me = ctx.unit_arrays({'fit': manifest['train']})
    istrain = np.isin(ctx.R['fidx'], manifest['train'])
    isval = np.isin(ctx.R['fidx'], manifest['val'])
    istest = np.isin(ctx.R['fidx'], manifest['test'])
    assert not (istrain & isval).any() and not ((istrain | isval) & istest).any()
    return {'f8': f8, 'mb': mb, 'me': me, 'train': istrain, 'val': isval}


@lru_cache(maxsize=1)
def _matrices(unit, rule):
    assert rule in C.TRAIN_RULES
    u = _unit(unit)
    XS, gp = _ctx().matrices(rule, u['f8'], u['mb'], u['me'])
    gp = np.asarray(gp, dtype=np.float64)
    assert gp.ndim == 1 and len(gp) == len(_ctx().R['gi']), 'Unexpected causal GP shape'
    return XS, gp


def causal_gp(unit, rule):
    """Per-R-row causal GP (eV) of one rule, the TX base array."""
    return _matrices(unit, rule)[1]


def anchor_key(split, rule, fidx, segment):
    return split + '__' + rule + '__' + str(int(fidx)) + '__' + str(int(segment))


def _input_hashes():
    provenance = D.C105.prov()
    return {'b105_inputs': dict(provenance['inputs']),
            'private_map_sha256': C.sha(_require(C.ROOT / 'data/colab_b111/private_map.json'))}


def rule_anchors(unit, rule):
    """Anchors, counts and support differences of one rule for both splits; computes this rule's causal GP once."""
    prepared = D.load_prepared(unit)
    lookup, codes = D._row_mapping()
    values, counts, support_diff = {}, {}, {}
    gp = causal_gp(unit, rule)
    for split in SPLITS:
        ids, found = [], []
        rows = labelled = labelled_finite = 0
        for s in prepared[split][rule]:
            gi = np.asarray(s['gi'], dtype=np.int64)
            assert (gi >= 0).all() and (gi < len(lookup)).all()
            ri = lookup[gi]
            ok = ri >= 0
            anchor = np.full(len(gi), np.nan, dtype=np.float64)
            anchor[ok] = gp[ri[ok]]
            key = anchor_key(split, rule, s['fidx'], s['segment'])
            assert key not in values, 'Duplicate segment key: ' + key
            values[key] = anchor
            label = np.asarray(s['mask'])[:, 0]
            rows += len(gi)
            labelled += int(label.sum())
            labelled_finite += int((label & np.isfinite(anchor)).sum())
            keep = ok & np.isfinite(anchor)
            ids.append(codes[ri[keep]])
            found.append(anchor[keep])
        idx, anchor = np.concatenate(ids), np.concatenate(found)
        assert len(idx), 'No finite causal GP anchor: ' + unit + '/' + split + '/' + rule
        idx, first = np.unique(idx, return_index=True)
        anchor = anchor[first]
        support = D.common_row_support(unit, rule, split)
        pos = np.clip(np.searchsorted(idx, support['idx']), 0, len(idx) - 1)
        present = idx[pos] == support['idx']
        both = present & np.isfinite(support['gp'])
        diff = np.abs(anchor[pos][both] - support['gp'][both])
        tag = split + '/' + rule
        counts[tag] = {'segment_rows': rows, 'F_rows': labelled, 'F_rows_finite_anchor': labelled_finite,
                       'support_rows': int(len(support['idx'])),
                       'support_rows_finite_anchor': int(present.sum())}
        support_diff[tag] = {'compared_rows': int(both.sum()),
                             'max_abs_eV': float(diff.max()) if len(diff) else None}
    return values, counts, support_diff


def _merge(parts):
    """Join the rule_anchors() results of all seven rules (dict rule -> result)."""
    assert set(parts) == set(C.TRAIN_RULES), 'Anchors of every rule required'
    values, counts, support_diff = {}, {}, {}
    for rule in C.TRAIN_RULES:
        v, c, d = parts[rule]
        assert not set(v) & set(values), 'Duplicate segment key across rules'
        values.update(v)
        counts.update(c)
        support_diff.update(d)
    return values, counts, support_diff


def _same_anchors(given, cached):
    """True when two anchor dicts hold the same keys and equal arrays (NaN equal to NaN)."""
    return set(given) == set(cached) and all(
        np.array_equal(np.asarray(given[k]), np.asarray(cached[k]), equal_nan=True) for k in given)


def _build_anchors(unit):
    # Rule by rule: _matrices caches one (unit, rule), so each causal GP is computed once per rule.
    return _merge({rule: rule_anchors(unit, rule) for rule in C.TRAIN_RULES})


def anchors(unit, parts=None):
    """Cached float64 causal GP anchors (eV, NaN where absent) keyed by anchor_key(split, rule, fidx, segment).

    parts: optional dict rule -> rule_anchors(unit, rule) already computed by the caller (the diagnostic builds
    them next to the TX items of the same rule, so that each causal GP is computed once). If the cache exists,
    the given parts must equal it.
    """
    assert unit in C.UNITS
    path = ANCHORS / (unit + '.npz')
    receipt_path = ANCHORS / (unit + '.json')
    prepared_sha = D.load_prepared(unit)['artifact_sha256']
    inputs = _input_hashes()
    if path.exists():
        receipt = C.read(_require(receipt_path))
        assert C.sha(path) == receipt['sha256'], 'Anchor cache hash mismatch: ' + unit
        assert receipt['prepared_artifact_sha256'] == prepared_sha and receipt['inputs'] == inputs, 'Anchor inputs drift'
        cached = C.npz(path)
        if parts is not None:
            assert _same_anchors(_merge(parts)[0], cached), 'Anchor cache differs: ' + unit
        return cached, receipt
    values, counts, support_diff = _merge(parts) if parts is not None else _build_anchors(unit)
    C.atomic_npz(path, values)
    receipt = {'unit': unit, 'sha256': C.sha(path), 'segments': len(values), 'counts': counts,
               'support_gp_max_abs_diff_recorded_not_gated': support_diff,
               'prepared_artifact_sha256': prepared_sha, 'inputs': inputs, 'units': 'eV',
               'definition': 'gp of stage_fits.Ctx.matrices(rule) at R row lookup[gi]; NaN without R row or finite gp',
               'TEST_accessed': False}
    C.save(receipt_path, receipt)
    return values, receipt


def tree_receipt(unit):
    folder = TREES / unit
    done = C.read(_require(folder / 'complete.json'))
    return folder, done


def tx_predictions(unit, rule, split):
    """GP+fast (TX) specialized-tree estimates and causal GP on the split rows of trees105.py.

    Returns anonymous idx, R rows, TX estimate, GP, R-row truth (tg_F) and, for VAL, the reproduction record.
    """
    import joblib
    assert unit in C.UNITS and rule in C.TRAIN_RULES and split in SPLITS
    folder, done = tree_receipt(unit)
    name = rule + '__F.joblib'
    assert C.sha(_require(folder / name)) == done['files'][name], 'Tree hash mismatch: ' + unit + '/' + name
    model = joblib.load(folder / name)
    ctx = _ctx()
    XS, gp = _matrices(unit, rule)
    mask = np.asarray(ctx.S['S_F' if rule == 'S' else 'common_F'], dtype=bool)
    rows = np.flatnonzero(_unit(unit)[split] & mask)
    assert len(rows), 'No rows: ' + unit + '/' + rule + '/' + split
    x = XS['TX'][rows]
    assert np.isfinite(x).all() and np.isfinite(gp[rows]).all()
    estimate = gp[rows] + np.asarray(model.predict(x), dtype=np.float64)
    reproduction = None
    if split == 'val':
        stored = rule + '__F__val.npz'
        assert C.sha(_require(folder / stored)) == done['files'][stored], 'Stored VAL hash mismatch: ' + stored
        ref = C.npz(folder / stored)
        ref_est = ref['est'][:, 0] if ref['est'].ndim == 2 else ref['est']
        assert np.array_equal(np.asarray(ref['idx'], dtype=np.int64), rows), 'TX VAL rows differ: ' + stored
        difference = float(np.max(np.abs(estimate - ref_est)))
        assert difference <= 1e-9, 'TX VAL reproduction failed: ' + stored
        reproduction = {'file': stored, 'sha256': done['files'][stored], 'rows': int(len(rows)),
                        'max_abs_eV': difference, 'tolerance_eV': 1e-9}
    _, codes = D._row_mapping()
    truth = np.asarray(ctx.R['tg_F'], dtype=np.float64)[rows]
    return {'idx': codes[rows].astype(np.int64), 'r_rows': rows, 'tx': estimate, 'gp': gp[rows].copy(),
            'truth': truth, 'reproduction': reproduction, 'tree_sha256': done['files'][name]}


def align(idx, values, support, truth=None, truth_atol=1e-6):
    """Values on the exact B112 support order; every support row must exist and truth must agree."""
    idx = np.asarray(idx, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    assert idx.ndim == 1 and idx.shape == values.shape
    assert len(np.unique(idx)) == len(idx), 'Duplicate anonymous rows'
    order = np.argsort(idx)
    ordered = idx[order]
    wanted = np.asarray(support['idx'], dtype=np.int64)
    pos = np.searchsorted(ordered, wanted)
    assert (pos < len(ordered)).all(), 'Missing common-support row'
    assert np.array_equal(ordered[pos], wanted), 'Missing common-support row'
    result = values[order][pos]
    if truth is not None:
        given = np.asarray(truth, dtype=np.float64)[order][pos]
        assert np.allclose(given, support['truth'], rtol=0, atol=truth_atol), 'Truth disagrees with B112 support'
    return result
