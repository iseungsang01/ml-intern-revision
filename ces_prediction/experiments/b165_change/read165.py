"""Evaluate frozen predictions against measured within-shot changes."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / 'data/maintenance/b165_change'
BASE = ROOT / 'data/maintenance/local_162_163/base'
GRID = ROOT / 'data/maintenance/b159_local_runtime/inputs/.b73/grid.npz'


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pairs(times, files, lag):
    matched, current = [], []
    for file in np.unique(files):
        indices = np.flatnonzero(files == file)
        t = times[indices]
        assert np.all(np.diff(t) > 0)
        target = t - lag
        right = np.searchsorted(t, target).clip(0, len(t)-1)
        left = (right-1).clip(0)
        earlier = np.where(abs(t[left]-target) <= abs(t[right]-target), left, right)
        use = (t[earlier] < t) & (abs(t[earlier]-target) <= .00500000001)
        matched.extend(indices[earlier[use]])
        current.extend(indices[use])
    return np.asarray(matched), np.asarray(current)


def main():
    primary = read(BASE/'report.json')
    ablation = read(WORK/'report.json')
    for path in (BASE, WORK):
        audit = read(path/'checks.json')
        assert audit['all_pass'] and audit['report_sha256'] == sha(path/'report.json')
    assert primary['support_sha256'] == ablation['support_sha256'] == sha(BASE/'TEST_support.npz')
    assert primary['prediction_sha256'] == sha(BASE/'TEST_predictions.npz')
    assert ablation['prediction_sha256'] == sha(WORK/'predictions.npz')
    assert primary['protocol']['grid_sha256'] == sha(GRID)
    with np.load(BASE/'TEST_support.npz') as s, np.load(GRID) as grid:
        i, y, groups, files = (s[k] for k in ('gi','truth','group','file'))
        assert np.array_equal(grid['ti'][i], y)
        assert np.array_equal(grid['fidx'][i], files)
        times = grid['time'][i]
    with np.load(BASE/'TEST_predictions.npz') as b, np.load(WORK/'predictions.npz') as c:
        models = {k: b[k] for k in ('TCN','TCN_BES','TRAIN_mean')}
        models['TCN_current'] = c['TCN_current']
    assert all(v.shape == y.shape and np.isfinite(v).all() for v in models.values())
    results = {}
    for ms in (20, 100, 300):
        left, right = pairs(times, files, ms/1000)
        assert np.array_equal(groups[left], groups[right])
        delta = y[right]-y[left]
        predictions = {k: v[right]-v[left] for k,v in models.items()}
        result = {}
        for key, use in [('mae',np.ones(len(delta),bool)),('up',delta>=100),('down',delta<=-100)]:
            vals = {k: (abs(v[use]-delta[use]) if key=='mae' else
                        (100*(v[use]>0) if key=='up' else 100*(v[use]<0))) for k,v in predictions.items()}
            unique, inv = np.unique(groups[right][use], return_inverse=True)
            count = np.bincount(inv)
            weights = np.random.default_rng(165).multinomial(len(unique), np.full(len(unique), 1/len(unique)), 10000)
            def stat(x):
                draws = (weights @ np.bincount(inv,weights=x)) / (weights @ count)
                ci = np.percentile(draws,[2.5,97.5])
                return dict(value=float(x.mean()), ci95=ci.tolist(), excludes_zero=bool(ci[0]>0 or ci[1]<0))
            result[key] = dict(pairs=int(use.sum()), groups=len(unique),
                models={k:stat(v) for k,v in vals.items()}, contrasts={
                    f'{a}/{b}':stat(vals[a]-vals[b]) for a,b in [('TCN','TCN_current'),('TCN_BES','TRAIN_mean')]})
        results[str(ms)] = result
    report = dict(batch='B165', results=results, grid_sha256=sha(GRID),
                  base_report_sha256=sha(BASE/'report.json'), ablation_report_sha256=sha(WORK/'report.json'),
                  legacy_designs={f'V{i}':'NOT RUN' for i in range(1,5)})
    (WORK/'change_results.json').write_text(json.dumps(report,indent=2)+'\n')
    for ms,result in results.items():
        print(ms, {k:(v['pairs'],{m:round(n['value'],2) for m,n in v['models'].items()},v['contrasts']) for k,v in result.items()})


if __name__ == '__main__':
    main()
