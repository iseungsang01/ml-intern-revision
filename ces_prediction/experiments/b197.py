"""B197 and PREREGISTRATION_B197_A1.md. Run from repository root."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import numpy as np
import pandas as pd


def measure(path, mast):
    if mast:
        with np.load(path) as z:
            r = z['act_majorradius']
            if not np.isfinite(r).any() or np.nanmin(abs(r-1.30)) > .02:
                return 'radius'
            k = np.nanargmin(abs(r-1.30))
            t = z['act_time'].astype(float)
            y = z['act_ss_temperature'][:, k].astype(float)
            e = z['act_ss_temperature_error'][:, k]
            y[~((e > 0) & (e <= .5*y))] = np.nan
            if not {'anb_time','anb_ss_sum_power'} <= set(z.files):
                u = x = np.array([])
            else:
                u, x = z['anb_time'], z['anb_ss_sum_power']
    else:
        d = pd.read_csv(path, usecols=['time','CES_TI','BES_0105'])
        t = u = d.time.to_numpy()
        y, x = d.CES_TI.to_numpy(), d.BES_0105.to_numpy()
    good = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t, y = t[good], np.log(y[good])
    if len(t) < 6:
        return 'few_labels'
    if not np.all(np.diff(t)>0):
        return 'time_order'
    ends = []
    keep = np.ones(len(t), bool)
    for lag in [.02,.10]:
        q = t + lag
        j = np.searchsorted(t,q).clip(1,len(t)-1)
        j -= abs(t[j-1]-q) <= abs(t[j]-q)
        keep &= abs(t[j]-q) <= .002
        ends.append(j)
    if keep.sum() < 5:
        return 'few_pairs'
    good = np.isfinite(u) & np.isfinite(x)
    u, x = u[good].astype(float), x[good].astype(float)
    v = np.full(len(t),np.nan)
    if len(u) and np.all(np.diff(u)>0):
        j = np.searchsorted(u,t,'right')-1
        ok = (j>=0) & (t-u[j]<=.002)
        v[ok] = x[j[ok]]
    a, b = [], []
    for j in ends:
        dy, dx = (y[j]-y)[keep], (v[j]-v)[keep]
        a.append(np.median(abs(dy)))
        m = np.isfinite(dx)
        b.append(np.corrcoef(dx[m],dy[m])[0,1] if m.sum()>=5 and
                 np.ptp(dx[m]) and np.ptp(dy[m]) else np.nan)
    return [*a,a[1]-a[0],*b]


def main():
    root = Path('data/raw')
    meta = root/'external/mast/meta/l1_shots.parquet'
    camps = pd.read_parquet(meta,columns=['shot_id','campaign']).set_index('shot_id').campaign.to_dict()
    rng = np.random.default_rng(197)
    report = dict(meta=sha256(meta.read_bytes()).hexdigest(), code=sha256(Path(__file__).read_text().encode()).hexdigest())
    samples = []
    for device, pattern in [('KSTAR','ces/s*.csv'),('MAST','external/mast/act/*.npz')]:
        mast = device=='MAST'
        groups, failures = {'all':[]}, Counter()
        digest = sha256()
        for p in sorted(root.glob(pattern))[::10]:
            shot = int(p.stem.lstrip('s'))
            group = str(camps.get(shot,'unknown')) if mast else str(1+int(shot>31991)+int(shot>32310))
            groups.setdefault(group,[])
            digest.update(p.name.encode()+sha256(p.read_bytes()).digest())
            row = measure(p,mast)
            if isinstance(row,str):
                failures[group+'/'+row] += 1
                continue
            groups[group].append(row)
            groups['all'].append(row)
        if not groups['all']:
            raise ValueError((device,failures))
        out = report[device] = dict(inputs=digest.hexdigest(),excluded=failures)
        for group, rows in groups.items():
            stats = out[group] = {}
            for i,key in enumerate(['abs20','abs100','difference','r20','r100']):
                x = np.asarray(rows).reshape(-1,5)[:,i]
                x = x[np.isfinite(x)]
                stats[key] = [len(x)]
                if len(x)>=5:
                    boot = rng.choice(x,(2000,len(x))).mean(1)
                    stats[key].extend([x.mean(),*np.quantile(boot,[.025,.975])])
                    if group=='all' and i==2:
                        samples.append((x.mean(),boot))
    (k,a),(m,b) = samples
    report['contrast'] = [m-k,*np.quantile(b-a,[.025,.975])]
    Path('docs/paper/evidence/b197.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
