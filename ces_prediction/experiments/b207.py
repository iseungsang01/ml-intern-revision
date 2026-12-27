"""Audit every B203 / B204 BES shot on Elice."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd


def cohort():
    shots = {}
    digest = sha256()
    meta = Path('mast/meta/l1_shots.parquet')
    camps = pd.read_parquet(meta, columns=['shot_id','campaign']).set_index('shot_id').campaign
    digest.update(meta.read_bytes())
    files = list(Path('windows203').glob('*.npz')) + list(Path('recover204').glob('*.windows.npz'))
    for f in sorted(files, key=lambda p:int(p.name.split('.')[0])):
        s = int(f.name.split('.')[0])
        assert s not in shots and camps[s] in ('M8','M9')
        info = json.loads((f.parent/f'{s}.json').read_bytes())
        raw = json.loads(Path(f'bes201/{s}.ok').read_bytes())
        assert info['same_order'] and raw['channels']==[f'channel{i:02}' for i in range(1,33)]
        assert raw['digest']==json.loads(Path(f'windows203/{s}.json').read_bytes())['digest']
        a = (Path('mast/act') if f.parent.name=='windows203' else f.parent)/f'{s}.npz'
        assert sha256(a.read_bytes()).hexdigest()==info['act_hash']
        digest.update(f"{s}:{info['act_hash']}:{raw['digest']}:".encode()+sha256(f.read_bytes()).digest())
        with np.load(f) as data:
            x,y,t,u = [data[k] for k in ('bes','target','time','sensor_time')]
        assert x.shape==(info['rows'],8,32) and np.isfinite(x).all()
        dt = t[:,None]-np.arange(7,-1,-1)*.005-u
        assert (dt>=0).all() and (dt<=.002).all() and (np.diff(t)>0).all()
        with np.load(a) as z:
            r = z['act_majorradius'].astype(float)
            k = np.nanargmin(abs(r-1.30))
            assert abs(r[k]-1.30)<=.02 and r[k]==info['radius']
            q = z['act_time'].astype(float)
            val = z['act_ss_temperature'][:,k].astype(float)
            e = z['act_ss_temperature_error'][:,k]
        good = np.isfinite(q)&np.isfinite(val)&(val>0)&(e>0)&(e<=.5*val)
        q,val = q[good],val[good]
        assert np.all(np.diff(q)>0)
        j = np.searchsorted(q,t)
        assert np.array_equal(q[j],t) and np.array_equal(val[j],y)
        block = np.cumsum(np.diff(q,prepend=-np.inf)>=.5)
        h = np.flatnonzero(val<=3000)
        dup = (np.diff(val[h])==0)&(np.diff(block[h])==0)
        clean = np.isin(j,np.delete(h,np.flatnonzero(dup)+1))
        shots[s] = (camps[s],x,y,t,clean)
    assert len(shots)==890
    return shots,digest.hexdigest()


if __name__=='__main__':
    shots,h = cohort()
    print(h)
    for c in ['M8','M9']:
        rows = [(len(y),int(m.sum())) for g,x,y,t,m in shots.values() if g==c]
        print(c,len(rows),np.sum(rows,0),sum(n>0 for _,n in rows))
