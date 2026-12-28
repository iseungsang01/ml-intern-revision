"""Fixed-prediction MAE robustness over all contrasts and folds together."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import sys
import time
import b218 as b


def contrasts(n,tag,ref):
    if n==218:
        with np.load(f'state218/{tag}.npz') as z:
            preds = {k:z[k] for k in z.files}
        pairs = [(k,*k.split('-'),v) for k,v in ref['contrasts'].items()]
    elif n==220:
        out = json.loads(Path(f'replay220/{tag}.json').read_bytes())
        with np.load(f'replay220/{tag}.npz') as z:
            preds = {k:z[k].mean(0) for k in z.files if k!='gate'}
        pairs = [(k+'-grid',k,'grid',v) for k,v in out['delta_vs_grid'].items()]
    else:
        folder = Path('gpu219')/tag
        out = json.loads((folder/'report.json').read_bytes())
        preds = {}
        for p in folder.glob('*.npz'):
            with np.load(p) as z:
                preds[p.stem] = z['predictions'].mean(0)
        pairs = [(k,*k.split('-'),v['MAE']) for k,v in out['metrics'].items() if '-' in k]
    return preds,pairs


def audit(n):
    shots,cache,aux,_,digest = b.load()
    ids = {s:i for i,s in enumerate(shots)}
    records = {}
    columns = []
    def add(key,x,s,ref):
        assert len(x)==ref["shots"]
        r = records[key] = dict(n=len(x))
        if len(x)<10:
            return
        m = x.mean()
        np.testing.assert_allclose(m,ref["value"][0],rtol=1e-5,atol=1e-6)
        loo = (len(x)*m-x)/(len(x)-1)
        r.update(mean=m,max_shift=float(abs(loo-m).max()),
                 flip=bool((np.sign(m)!=np.sign(loo)).any()))
        a = x-m
        norm = np.linalg.norm(a)
        if len(x)<30 or not norm>0:
            return
        r["se"] = float(x.std(ddof=1)/np.sqrt(len(x)))
        col = np.zeros(len(ids))
        col[[ids[i] for i in s]] = a/norm
        columns.append(col)
    for tag,tr,te,_ in b.b216.designs(shots,cache):
        ref = json.loads((b.ROOT/(tag+'.json')).read_bytes())
        assert digest==ref["digest"] and list(te)==ref['test']
        truth = np.concatenate([r[1] for r in te.values()])
        preds,pairs = contrasts(n,tag,ref)
        assert pairs
        _,_,high,_ = b.context(tr,te,aux)
        sizes = np.array([len(r[1]) for r in te.values()])
        starts = np.cumsum(np.r_[0,sizes])[:-1]
        s = np.array(list(te))
        for k,i,j,d in pairs:
            diff = abs(preds[i]-truth)-abs(preds[j]-truth)
            prefix = tag+'/'+k+'/'
            add(prefix+'overall',np.add.reduceat(diff,starts)/sizes,s,d['overall'])
            for col,name in enumerate(b.STATE):
                mask = high[:,col]
                h = np.add.reduceat(mask.astype(int),starts)
                l = sizes-h
                keep = (h>0)&(l>0)
                hi = np.add.reduceat(diff*mask,starts)[keep]/h[keep]
                lo = np.add.reduceat(diff*(~mask),starts)[keep]/l[keep]
                add(prefix+name,hi-lo,s[keep],d[name]['interaction'])
        print(n,tag,len(pairs),flush=True)
    mat = np.column_stack(columns)
    rng = np.random.default_rng(221)
    maxima = []
    for _ in range(100):
        signs = 2*rng.integers(2,size=(200,len(ids)))-1
        maxima.extend(np.abs(signs@mat).max(1))
    cutoff = np.quantile(maxima,.95)
    for r in records.values():
        if 'se' not in r:
            continue
        a = r["mean"]-cutoff*r["se"]
        c = r["mean"]+cutoff*r["se"]
        r.update(interval=[a,c],excludes_zero=bool(a>0 or c<0))
    report = dict(family=n,eligible=len(columns),critical=cutoff,records=records,
                  code=sha256(Path(__file__).read_bytes()).hexdigest())
    with Path(f'audit221_{n}.json').open('x') as f:
        json.dump(report,f,allow_nan=False)
    print('complete',n,len(records),len(columns),cutoff,flush=True)


if __name__=='__main__':
    family = int(sys.argv[1])
    assert family in (218,219,220)
    if family!=218:
        log = Path(f'run{family}.log')
        while not log.read_text().strip().endswith('complete'):
            if not Path('/proc/'+sys.argv[2]).exists():
                raise RuntimeError('upstream missing')
            time.sleep(30)
    audit(family)
