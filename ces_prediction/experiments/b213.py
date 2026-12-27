"""Exploratory spectral reconstruction. No test-shot spectroscopy as input."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np
import b208

PIX = np.arange(60)
CARBON = 1.602176634e-19/(12*1.66053906660e-27)
NAMES = ('mean','point','recent','history')


def rows(s,r):
    _,point,y,t,_ = r
    with np.load(f'features212/{s}.npz') as d, np.load(f'spectra211/{s}.npz') as a:
        assert np.array_equal(d['t'],t) and np.array_equal(a['time'],t)
        assert np.array_equal(PIX,a['pixels'])
        spec = a['ss_spectra']
        mass = np.maximum(spec,0)
        good = d['supported'] & np.isfinite(spec).all(1) & (mass.sum(1)>0)
        if not good.any():
            return None
        mass = mass[good]
        x = d['x'][d['j'][good,None]+np.arange(-39,1)]
        n = len(x)
        feats = [np.empty((n,0)),point[good].reshape(n,-1),x[:,-1].reshape(n,-1),
                 x.reshape(n,8,5,-1).mean(2).reshape(n,-1)]
        return (*feats,mass/mass.sum(1,keepdims=True),y[good],d['velocity'][good])


def ridge(x,y,v):
    if not x.shape[1]:
        return np.broadcast_to(y.mean(0),(len(v),y.shape[1]))
    m,sd = x.mean(0),x.std(0)
    sd[sd==0] = 1
    z = (x-m)/sd
    w = np.linalg.solve(z.T@z+.01*len(x)*np.eye(x.shape[1]),z.T@(y-y.mean(0)))
    return (v-m)/sd@w+y.mean(0)


def moments(a):
    mu = a@PIX
    return mu,np.sqrt((a*(PIX-mu[:,None])**2).sum(1))


def w1(a,b):
    return abs((a-b).cumsum(1)).sum(1)


def evaluate(tr,te,path,pilot):
    assert set(tr).isdisjoint(te) and len(te)>=(2 if pilot else 10)
    def join(g):
        return [np.concatenate(r) for r in zip(*g.values())]
    train,test = join(tr),join(te)
    p,y,u = train[-3:]
    q,t,v = test[-3:]
    a,b = np.isfinite(u),np.isfinite(v)
    assert a.any() and b.any()
    true_mu,true_sd = moments(q)
    ids = np.concatenate([np.full(len(r[-1]),s) for s,r in te.items()])
    output = dict(train=list(tr),test=list(te),rows=len(q),velocity_rows=int(b.sum()),metrics={})
    predictions = dict(shot=ids)
    metrics = {}
    for i,name in enumerate(NAMES):
        x,z = train[i],test[i]
        shape = np.maximum(ridge(x,p,z),0)
        assert np.all(shape.sum(1)>0)
        shape = shape/shape.sum(1,keepdims=True)
        mu,sd = moments(shape)
        assert (sd>0).all()
        gauss = np.exp(-.5*((PIX-mu[:,None])/sd[:,None])**2)
        gauss /= gauss.sum(1,keepdims=True)
        logt = ridge(x,np.log(y[:,None]),z).flatten()
        vel = ridge(x[a],u[a,None],z).flatten()
        temp = np.exp(logt)
        assert np.isfinite(temp).all() and np.isfinite(vel).all()
        predictions[name+'_shape'] = shape
        predictions[name+'_Ti'] = temp
        predictions[name+'_velocity'] = vel
        metrics[name] = dict(W1=w1(shape,q),centroid=abs(mu-true_mu),width=abs(sd-true_sd),
                             gaussian_W1=w1(gauss,q),Ti=abs(temp[b]-t[b]),velocity=abs(vel[b]-v[b]),
                             proxy_W2=np.hypot(vel[b]-v[b],np.sqrt(CARBON*temp[b])-np.sqrt(CARBON*t[b])))
    np.savez_compressed(path,**predictions)
    rng = np.random.default_rng(213)
    for k in metrics['point']:
        group = ids[b] if k in ('Ti','velocity','proxy_W2') else ids
        _,j,c = np.unique(group,return_index=True,return_counts=True)
        # te is in strictly ascending shot order
        assert (np.diff(group)>=0).all() and len(j)>=(2 if pilot else 10)
        ix = rng.integers(len(j),size=(2000,len(j)))
        boot = {}
        for name,d in metrics.items():
            vals = np.add.reduceat(d[k],j)/c
            boot[name] = np.r_[vals.mean(),vals[ix].mean(1)]
        def interval(z):
            l,h = np.quantile(z[1:],[.025,.975])
            return [z[0],l,h,bool(l>0 or h<0)]
        output['metrics'][k] = {n:dict(shots=len(j),value=interval(curve),
                                              vs_point=interval(curve-boot['point'])) for n,curve in boot.items()}
    return output


def main(pilot):
    shots,h = b208.b207.cohort()
    assert h==b208.DIGEST
    out = Path('pilot213' if pilot else 'kinetic213')
    out.mkdir()
    data,missing = {},{}
    digest = sha256()
    for s in (list(shots)[:20] if pilot else shots):
        paths = [Path(f'{p}/{s}.npz') for p in ('spectra211','features212')]
        if not paths[0].exists() or (pilot and not paths[1].exists()):
            missing[s] = 'archive unavailable'
            continue
        for p in paths:
            digest.update(p.name.encode()+sha256(p.read_bytes()).digest())
        row = rows(s,shots[s])
        if row is None:
            missing[s] = 'no complete rows'
        else:
            data[s] = row
        if pilot and len(data)==8:
            break
    report = dict(inputs=digest.hexdigest(),code=sha256(Path(__file__).read_bytes()).hexdigest(),
                  missing=missing,results={})
    if pilot:
        assert len(data)==8 and all(shots[s][0]=='M8' for s in data)
        jobs = [('check',list(data)[:6],list(data)[6:])]
    else:
        jobs = b208.splits(shots,False)
    for tag,tr,te in jobs:
        train,test = [{s:data[s] for s in split if s in data} for split in (tr,te)]
        report['results'][tag] = evaluate(train,test,out/(tag+'.npz'),pilot)
        print(tag,len(train),len(test),report['results'][tag]['rows'])
    (out/'report.json').write_text(json.dumps(report,allow_nan=False))
    print('complete')


if __name__=='__main__':
    main('--pilot' in sys.argv)
