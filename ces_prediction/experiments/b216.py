"""Elice B216. Camera adjacency screen with fixed shuffled controls."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import b208

OUT = Path("geometry216")


def read():
    shots,h = b208.b207.cohort()
    assert h==b208.DIGEST
    hashes = {int(l.split()[1]):l.split()[-1] for l in Path('run212.log').read_text().splitlines()
              if l.startswith('done ')}
    cache = {}
    for s,(_,_,y,t,m) in shots.items():
        f = Path(f'features212/{s}.npz')
        assert sha256(f.read_bytes()).hexdigest()==hashes[s]
        with np.load(f) as d:
            assert np.array_equal(t,d['t']) and np.array_equal(y,d['profile'][:,4])
            assert np.array_equal(m,d['clean'][:,4])
            keep = d['supported']
            j = d['j'][keep]
            idx = j[:,None]+np.arange(-39,1)
            assert (idx>=0).all() and (d['bins'][j]<=t[keep]).all()
            x = d['x'][idx,:,:2].astype(np.float32)
            assert np.isfinite(x).all()
            cache[s] = (x,y[keep],t[keep],m[keep])
    return shots,cache


def designs(shots,cache):
    for clean in (True,False):
        data = {}
        for s,(x,y,t,m) in cache.items():
            if clean:
                x,y,t = x[m],y[m],t[m]
            if len(y):
                data[s] = x,y,t
        for tag,a,b in b208.splits(shots,clean):
            tr,te = [{s:data[s] for s in g if s in data} for g in (a,b)]
            assert len(te)>=10 and max(tr)<min(te)
            yield ('clean_' if clean else 'native_')+tag,tr,te,sorted((set(a)|set(b))-data.keys())


def scaled(tr,te):
    x = np.concatenate([r[0] for r in tr.values()])
    z = np.concatenate([r[0] for r in te.values()])
    flat = x.reshape(-1,64)
    q = np.stack([np.quantile(flat[:,i],[.25,.5,.75]) for i in range(64)]).reshape(32,2,3)
    mu = q[:,:,1]
    sd = q[:,:,2]-q[:,:,0]
    std = flat.std(0,dtype=float).reshape(32,2)
    sd = np.where(sd>0,sd,std)
    def convert(v):
        v -= mu.astype(np.float32)
        v /= (3*np.where(sd>0,sd,1)).astype(np.float32)
        v[:,:,sd==0] = 0
        return np.tanh(v,out=v)
    return convert(x),convert(z),dict(center=mu.tolist(),scale=sd.tolist())


def grids():
    r = np.random.default_rng(216)
    return [np.arange(32)]+[r.permutation(32) for _ in range(20)]


def edge_features(x):
    i,j = np.triu_indices(32,1)
    lookup = np.zeros((32,32),int)
    lookup[i,j] = lookup[j,i] = np.arange(len(i))
    idx = []
    for p in grids():
        g = p.reshape(4,8)
        idx.append([lookup[g[:,1:],g[:,:-1]].ravel(),lookup[g[1:],g[:-1]].ravel()])
    out = np.empty((len(x),21,16))
    for start in range(0,len(x),128):
        batch = x[start:start+128].transpose(2,0,1,3)
        a = np.abs(batch[i]-batch[j])
        features = np.concatenate([a[:,:,-1],a.mean(2),a[:,:,-1]**2,(a*a).mean(2)],axis=2)
        for k,(r,c) in enumerate(idx):
            out[start:start+len(batch[0]),k] = np.column_stack([features[r].mean(0),features[c].mean(0)])
    return out


def interval(v):
    a,b = np.quantile(v[1:],[.025,.975])
    return [v[0],a,b,bool(a>0 or b<0)]


def screen(tag,tr,te,missing):
    x,z,stats = scaled(tr,te)
    n = len(x)
    both = np.concatenate([x,z])
    base = np.concatenate([both[:,-1],both.mean(1)],axis=1).reshape(len(both),-1)
    edges = edge_features(both)
    y,t = [np.concatenate([r[1] for r in g.values()]) for g in (tr,te)]
    preds = []
    for k in range(-1,21):
        design = (base if k<0 else np.column_stack([base,edges[:,k]])).astype(float)
        design -= design[:n].mean(0)
        sd = design[:n].std(0)
        design /= np.where(sd>0,sd,1)
        a = design[:n]
        w = np.linalg.solve(a.T@a+n*.01*np.eye(a.shape[1]),a.T@(y-y.mean()))
        preds.append(y.mean()+design[n:]@w)
    err = np.array(preds)-t
    assert np.isfinite(err).all()
    np.save(OUT/(tag+'.npy'),preds)
    counts = np.array([len(r[1]) for r in te.values()])
    start = np.cumsum(np.r_[0,counts])[:-1]
    ix = np.random.default_rng(216).integers(len(te),size=(2000,len(te)))
    report = dict(train=list(tr),test=list(te),excluded=missing,rows=len(t),stats=stats)
    for key in ('MAE','RMSE'):
        curves = []
        for e in err:
            if key=='MAE':
                a = np.add.reduceat(abs(e),start)/counts
                curves.append(np.r_[a.mean(),a[ix].mean(1)])
            else:
                a = np.add.reduceat(e**2,start)
                curves.append(np.sqrt(np.r_[a.sum()/len(e),a[ix].sum(1)/counts[ix].sum(1)]))
        plain,real = curves[:2]
        shuffled = np.mean(curves[2:],0)
        report[key] = dict(plain=interval(plain),grid=interval(real),shuffled=interval(shuffled),
                           grid_minus_shuffle=interval(real-shuffled),grid_minus_plain=interval(real-plain),
                           rank=1+sum(int(a[0]<real[0]) for a in curves[2:]))
    (OUT/(tag+'.json')).write_text(json.dumps(report,allow_nan=False))
    print(tag,len(tr),len(te),report['MAE']['grid_minus_shuffle'])


if __name__=='__main__':
    OUT.mkdir()
    shots,cache = read()
    print('verified',len(shots),sha256(Path(__file__).read_bytes()).hexdigest())
    for args in designs(shots,cache):
        screen(*args)
    print('complete')
