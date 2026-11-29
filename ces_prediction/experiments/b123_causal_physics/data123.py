"""Actual full causal segments and left-held exact slowing-down filter states."""
import hashlib
import random
import zlib
import numpy as np
import pandas as pd
import torch
import common123 as C

def filter_power(t,p):
    """Exact left-ZOH flow; first value initializes unknown prehistory to steady P0."""
    t=np.asarray(t,dtype='float64');p=np.asarray(p,dtype='float64')
    assert len(t)==len(p)>0 and np.isfinite(p).all() and (p>=0).all()
    out=np.empty((len(t),3),dtype='float64');out[0]=p[0]
    for j in range(1,len(t)):
        dt=t[j]-t[j-1];assert dt>0
        a=np.exp(-dt/np.asarray(C.FILTER_SECONDS))
        out[j]=a*out[j-1]+(1-a)*p[j-1]
    return out

def build(unit):
    C.B.inputs_guard();z=C.B.prepared(unit)
    g=dict(np.load(C.ROOT/'data/.b73/grid.npz',allow_pickle=False))
    rows=dict(np.load(C.ROOT/'data/.b73/rows.npz',allow_pickle=False))
    lookup=np.full(len(g['time']),-1,dtype='int64');lookup[rows['gi']]=np.arange(len(rows['gi']))
    prior=C.read(C.ROOT/'docs/paper/b122_pinn.json')['units'][unit]
    invalid=set(C.read(C.ROOT/'data/.b79/checks/validity.json')['invalid_files'])
    raw={};power={};skipped=[]
    for fid in z['identity']['manifest']['train']+z['identity']['manifest']['val']:
        if int(g['shot'][fid]) in invalid:continue
        path=C.ROOT/'data/nbi'/f"s{int(g['shot'][fid])}_NBI.csv"
        f=pd.read_csv(path,usecols=['time','PNB_tot']);at=np.flatnonzero(g['fidx']==fid)
        assert len(f)==len(at) and np.all(np.abs(f['time'].to_numpy()-g['time'][at])<=1e-4)
        p=np.full(len(g['time']),np.nan);p[at]=f['PNB_tot'].to_numpy()
        power[fid]=p[at];raw[path.relative_to(C.ROOT).as_posix()]=C.sha(path)
    # Frozen B122 common supports permit a direct contextual comparison, while the
    # new neural twins all receive the full real prefix, not three snapshots.
    oldpath=C.ROOT/'data/.b122/fits'/unit/'control/validation.npz'
    receipt=C.read(oldpath.parent/'complete.json')
    assert C.sha(oldpath)==receipt['files']['validation.npz']
    record=C.read(C.ROOT/'docs/paper/b122_pinn.json')
    assert C.sha(oldpath.parent/'complete.json')==record['fit_receipts'][f'fits/{unit}/control/complete.json']
    old=dict(np.load(oldpath,allow_pickle=False))
    val_support={r:old['row_idx'][old['rule']==i] for i,r in enumerate(C.RULES)}
    result={role:{r:[] for r in C.RULES} for role in ('train','val')};refs={}
    stats=z['identity']['stats'];mu,sd=stats['ti_mu'],stats['ti_sd']
    for role in ('train','val'):
        for rule in C.RULES:
            for s in z[role][rule]:
                fid=int(s['fidx']);idx=s['gi'];n=len(idx)
                if fid not in power:continue
                at=np.flatnonzero(g['fidx']==fid);pos=np.searchsorted(at,idx)
                assert np.array_equal(at[pos],idx)
                p=power[fid][pos]
                if not (np.isfinite(p).all() and (p>=0).all()):
                    if rule==C.RULES[0]:skipped.append({'role':role,'fidx':fid,'segment':int(s['segment']),'reason':'nonfinite_or_negative_power_in_prefix'})
                    continue
                fast=np.column_stack((s['x'],p/5.,filter_power(g['time'][idx],p)/5.)).astype('float32')
                has=fast[:,18]>.5;anchor=(fast[:,16]*sd+mu)/1000.
                if (anchor[has]<=0).any():
                    if rule==C.RULES[0]:skipped.append({'role':role,'fidx':fid,'segment':int(s['segment']),'reason':'nonpositive_visible_anchor'})
                    continue
                ri=lookup[idx];mask=s['mask'][:,0]&np.isfinite(g['ti'][idx])&(ri>=0)
                if role=='val':mask &= np.isin(ri,val_support[rule])
                if not mask.any():continue
                result[role][rule].append({'x':fast,'truth':g['ti'][idx].astype('float64'),
                    'mask':mask,'gi':idx,'row_idx':ri,'fidx':fid,'segment':s['segment'],
                    'cluster':np.where(ri>=0,rows['clus'][np.maximum(ri,0)],-1)})
            assert result[role][rule],(role,rule,'no real data')
    train_keys=set.intersection(*[{(s['fidx'],s['segment']) for s in result['train'][r]} for r in C.RULES])
    assert train_keys
    for rule in C.RULES:
        result['train'][rule]=[s for s in result['train'][rule] if (s['fidx'],s['segment']) in train_keys]
    # Rules must share the exact paired validation rows after segment eligibility.
    common=set.intersection(*[set(np.concatenate([s['row_idx'][s['mask']] for s in result['val'][r]])) for r in C.RULES])
    assert common
    for rule in C.RULES:
        path=C.ROOT/'data/.b105/trees'/unit/(rule+'__F__val.npz')
        ref=dict(np.load(path,allow_pickle=False));order=np.argsort(ref['idx'])
        ids=np.asarray(sorted(common),dtype='int64');pos=np.searchsorted(ref['idx'][order],ids)
        assert np.array_equal(ref['idx'][order[pos]],ids)
        est=ref['est'][order[pos]];est=est[:,0] if est.ndim==2 else est
        refs[rule]={'row_idx':ids,'gp':est,'source':C.sha(path)}
        for s in result['val'][rule]:s['mask'] &= np.isin(s['row_idx'],ids)
    metadata={'unit':unit,'stats':{'ti_mu':mu,'ti_sd':sd},'prepared_sha256':z['artifact_sha256'],
        'raw_nbi_hashes':raw,'prior_support_sha256':C.sha(oldpath),'excluded_segments':skipped,
        'counts':{role:{r:int(sum(s['mask'].sum() for s in ss)) for r,ss in d.items()} for role,d in result.items()},
        'TEST_accessed':False,'filter_seconds':list(C.FILTER_SECONDS),
        'initial_filter_state':'first real segment power; unknown prehistory approximation',
        'support':'B122 common VAL restricted to retrospectively complete nonnegative-NBI segments; full eligible TRAIN labels'}
    return result,refs,metadata

def epoch_segments(data,unit,epoch):
    look={r:{(s['fidx'],s['segment']):s for s in data[r]} for r in C.RULES}
    keys=sorted(set.intersection(*(set(x) for x in look.values())))
    rng=np.random.default_rng([C.SEED,epoch,zlib.crc32(unit.encode())])
    choices=rng.integers(0,7,len(keys))
    selected=[look[C.RULES[int(r)]][key] for key,r in zip(keys,choices)]
    assert selected
    return selected,hashlib.sha256(np.asarray(keys,dtype='int64').tobytes()+choices.astype('int64').tobytes()).hexdigest()

def batches(segments,batch_size=16,shuffle_seed=None):
    order=list(range(len(segments)))
    if shuffle_seed is not None:random.Random(shuffle_seed).shuffle(order)
    for start in range(0,len(order),batch_size):
        ss=[segments[j] for j in order[start:start+batch_size]];n=max(len(s['gi']) for s in ss)
        x=np.zeros((len(ss),n,39),dtype='float32');y=np.zeros((len(ss),n),dtype='float32');mask=np.zeros_like(y,dtype=bool)
        ids=np.full(y.shape,-1,dtype='int64');cluster=np.full(y.shape,-1,dtype='int64');raw=np.full(y.shape,np.nan,dtype='float64')
        for i,s in enumerate(ss):
            m=len(s['gi']);x[i,:m]=s['x'];y[i,:m]=s['truth']/1000.;mask[i,:m]=s['mask']
            ids[i,:m]=s['row_idx'];cluster[i,:m]=s['cluster'];raw[i,:m]=s['truth']
        yield {'x':torch.from_numpy(x),'y':torch.from_numpy(y),'mask':torch.from_numpy(mask),
               'row_idx':ids,'cluster':cluster,'truth_eV':raw,'lengths':np.asarray([len(s['gi']) for s in ss])}
