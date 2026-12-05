"""Read-only real segment caches and bulk GPU gathers; no stochastic operations."""
import time
import numpy as np
import torch

LABELS={}
TABLES={}
CHECKED=set()
METRICS={'label_hits':0,'label_misses':0,'table_hits':0,'table_misses':0,'packs':0}
BASE_LABELS=None
BASE_PACK=None


def skey(s):return (id(s['gi']),len(s['gi']),int(s['gi'][0]),int(s['gi'][-1]))
def tkey(ctx,dev,offset):return (id(ctx),id(ctx.prepared),str(dev),id(offset),float(ctx.stats['ti_mu']),float(ctx.stats['ti_sd']))


def labels(ctx,s):
    key=(id(ctx),skey(s))
    if key not in LABELS:
        LABELS[key]=BASE_LABELS(ctx,s);METRICS['label_misses']+=1
    else:METRICS['label_hits']+=1
    return LABELS[key]


def table(ctx,dev,offset):
    key=tkey(ctx,dev,offset)
    if key in TABLES:METRICS['table_hits']+=1;return TABLES[key]
    segments=ctx.prepared['train']['D10'];lengths=[len(s['gi']) for s in segments]
    size=1+sum(lengths)
    x=np.zeros((size,35),np.float32);age=np.zeros(size,np.float32)
    valid=np.zeros(size,bool);targets={p:np.zeros(size,np.float32) for p in ('ZERO','PRIOR_LOOP')}
    starts={};start=1
    for s,n in zip(segments,lengths):
        starts[skey(s)]=start;y,m=labels(ctx,s);stop=start+n
        x[start:stop]=s['x'];x[start:stop,13:15]=0;x[start:stop,16:]=0
        tm=ctx.G['time'][s['gi']];age[start:stop]=np.log1p(tm-tm[0]);valid[start:stop]=m
        for p in targets:
            anchor=offset[s['gi']] if offset is not None and p=='PRIOR_LOOP' else ctx.stats['ti_mu']
            v=(y-anchor)/ctx.stats['ti_sd'];assert np.isfinite(v[m]).all()
            targets[p][start:stop]=np.where(m,v,0)
        start=stop
    # Row zero is only the already-established sequence padding, never an observation.
    result={'prepared_identity':ctx.prepared,'starts':starts,'valid':valid,'x':torch.from_numpy(x).to(dev),
            'age':torch.from_numpy(age).to(dev),'targets':{p:torch.from_numpy(v).to(dev) for p,v in targets.items()},
            'host_bytes':x.nbytes+age.nbytes+valid.nbytes+sum(v.nbytes for v in targets.values())}
    result['device_bytes']=result['x'].numel()*4+result['age'].numel()*4+sum(v.numel()*4 for v in result['targets'].values())
    TABLES[key]=result;METRICS['table_misses']+=1;return result


def pack(ctx,batch,ys,masks,dev,offset=None):
    t=table(ctx,dev,offset);lens=np.array([len(s['gi']) for s in batch]);steps=int(lens.max())
    j=np.arange(steps)[:,None];starts=np.array([t['starts'][skey(s)] for s in batch])
    index=np.where(j<lens[None,:],j+starts[None,:],0)
    valid=t['valid'][index];counts=valid.sum(1);ends=np.r_[0,np.cumsum(counts)]
    flat=np.concatenate([np.flatnonzero(row) for row in valid]).astype(np.int64)
    gpu_index=torch.from_numpy(index).to(dev);gpu_flat=torch.from_numpy(flat).to(dev)
    result={'x':t['x'][gpu_index],'alive':gpu_index!=0,'age':t['age'][gpu_index],
            'indices':[gpu_flat[int(a):int(b)] for a,b in zip(ends[:-1],ends[1:])],
            'counts':counts,'targets':{p:v[gpu_index] for p,v in t['targets'].items()}}
    key=tkey(ctx,dev,offset)
    if key not in CHECKED:
        reference=BASE_PACK(ctx,batch,ys,masks,dev,offset)
        assert np.array_equal(reference['counts'],counts)
        for name in ('x','alive','age'):assert torch.equal(reference[name],result[name]),name
        for p in result['targets']:assert torch.equal(reference['targets'][p],result['targets'][p]),p
        assert all(torch.equal(a,b) for a,b in zip(reference['indices'],result['indices']))
        CHECKED.add(key)
    METRICS['packs']+=1
    return result


def metrics():
    return {**METRICS,'table_host_bytes':sum(t['host_bytes'] for t in TABLES.values()),
            'table_device_bytes':sum(t['device_bytes'] for t in TABLES.values()),'updated':time.time()}
