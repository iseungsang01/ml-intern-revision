"""Unchanged B123 actual contexts/supports, with a frozen shared-GP comparator."""
import numpy as np
import common124 as C
import data123 as P
batches=P.batches
epoch_segments=P.epoch_segments
filter_power=P.filter_power

def mixture_reference(unit,rule,ids):
    path=C.ROOT/'data/.b105/trees'/unit/(rule+'__F__val__mixture.npz')
    done=C.read(path.parent/'complete.json');assert C.sha(path)==done['files'][path.name]
    r=dict(np.load(path,allow_pickle=False));order=np.argsort(r['idx']);at=np.searchsorted(r['idx'][order],ids)
    assert (at<len(order)).all() and np.array_equal(r['idx'][order[at]],ids)
    gp=r['est'][order[at]];gp=gp[:,0] if gp.ndim==2 else gp
    assert np.isfinite(gp).all()
    return gp,C.sha(path)

def build(unit):
    data,refs,meta=P.build(unit)
    meta={**meta,'extra_comparator':'Frozen internal-TRAIN rule-balanced shared GP residual tree; no new fit'}
    for rule in C.RULES:
        gp,h=mixture_reference(unit,rule,refs[rule]['row_idx'])
        refs[rule]['gp_mixture']=gp
        meta.setdefault('mixture_reference_hashes',{})[rule]=h
    return data,refs,meta
