"""Aggregate-only arithmetic and causal rolling input summaries."""
import hashlib,json
from pathlib import Path
import numpy as np


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf8')


def summaries(x,valid,start,time,clock=True):
    n=len(x);q=np.arange(n);left=np.maximum(start,q-126);length=q-left+1
    def total(value):
        prefix=np.vstack([np.zeros((1,value.shape[1])),np.cumsum(value,axis=0,dtype=np.float64)])
        return prefix[q+1]-prefix[left]
    mean=total(x)/length[:,None];var=np.maximum(total(x*x)/length[:,None]-mean*mean,0)
    parts=[x,mean,np.sqrt(var),x-x[left],valid.astype(float),1-total(valid.astype(float))/length[:,None]]
    if clock:parts.extend([length[:,None]/127,np.log1p(time-time[left])[:,None]])
    result=np.concatenate(parts,axis=1);assert np.isfinite(result).all();return result


def bootstrap(group,draws=20000):
    unique,inverse=np.unique(group,return_inverse=True);counts=np.bincount(inverse)
    weights=np.random.default_rng(16020261208).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=draws)
    return unique,inverse,counts,weights


def mean_interval(values,inverse,counts,weights):
    sums=np.bincount(inverse,weights=values,minlength=len(counts));rep=(weights@sums)/(weights@counts)
    assert np.isclose(sums.sum(),np.sum(values,dtype=np.float64))
    for i in range(3):assert np.isclose(rep[i],sum(float(weights[i,j])*float(sums[j]) for j in range(len(counts)))/sum(int(weights[i,j])*int(counts[j]) for j in range(len(counts))))
    return dict(point=float(np.mean(values)),ci95=np.quantile(rep,[.025,.975]).tolist())


def paired_mse(candidate,reference,truth,group):
    unique,inv,n,w=bootstrap(group);a=(candidate-truth)**2;b=(reference-truth)**2
    sa=np.bincount(inv,weights=a);sb=np.bincount(inv,weights=b)
    values=100*((w@sa)/(w@sb)-1);lo,hi=np.quantile(values,[.025,.975])
    return dict(rows=len(truth),groups=len(unique),MSE_change_percent=float(100*(a.mean()/b.mean()-1)),ci95=[float(lo),float(hi)],excludes_zero=bool(lo>0 or hi<0))
