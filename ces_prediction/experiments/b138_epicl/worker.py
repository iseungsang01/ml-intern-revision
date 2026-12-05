"""Pinned EpICL inference. Never opens VAL score labels."""
from pathlib import Path
import argparse,hashlib,json,time,os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import torch
import joblib
from epicl import EpICLRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'data/.b138'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,p)


def main(unit,weights):
    folder=OUT/unit;assert not (folder/'inference_started.json').exists(),'No blind inference retry'
    export=json.loads((OUT/'export.json').read_text());assert export['all_pass']
    for name in ('train.npz','query.npz'):
        p=folder/name;assert sha(p)==export['files'][p.relative_to(ROOT).as_posix()]
    save(folder/'inference_started.json',{'started':time.time(),'unit':unit})
    with np.load(folder/'train.npz') as z:x=z['X'];y=z['y']
    with np.load(folder/'query.npz') as z:q=z['X'];gi=z['gi']
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(q).all()
    torch.set_num_threads(1);assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.8)
    model=EpICLRegressor(size='small',latent=False,n_estimators=1,kv_cache=True,query_batch_size=1,random_state=0,n_jobs=1,device='cuda',weights=weights)
    t=time.monotonic();model.fit(x,y);torch.cuda.synchronize();cold=time.monotonic()-t
    # Real TRAIN probes only; no held-out labels consulted for qualification or timing.
    px=x[:32];a=np.array([model.predict(v[None,:])[0] for v in px]);b=np.array([model.predict(v[None,:])[0] for v in px[::-1]])[::-1]
    assert np.allclose(a,b,atol=1e-6,rtol=1e-6),'Query call order affected prediction'
    latency=[]
    for v in np.roll(px,7,axis=0):
        torch.cuda.synchronize();t=time.monotonic();model.predict(v[None,:]);torch.cuda.synchronize();latency.append(time.monotonic()-t)
    hgb=HistGradientBoostingRegressor(max_iter=100,early_stopping=False,random_state=135).fit(x,y)
    hpred=hgb.predict(q);joblib.dump(hgb,folder/'HGB_context.joblib');means=np.full(len(q),np.nan);lo=means.copy();hi=means.copy();epi=means.copy();alea=means.copy();start=time.monotonic()
    for j,v in enumerate(q):
        query=v[None,:];means[j]=model.predict(query)[0];ll,hh=model.predict_interval(query,coverage=.95)
        lo[j]=ll[0];hi[j]=hh[0];epi[j]=model.predict_epistemic(query)[0];alea[j]=model.predict_aleatoric(query)[0]
        total=model.predict_std(query)[0]
        assert np.isfinite([means[j],lo[j],hi[j],epi[j],alea[j],total]).all()
        assert lo[j]<=hi[j] and min(epi[j],alea[j])>=0 and np.isclose(epi[j]**2+alea[j]**2,total**2,rtol=1e-5,atol=1e-6)
        if (j+1)%256==0 or j+1==len(q):
            tmp=folder/'predictions.partial.npz'
            np.savez_compressed(tmp,gi=gi,mean=means,lo=lo,hi=hi,epistemic=epi,aleatoric=alea,HGB_context=hpred)
            save(folder/'progress.json',{'completed':j+1,'total':len(q),'seconds':time.monotonic()-start})
    os.replace(folder/'predictions.partial.npz',folder/'predictions.npz')
    save(folder/'inference.json',{'all_pass':True,'prediction_sha256':sha(folder/'predictions.npz'),'query_sha256':sha(folder/'query.npz'),'context_sha256':sha(folder/'train.npz'),'TRAIN_query_order_invariance':True,'single_query_only':True,'context_build_seconds':cold,'latency_GPU_seconds':{'median':float(np.median(latency)),'p99':float(np.quantile(latency,.99)),'n':len(latency),'excludes_acquisition':True},'inference_seconds':time.monotonic()-start,'peak_GPU_MiB':torch.cuda.max_memory_allocated()/2**20})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',required=True);p.add_argument('--weights',required=True);a=p.parse_args();main(a.unit,a.weights)
