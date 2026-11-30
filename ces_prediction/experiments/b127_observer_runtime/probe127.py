"""CPU-only actual-row runtime/equation probe, no optimization or VAL score."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import sys,time,hashlib,subprocess,json
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b125_untried'))
import common125 as C
import data125 as D
from models125 import Model,numpy_forward
from hybrid127 import HybridModel
OUT=ROOT/'data/.b127'


def main():
    torch.set_num_threads(2);sources=C.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B127.md']:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==C.sha(p);sources[rel]=C.sha(p)
    OUT.mkdir(exist_ok=True)
    with (OUT/'started.json').open('x',encoding='utf8') as f:json.dump({'started':time.time(),'sources':sources},f)
    unit=C.UNITS[0];data,refs,meta=D.build(unit)
    folder=C.folder(unit,'observer_continuous');checkpoint=folder/'latest.pt'
    # An atomically saved validated checkpoint; take one immutable local copy.
    payload=checkpoint.read_bytes();copy=OUT/'input_checkpoint.pt';copy.write_bytes(payload)
    state=torch.load(copy,map_location='cpu',weights_only=False);weights=state['model']
    batch=next(D.batches(data['train']['D10'],batch_size=4))
    x=batch['x'];mask=batch['mask'];target=batch['y'];sd=meta['stats']['ti_sd']/1000.
    assert len(x)>0 and mask.any();reports={};baseline=None
    for cls in (Model,HybridModel):
        m=cls('observer_continuous',meta['stats']['ti_mu'],meta['stats']['ti_sd']);m.load_state_dict(weights)
        samples=[];out=None;grads=None
        for repeat in range(4):
            m.zero_grad(set_to_none=True);start=time.perf_counter();out=m(x)
            loss=(((out[mask]-target[mask])/sd)**2).mean();loss.backward()
            elapsed=time.perf_counter()-start
            assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            if repeat:samples.append(elapsed)
        grads={k:None if p.grad is None else p.grad.detach().numpy().copy() for k,p in m.named_parameters()}
        output=out.detach().numpy().copy()
        if baseline is None:baseline=(output,grads)
        else:
            assert np.allclose(output,baseline[0],atol=3e-5,rtol=1e-4)
            assert all((g is None and baseline[1][k] is None) or (g is not None and baseline[1][k] is not None and np.allclose(g,baseline[1][k],atol=1e-4,rtol=1e-3)) for k,g in grads.items())
        replay=numpy_forward({k:v.numpy() for k,v in weights.items()},x.numpy(),'observer_continuous',meta['stats']['ti_mu'],meta['stats']['ti_sd'])
        assert np.allclose(output,replay,atol=3e-5,rtol=1e-4)
        reports[cls.__name__]={'CPU_full_forward_backward_seconds':samples,'median_seconds':float(np.median(samples)),
            'max_numpy_keV_difference':float(np.max(np.abs(output-replay)))}
    result={'all_pass':True,'scope':'CPU-only actual TRAIN timing and equations; no GPU/hybrid speedup claim',
        'sources':sources,'checkpoint_sha256':hashlib.sha256(payload).hexdigest(),'checkpoint_epoch':len(state['history']),
        'batch_shape':list(x.shape),'observed_targets':int(mask.sum()),'data':meta,'reports':reports,
        'optimizer_updates':0,'VAL_TEST_scores':False,'B125_modified_or_stopped':False,
        'next_gate':'Matched CUDA-vs-hybrid forward/parameter-gradient/stream/recovery equivalence and synchronized timing after exclusive GPU access; no automatic B125 replacement.'}
    C.save(OUT/'cpu_probe.json',result);C.save(ROOT/'docs/paper/b127_cpu_probe.json',result)
    lines=['# B127 observer runtime CPU probe','',result['scope'],'',f"Actual TRAIN batch shape: {list(x.shape)}; checkpoint epoch: {len(state['history'])}.",'',
        '| Runtime | CPU forward+backward median seconds | Max independent NumPy difference keV |','|---|---:|---:|']
    for k,v in reports.items():lines.append(f"| {k} | {v['median_seconds']:.6f} | {v['max_numpy_keV_difference']:.9g} |")
    lines+=['',result['next_gate'],'','No optimization, no model accuracy readout, no GPU use, no modification to B125.']
    (ROOT/'docs/paper/b127_cpu_probe.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({'all_pass':True,'batch_shape':list(x.shape),'reports':reports}))


if __name__=='__main__':main()
