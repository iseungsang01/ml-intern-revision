"""Actual-row matched CUDA/hybrid timing and gradient qualification."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import sys,time,subprocess,hashlib,json,copy,threading
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b125_untried'))
import common125 as C
import data125 as D
from models125 import Model,numpy_forward
from hybrid127 import HybridModel
OUT=ROOT/'data/.b127/cuda2'


def idle():
    import psutil
    allowed={os.getpid()}|{p.pid for p in psutil.Process().parents()};stable=0;deadline=time.time()+7200
    while time.time()<deadline:
        owners=[]
        for p in psutil.process_iter(['pid','cmdline']):
            try:
                if p.info['pid'] not in allowed and any('/ces_prediction/experiments/' in a.replace('\\','/') and a.endswith('.py') for a in (p.info['cmdline'] or [])):owners.append(p.info['pid'])
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        usage=[[int(x.strip()) for x in line.split(',')] for line in raw.strip().splitlines()]
        stable=stable+1 if not owners and all(m<1024 and u<10 for m,u in usage) else 0
        C.save(OUT/'status.json',{'state':'waiting_for_exclusive_GPU','owners':owners,'usage':usage,'stable':stable})
        if stable>=3:return
        time.sleep(10)
    raise RuntimeError('GPU wait deadline, no other process stopped')


def main():
    sources=C.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B127.md',HERE.parent/'PREREGISTRATION_B127_ADDENDUM1.md',HERE.parent/'PREREGISTRATION_B127_ADDENDUM2.md']:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==C.sha(p);sources[rel]=C.sha(p)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'started.json').open('x',encoding='utf8') as f:json.dump({'started':time.time(),'sources':sources},f)
    idle();start=time.time();cases={};hashes={}
    def expire():
        C.save(OUT/'timeout.json',{'error':'Registered one-hour owned probe boundary','production_updates':0})
        os._exit(124)
    timer=threading.Timer(3600,expire);timer.daemon=True;timer.start()
    for unit,kind,cpname in ((C.UNITS[1],'observer_discrete','best.pt'),(C.UNITS[1],'observer_continuous','best.pt'),('V3_q3','observer_discrete','latest.pt')):
        assert time.time()-start<3600
        for k in list(os.environ):
            if k.startswith('CES_'):del os.environ[k]
        os.environ.update(C.ENV);os.environ['CES_B125_UNIT']=unit;C.configure(unit)
        data,refs,meta=D.build(unit);b=next(D.batches(data['train']['D10'],batch_size=16))
        assert b['mask'].any() and b['lengths'][0]>=64
        x=b['x'].cuda();target=b['y'].cuda();mask=b['mask'].cuda();sd=meta['stats']['ti_sd']/1000.
        path=C.folder(unit,kind)/cpname;hashes[str(path.relative_to(ROOT))]=C.sha(path)
        cp=torch.load(path,map_location='cpu',weights_only=False);weights=cp['model'] if cpname=='latest.pt' else cp
        reports={};baseline=None;updated=None
        for cls in (Model,HybridModel):
            m=cls(kind,meta['stats']['ti_mu'],meta['stats']['ti_sd']).cuda();m.load_state_dict(weights)
            times=[]
            for repeat in range(4):
                m.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.perf_counter();p=m(x)
                loss=(((p[mask]-target[mask])/sd)**2).mean();loss.backward();torch.cuda.synchronize()
                if repeat:times.append(time.perf_counter()-t)
            output=p.detach().cpu().numpy();grads={k:None if v.grad is None else v.grad.detach().cpu().numpy().copy() for k,v in m.named_parameters()}
            assert all(v is None or np.isfinite(v).all() for v in grads.values())
            if baseline is None:baseline=(output,grads)
            else:
                assert np.allclose(output,baseline[0],atol=3e-5,rtol=1e-4),'Output mismatch'
                for k,g in grads.items():assert (g is None and baseline[1][k] is None) or (g is not None and baseline[1][k] is not None and np.allclose(g,baseline[1][k],atol=1e-5,rtol=1e-3)),k+' gradient'
            independent=numpy_forward({k:v.numpy() for k,v in weights.items()},b['x'].numpy(),kind,meta['stats']['ti_mu'],meta['stats']['ti_sd'])
            assert np.allclose(output,independent,atol=3e-5,rtol=1e-4)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
            if cpname=='latest.pt':opt.load_state_dict(copy.deepcopy(cp['optimizer']))
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            after={k:v.detach().cpu().numpy().copy() for k,v in m.state_dict().items()}
            if updated is None:updated=after
            else:assert all(np.allclose(v,updated[k],atol=5e-6,rtol=1e-4) for k,v in after.items()),'AdamW step mismatch'
            if cls is HybridModel:
                m.load_state_dict(weights);m.eval();prefix=x[:1,:64]
                with torch.no_grad():
                    full=m(prefix);state=None;seq=[]
                    for j in range(64):
                        pp,state=m.forward_step(prefix[:,j],state);seq.append(pp)
                    assert torch.allclose(full,torch.stack(seq,dim=1),atol=3e-5,rtol=1e-4)
                    first_state=None
                    for j in range(32):_,first_state=m.forward_step(prefix[:,j],first_state)
                    for j in range(32,64):_,first_state=m.forward_step(prefix[:,j],first_state)
                    assert all(torch.allclose(a,b,atol=3e-5,rtol=1e-4) for a,b in zip(state,first_state))
                    _,sequence_state=m._observer_sequence(prefix)
                    assert all(torch.allclose(a,b,atol=3e-5,rtol=1e-4) for a,b in zip(state,sequence_state))
                    assert torch.allclose(full[:,:32],m(prefix[:,:32]),atol=3e-5,rtol=1e-4)
                    padded=torch.cat((prefix,torch.zeros_like(prefix[:,:3])),dim=1)
                    assert torch.allclose(full,m(padded)[:,:64],atol=3e-5,rtol=1e-4)
                    loaded_copy=HybridModel(kind,meta['stats']['ti_mu'],meta['stats']['ti_sd']).cuda();loaded_copy.load_state_dict(m.state_dict());loaded_copy.eval()
                    assert torch.equal(full,loaded_copy(prefix))
            reports[cls.__name__]={'seconds':times,'median_seconds':float(np.median(times)),
                'max_numpy_difference_keV':float(np.max(abs(output-independent))),
                'max_reference_output_difference_keV':float(np.max(abs(output-baseline[0]))),
                'max_reference_gradient_difference':max(float(np.max(abs(g-baseline[1][k]))) for k,g in grads.items() if g is not None)}
        speed=reports['Model']['median_seconds']/reports['HybridModel']['median_seconds']
        cases[unit+'_'+kind]={'batch_shape':list(x.shape),'all_numerical_checks':True,'speedup':speed,'runtimes':reports,'checkpoint':str(path.relative_to(ROOT))}
        C.save(OUT/'progress.json',cases)
    timer.cancel()
    for rel,h in hashes.items():assert C.sha(ROOT/rel)==h
    result={'all_pass':True,'eligible':all(v['speedup']>=1.2 for v in cases.values()),'cases':cases,'sources':sources,
        'production_checkpoint_hashes_unchanged':hashes,'optimizer_steps_production':0,'VAL_TEST_scored':False,
        'limits':'Numerical equivalence within registered tolerances; not bitwise identity or a guarantee of identical long-training trajectories.'}
    C.save(OUT/'audit.json',result);C.save(ROOT/'docs/paper/b127_cuda_probe.json',result)
    lines=['# B127 matched CUDA/hybrid runtime qualification','',result['limits'],'','| Case | Original seconds | Hybrid seconds | Speedup |','|---|---:|---:|---:|']
    for k,v in cases.items():lines.append(f"| {k} | {v['runtimes']['Model']['median_seconds']:.6f} | {v['runtimes']['HybridModel']['median_seconds']:.6f} | {v['speedup']:.3f} |")
    lines+=['',f"Numerical checks passed: True; eligible by all-case >=1.20 gate: {result['eligible']}."]
    (ROOT/'docs/paper/b127_cuda_probe.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({'all_pass':True,'eligible':result['eligible'],'speedups':{k:v['speedup'] for k,v in cases.items()}}))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        OUT.mkdir(parents=True,exist_ok=True);C.save(OUT/'failure.json',{'error':repr(e),'no_retry':True});raise
