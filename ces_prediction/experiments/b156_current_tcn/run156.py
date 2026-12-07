"""Queued, source-qualified B156 fits; the active B155 process is never edited."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,gc,json,sys,time,traceback,types
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b155_validation'))
import data155 as D
import models155 as M
import run155 as R
import models156 as C

load=R.load
save=R.save


def qualified_sources(root,commit):
    manifest=load(root/'source_manifest.json')
    assert manifest['commit']==commit
    for rel,expected in manifest['sha256'].items():
        assert D.sha(root/rel)==expected,rel
    assert any('PREREGISTRATION_B156.md' in k for k in manifest['sha256'])
    return manifest


def dependency(folder):
    if (folder/'failure.json').exists():raise RuntimeError('B155 failed; B156 not launched')
    state=load(folder/'status.json')
    if state['phase']=='FAILED':raise RuntimeError('B155 failed')
    if state['phase']!='verified_complete':return False
    checks=load(folder/'checks.json');seal=load(folder/'seal.json')
    assert checks['all_pass'] and checks['report_sha256']==D.sha(folder/'report.json')
    assert checks['seal_sha256']==D.sha(folder/'seal.json')
    assert seal['selection_sha256']==D.sha(folder/'selection.json')
    assert state['checks_sha256']==D.sha(folder/'checks.json')
    assert state['report_sha256']==D.sha(folder/'report.json')
    return True


def wait_memory(config,out):
    while torch.cuda.mem_get_info()[0]<config['minimum_free_GPU_bytes']:
        R.status(out,'waiting_free_GPU_memory');time.sleep(30)


def qualify(a,config,widths,stats,batch,out):
    q=a.dev_q[np.linspace(0,len(a.dev_q)-1,min(batch,len(a.dev_q)),dtype=int)]
    cpu=D.Cache(a,stats,a.dev_groups,'cpu');x,l=cpu.windows(q)
    masked=C.current_sensors(x,l)
    independent=x.clone()
    for row,n in enumerate(l.tolist()):independent[row,:n-1,:13]=0
    assert torch.equal(masked,independent)
    assert torch.equal(masked[...,13:],x[...,13:])
    rows=torch.arange(len(l));assert torch.equal(masked[rows,l-1],x[rows,l-1])
    changed=x.clone()
    for row,n in enumerate(l.tolist()):
        if n>2:changed[row,:n-1,:13]=x[row,:n-1,:13].flip(0)
    assert torch.equal(C.current_sensors(changed,l),masked)
    model=C.create('TCN_current',config['seeds'][0],config,widths)
    reference=M.create('TCN',config['seeds'][0],config,widths)
    assert C.count(model)==M.count(reference)
    assert all(torch.equal(v,reference.state_dict()[k]) for k,v in model.state_dict().items())
    model.eval();reference.eval();R.precision(False)
    with torch.inference_mode():
        p=model(x,l);direct=reference(independent,l)
    assert torch.equal(p,direct) and torch.isfinite(p).all()
    initial={k:v.clone() for k,v in model.state_dict().items()}
    cuda=model.cuda().train();R.precision(True)
    y=torch.tensor((a.y[q]-stats['target_mu'])/stats['target_sd'],dtype=torch.float32,device='cuda')
    loss=(cuda(x.cuda(),l.cuda())-y).square().mean();loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in cuda.parameters() if v.grad is not None)
    cuda.eval();R.precision(False)
    with torch.inference_mode():gpu=cuda(x.cuda(),l.cuda()).cpu()
    assert torch.allclose(gpu,p,atol=1e-4,rtol=1e-4)
    assert all(torch.equal(v.cpu(),initial[k]) for k,v in cuda.state_dict().items())
    proof=dict(all_pass=True,real_development_rows=len(q),parameters=C.count(model),
        initial_weights_match=True,past_sensor_permutation_invariant=True,current_sensors_preserved=True,
        clock_and_validity_preserved=True,independent_loop_equal=True,finite_gradient=True,
        CPU_GPU_max_normalized=float((gpu-p).abs().max()),discarded_qualification_weights=True)
    save(out/'qualification.json',proof)
    del cpu,model,reference,cuda,loss;gc.collect();torch.cuda.empty_cache()


def run(args):
    assert os.name!='nt','Scientific execution is Elice only'
    manifest=qualified_sources(args.source_root,args.commit)
    args.out.mkdir(parents=True,exist_ok=True)
    while not dependency(args.base):
        R.status(args.out,'waiting_verified_B155');time.sleep(30)
    for rel,expected in load(args.base/'started.json')['sources'].items():
        assert D.sha(args.source_root/rel)==expected,'Frozen B155 source differs: '+rel
    config=load(HERE.parent/'b155_validation/config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(config['pins'])
    started=dict(sources=manifest,dependency_report_sha256=D.sha(args.base/'report.json'),
        dependency_checks_sha256=D.sha(args.base/'checks.json'),selection_sha256=D.sha(args.base/'selection.json'))
    if (args.out/'started.json').exists():assert load(args.out/'started.json')==started
    else:save(args.out/'started.json',started)
    a=D.Archive(args.data_root,config)
    assert R.plan(a,config)==load(args.base/'split.json')
    stats=a.stats(a.dev_groups);widths=M.dimensions(config['dropout'])
    batch=load(args.base/'qualification.json')['batch_size'];epochs=load(args.base/'selection.json')['common_epoch']
    assert epochs in config['candidate_epochs']
    assert torch.cuda.is_available(),'No CPU fitting fallback'
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(config['GPU_memory_fraction'])
    wait_memory(config,args.out)
    qualify(a,config,widths,stats,batch,args.out)
    # A private function-global namespace changes only the new model factory.
    fit=types.FunctionType(R.fit.__code__,{**R.__dict__,'M':C},'fit156')
    for seed in config['seeds']:
        wait_memory(config,args.out)
        folder=args.out/'final'/('TCN_current_s'+str(seed))
        done=fit(a,a.dev_groups,np.array([],np.int64),'TCN_current',seed,epochs,config,widths,folder,args.out,batch)
        old=load(args.base/'final'/('TCN_s'+str(seed))/'complete.json')
        info=load(args.base/'final'/('TCN_s'+str(seed))/'input.json')
        assert info['stats']==stats and info['batch_size']==batch
        assert all(done[k]==old[k] for k in ('seed','epochs','updates','rows_per_epoch'))
    seal=dict(weights={p.parent.name:D.sha(p) for p in sorted((args.out/'final').glob('*/model.pt'))},
        selection_sha256=D.sha(args.base/'selection.json'))
    assert len(seal['weights'])==len(config['seeds'])
    if (args.out/'seal.json').exists():assert load(args.out/'seal.json')==seal
    else:save(args.out/'seal.json',seal)
    R.status(args.out,'predicting_current_sensor_TCN')
    cache=D.Cache(a,stats,a.dev_groups,'cuda');pred={}
    for seed in config['seeds']:
        key='TCN_current_s'+str(seed);model=C.create('TCN_current',seed,config,widths).cuda()
        path=args.out/'final'/key/'model.pt';assert D.sha(path)==seal['weights'][key]
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        pred[key]=R.predict(model,cache,a.test_q,'TCN_current',stats,batch);del model
    pred['TCN_current']=np.mean(list(pred.values()),axis=0)
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(args.out/'predictions.npz',**pred)
    del cache;gc.collect();torch.cuda.empty_cache()
    R.status(args.out,'independent_verification')
    import verify156
    verify156.verify(args,config,a,widths,stats)
    R.status(args.out,'verified_complete',report_sha256=D.sha(args.out/'report.json'),checks_sha256=D.sha(args.out/'checks.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--commit',required=True);args=p.parse_args()
    try:
        import fcntl
        args.out.mkdir(parents=True,exist_ok=True)
        with (args.out/'run.lock').open('a') as lock,threadpool_limits(limits=1):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
    except BaseException:
        save(args.out/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
        R.status(args.out,'FAILED');raise
