"""Matched beam/Mirnov TCN fits using the frozen optimizer in a private namespace."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,gc,hashlib,json,sys,time,traceback,types
from pathlib import Path
import numpy as np
import torch


def run(args):
    sys.path.insert(0,str(args.frozen_package))
    import data155 as D
    import models155 as M
    import run155 as R
    import data159 as A
    import models159 as C
    from threadpoolctl import threadpool_limits
    manifest=R.load(args.source_root/'information_manifest.json');assert manifest['commit']==args.commit
    for rel,h in manifest['sha256'].items():assert D.sha(args.source_root/rel)==h
    base=R.load(args.base/'report.json');checks=R.load(args.base/'checks.json')
    assert checks['all_pass'] and checks['report_sha256']==D.sha(args.base/'report.json')
    for rel,h in R.load(args.base/'started.json')['sources'].items():assert D.sha(args.frozen_package.parents[2]/rel)==h
    cfg=R.load(args.frozen_package/'config.json');args.out.mkdir(parents=True,exist_ok=True)
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(cfg['pins']);torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(cfg['GPU_memory_fraction'])
    def memory():
        while torch.cuda.mem_get_info()[0]<cfg['minimum_free_GPU_bytes']:
            R.status(args.out,'waiting_GPU_memory');time.sleep(30)
    with threadpool_limits(limits=1):
        R.status(args.out,'loading_aligned_auxiliaries');a=A.Archive(args.data_root,args.nbi_root,cfg)
        assert R.plan(a,cfg)==R.load(args.base/'split.json')
        stats=a.stats(a.dev_groups);core=D.Archive(args.data_root,cfg).stats(a.dev_groups)
        assert all(stats[k]==v for k,v in core.items())
        record=dict(manifest=manifest,raw_sources=a.raw_sources,normalization=stats,
            base_report_sha256=D.sha(args.base/'report.json'),selection_sha256=D.sha(args.base/'selection.json'))
        if (args.out/'started.json').exists():assert R.load(args.out/'started.json')==record
        else:R.save(args.out/'started.json',record)
        widths=M.dimensions(cfg['dropout']);batch=R.load(args.base/'qualification.json')['batch_size']
        epochs=R.load(args.base/'selection.json')['common_epoch'];memory()
        # Qualification uses actual development rows and discarded initial weights.
        cpu=A.Cache(a,stats,a.dev_groups,'cpu');q=a.dev_q[np.linspace(0,len(a.dev_q)-1,batch,dtype=int)];x,l=cpu.windows(q)
        for row,query in enumerate(q):
            start=max(int(a.start[query]),int(query)-126);length=int(l[row])
            assert length==query-start+1 and (a.file[start:query+1]==a.file[query]).all()
            assert (a.t[start:query+1]<=a.t[query]).all() and torch.count_nonzero(x[row,length:])==0
            expected=(a.aux[start:query+1,:2]-np.array(stats['aux_mu'][:2]))/np.array(stats['aux_sd'][:2])
            expected=np.where(a.aux_valid[start:query+1,:2],expected,0.)
            assert np.allclose(x[row,:length,15:17].numpy(),expected,atol=1e-6,rtol=1e-6)
        reference=C.create(C.ARMS[0],cfg['seeds'][0],cfg,widths).state_dict();proof={}
        for arm in C.ARMS:
            model=C.create(arm,cfg['seeds'][0],cfg,widths)
            assert all(torch.equal(v,reference[k]) for k,v in model.state_dict().items())
            masked=C.signal_mask(x,arm)
            assert torch.equal(masked[...,13:15],x[...,13:15]) and torch.equal(masked[...,17:19],x[...,17:19])
            assert torch.equal(masked[...,25:31],x[...,25:31])
            model.eval();R.precision(False)
            with torch.inference_mode():expected=model(x,l).numpy()
            model=model.cuda().train();R.precision(True)
            target=torch.tensor((a.y[q]-stats['target_mu'])/stats['target_sd'],device='cuda',dtype=torch.float32)
            loss=(model(x.cuda(),l.cuda())-target).square().mean();loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
            model.eval();R.precision(False)
            with torch.inference_mode():gpu=model(x.cuda(),l.cuda()).cpu().numpy()
            assert np.allclose(gpu,expected,atol=1e-4,rtol=1e-4),arm
            proof[arm]=dict(parameters=C.count(model),CPU_GPU_max_normalized=float(np.max(np.abs(gpu-expected))))
            del model,loss;gc.collect();torch.cuda.empty_cache()
        R.save(args.out/'qualification.json',dict(all_pass=True,models=proof,real_development_queries=len(q),batch=batch))
        del cpu;gc.collect()
        cache_module=types.SimpleNamespace(**{**D.__dict__,'Cache':A.Cache})
        fit=types.FunctionType(R.fit.__code__,{**R.__dict__,'D':cache_module,'M':C},'fit159')
        for seed in cfg['seeds']:
            for arm in C.ARMS:
                memory();done=fit(a,a.dev_groups,np.array([],np.int64),arm,seed,epochs,cfg,widths,
                    args.out/'final'/(arm+'_s'+str(seed)),args.out,batch)
                previous=R.load(args.base/'final'/('TCN_s'+str(seed))/'complete.json')
                assert all(done[k]==previous[k] for k in ('seed','epochs','updates','rows_per_epoch'))
        seal=dict(weights={p.parent.name:D.sha(p) for p in sorted((args.out/'final').glob('*/model.pt'))},
            selection_sha256=D.sha(args.base/'selection.json'));assert len(seal['weights'])==len(C.ARMS)*len(cfg['seeds'])
        if (args.out/'seal.json').exists():assert R.load(args.out/'seal.json')==seal
        else:R.save(args.out/'seal.json',seal)
        R.status(args.out,'predicting_auxiliary_arms');cache=A.Cache(a,stats,a.dev_groups,'cuda');pred={}
        for arm in C.ARMS:
            values=[]
            for seed in cfg['seeds']:
                key=arm+'_s'+str(seed);model=C.create(arm,seed,cfg,widths).cuda()
                model.load_state_dict(torch.load(args.out/'final'/key/'model.pt',map_location='cpu',weights_only=True))
                pred[key]=R.predict(model,cache,a.test_q,arm,stats,batch);values.append(pred[key]);del model
            pred[arm]=np.mean(values,axis=0)
        np.savez(args.out/'predictions.npz',**pred);del cache;torch.cuda.empty_cache()
        import verify159
        verify159.verify(args,cfg,a,stats,widths,pred,proof)
        R.status(args.out,'verified_complete',report_sha256=D.sha(args.out/'report.json'),checks_sha256=D.sha(args.out/'checks.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','base','frozen-package','data-root','nbi-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:
        import fcntl
        args.out.mkdir(parents=True,exist_ok=True)
        with (args.out/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
    except BaseException:
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/'failure.json').write_text(json.dumps(dict(time=time.time(),traceback=traceback.format_exc()),indent=2)+'\n')
        (args.out/'status.json').write_text(json.dumps(dict(phase='FAILED',updated_utc=time.time()))+'\n');raise
