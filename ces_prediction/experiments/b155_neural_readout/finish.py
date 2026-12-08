"""Complete sealed B155 neural inference and its original applicable audits."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,hashlib,inspect,json,sys,time,traceback
from pathlib import Path


def neural_audit_source(source):
    old="    pairs=[(n,'HGB_history') for n in config['neural_arms']+['fixed_TCN_Mixer','HGB_snapshot']]"
    assert source.count(old)==1,'Frozen audit changed; do not guess a patch'
    return source.replace(old,'    pairs=[]  # Tree fits NOT RUN under B155 addendum 1')


def run(args):
    assert os.name!='nt','Elice execution only'
    manifest=json.loads((args.source_root/'recovery_manifest.json').read_text())
    assert manifest['commit']==args.commit
    for rel,h in manifest['sha256'].items():
        assert hashlib.sha256((args.source_root/rel).read_bytes()).hexdigest()==h,rel
    sys.path.insert(0,str(args.frozen_package))
    import numpy as np
    import torch
    import data155 as D
    import models155 as M
    import run155 as R
    import verify155 as V
    from threadpoolctl import threadpool_limits
    out=args.out;config=R.load(args.frozen_package/'config.json')
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(config['pins'])
    sources=R.sources(args.source_repo,'3213f640db1c14b2f32b94bbd4fd257310d2469e')
    assert sources==R.load(out/'started.json')['sources']
    selected=R.load(out/'selection.json')['common_epoch'];seal=R.load(out/'seal.json')
    assert seal['selection_sha256']==D.sha(out/'selection.json')
    inner=sorted((out/'inner').glob('**/complete.json'));final=sorted((out/'final').glob('*/complete.json'))
    assert len(inner)==len(config['neural_arms'])*config['inner_folds']
    assert len(final)==len(config['neural_arms'])*len(config['seeds'])==len(seal['final_weights'])
    for p in inner+final:
        done=R.load(p)
        assert done['weights_sha256']==D.sha(p.parent/'model.pt')
        assert done['input_sha256']==D.sha(p.parent/'input.json')
        assert done['history_sha256']==D.sha(p.parent/'history.json')
    for name,h in seal['final_weights'].items():assert D.sha(out/'final'/name/'model.pt')==h
    failure=out/'failure.json';preserved=out/'failure_history/original_tree_seed_failure.json'
    if failure.exists():
        assert not preserved.exists(),'Failure already archived; inspect before another recovery'
        preserved.parent.mkdir(exist_ok=True);failure.rename(preserved)
    assert preserved.is_file() and 'random_state' in R.load(preserved)['traceback']
    assert not (out/'report.json').exists() and not (out/'checks.json').exists()
    R.status(out,'recovering_sealed_neural_predictions')
    with threadpool_limits(limits=1):
        torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.cuda.set_per_process_memory_fraction(config['GPU_memory_fraction'])
        while torch.cuda.mem_get_info()[0]<config['minimum_free_GPU_bytes']:time.sleep(30)
        a=D.Archive(args.data_root,config)
        assert R.plan(a,config)==R.load(out/'split.json')
        stats=a.stats(a.dev_groups);widths=M.dimensions(config['dropout'])
        cache=D.Cache(a,stats,a.dev_groups,'cuda');batch=R.load(out/'qualification.json')['batch_size'];pred={}
        for arm in config['neural_arms']:
            for seed in config['seeds']:
                key=arm+'_s'+str(seed);R.status(out,'recovering_neural_prediction',model=key)
                model=M.create(arm,seed,config,widths).cuda()
                model.load_state_dict(torch.load(out/'final'/key/'model.pt',map_location='cpu',weights_only=True))
                pred[key]=R.predict(model,cache,a.test_q,arm,stats,batch);del model
            pred[arm]=np.mean([pred[arm+'_s'+str(seed)] for seed in config['seeds']],axis=0)
        pred['fixed_TCN_Mixer']=(pred['TCN']+pred['Mixer'])/2
        pred['TRAIN_mean']=np.full(len(a.test_q),stats['target_mu'])
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez(out/'TEST_predictions.npz',**pred)
        np.savez(out/'TEST_support.npz',gi=a.gi[a.test_q],truth=a.y[a.test_q],group=a.group[a.test_q],file=a.file[a.test_q],horizon=a.horizon[a.test_q])
        transformed=neural_audit_source(inspect.getsource(V.verify))
        (out/'neural_audit_transformed.py').write_text(transformed,encoding='utf8')
        namespace=dict(V.__dict__);exec(compile(transformed,'B155_A1_neural_audit','exec'),namespace)
        R.status(out,'independent_neural_audit')
        namespace['verify'](args,config,a,widths,stats)
        report=R.load(out/'report.json');checks=R.load(out/'checks.json')
        assert checks['all_pass'] and checks['report_sha256']==D.sha(out/'report.json')
        report['recovery']=dict(addendum='PREREGISTRATION_B155_A1_NEURAL_READOUT.md',manifest=manifest,
            preserved_failure_sha256=D.sha(preserved),original_selection_unchanged=True,original_weights_unchanged=True,
            transformed_audit_sha256=D.sha(out/'neural_audit_transformed.py'),
            tree_baselines='NOT RUN: seed validation failure; excluded from manuscript by prior author instruction')
        R.save(out/'report.json',report);checks['report_sha256']=D.sha(out/'report.json');checks['neural_readout_addendum']=manifest
        R.save(out/'checks.json',checks)
        assert R.load(out/'selection.json')['common_epoch']==selected and R.load(out/'seal.json')==seal
        R.status(out,'verified_complete',report_sha256=D.sha(out/'report.json'),checks_sha256=D.sha(out/'checks.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','frozen-package','source-repo','data-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:
        import fcntl
        with (args.out/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
    except BaseException:
        failure=args.out/'failure.json'
        record=dict(time=time.time(),traceback=traceback.format_exc())
        failure.write_text(json.dumps(record,indent=2)+'\n')
        (args.out/'status.json').write_text(json.dumps(dict(phase='FAILED',updated_utc=time.time()))+'\n')
        raise
