"""Serialize the intended NPZ keys and audit already regenerated predictions."""
import argparse,hashlib,inspect,io,json,os,sys,time,traceback,zipfile
from pathlib import Path


def write_support(path,arrays):
    import numpy as np
    path=Path(path);tmp=path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        for name,value in arrays.items():
            assert name.isidentifier()
            buf=io.BytesIO();np.lib.format.write_array(buf,np.asarray(value),allow_pickle=False)
            z.writestr(name+'.npy',buf.getvalue())
    with np.load(tmp,allow_pickle=False) as z:
        assert set(z.files)==set(arrays)
        assert all(np.array_equal(z[name],value) for name,value in arrays.items())
    os.replace(tmp,path)


def run(args):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    sys.path.insert(0,str(args.frozen_package))
    import data155 as D
    import models155 as M
    import run155 as R
    import verify155 as V
    from finish import neural_audit_source
    manifest=R.load(args.source_root/'recovery_manifest.json');assert manifest['commit']==args.commit
    for rel,h in manifest['sha256'].items():assert D.sha(args.source_root/rel)==h
    assert R.sources(args.source_repo,'3213f640db1c14b2f32b94bbd4fd257310d2469e')==R.load(args.out/'started.json')['sources']
    config=R.load(args.frozen_package/'config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(config['pins']);torch.set_num_threads(1)
    seal=R.load(args.out/'seal.json');assert seal['selection_sha256']==D.sha(args.out/'selection.json')
    assert len(seal['final_weights'])==len(config['seeds'])*len(config['neural_arms'])
    for name,h in seal['final_weights'].items():assert D.sha(args.out/'final'/name/'model.pt')==h
    failed=args.out/'failure.json';history=args.out/'failure_history/second_support_serialization_failure.json'
    assert failed.is_file() and not history.exists() and 'savez() got multiple values' in R.load(failed)['traceback']
    failed.rename(history)
    assert not (args.out/'report.json').exists() and not (args.out/'checks.json').exists()
    prediction_hash=D.sha(args.out/'TEST_predictions.npz')
    R.status(args.out,'recovering_support_and_neural_audit')
    with threadpool_limits(limits=1):
        a=D.Archive(args.data_root,config);assert R.plan(a,config)==R.load(args.out/'split.json')
        stats=a.stats(a.dev_groups);widths=M.dimensions(config['dropout'])
        with np.load(args.out/'TEST_predictions.npz') as z:
            expected={arm+'_s'+str(seed) for arm in config['neural_arms'] for seed in config['seeds']}
            expected.update(config['neural_arms']+['fixed_TCN_Mixer','TRAIN_mean'])
            assert set(z.files)==expected
            assert all(z[key].shape==(len(a.test_q),) and np.isfinite(z[key]).all() for key in z.files)
        write_support(args.out/'TEST_support.npz',dict(gi=a.gi[a.test_q],truth=a.y[a.test_q],group=a.group[a.test_q],file=a.file[a.test_q],horizon=a.horizon[a.test_q]))
        transformed=neural_audit_source(inspect.getsource(V.verify)).replace(
            'Tree fits NOT RUN under B155 addendum 1','Tree estimators excluded under B155 addendum 2')
        (args.out/'neural_audit_transformed.py').write_text(transformed,encoding='utf8')
        namespace=dict(V.__dict__);exec(compile(transformed,'B155_A3_neural_audit','exec'),namespace)
        namespace['verify'](args,config,a,widths,stats)
        report=R.load(args.out/'report.json');checks=R.load(args.out/'checks.json')
        assert checks['all_pass'] and checks['report_sha256']==D.sha(args.out/'report.json')
        assert D.sha(args.out/'TEST_predictions.npz')==prediction_hash and R.load(args.out/'seal.json')==seal
        report['recovery']=dict(addendum='PREREGISTRATION_B155_A3_SUPPORT.md',manifest=manifest,
            preexisting_prediction_sha256=prediction_hash,transformed_audit_sha256=D.sha(args.out/'neural_audit_transformed.py'),
            preserved_failures={p.name:D.sha(p) for p in sorted((args.out/'failure_history').glob('*.json'))},
            selection_and_weights_unchanged=True)
        R.save(args.out/'report.json',report);checks['report_sha256']=D.sha(args.out/'report.json');checks['recovery_manifest']=manifest
        R.save(args.out/'checks.json',checks)
        R.status(args.out,'verified_complete',report_sha256=D.sha(args.out/'report.json'),checks_sha256=D.sha(args.out/'checks.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','frozen-package','source-repo','data-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:
        import fcntl
        with (args.out/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)
    except BaseException:
        (args.out/'failure.json').write_text(json.dumps(dict(time=time.time(),traceback=traceback.format_exc()),indent=2)+'\n')
        (args.out/'status.json').write_text(json.dumps(dict(phase='FAILED',updated_utc=time.time()))+'\n');raise
