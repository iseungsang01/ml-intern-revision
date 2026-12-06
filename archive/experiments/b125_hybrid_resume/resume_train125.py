"""Execute the unchanged scientific loop after exact checkpoint restoration."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import common_resume125 as R
C=R.C


def restore(model,opt,sched):
    import torch,numpy as np,random
    R.guard();pre=C.read(R.W/'preflight.json');folder=R.FIT
    assert R.hashes(folder)==pre['partial_files'],'Partial checkpoint changed before restore'
    cp=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer']);sched.load_state_dict(cp['scheduler'])
    random.setstate(cp['rng_python']);np.random.set_state(cp['rng_numpy']);torch.set_rng_state(cp['rng_cpu']);torch.cuda.set_rng_state_all(cp['rng_cuda'])
    assert R.equal(model.state_dict(),cp['model']) and R.equal(opt.state_dict(),cp['optimizer']) and R.equal(sched.state_dict(),cp['scheduler'])
    assert R.equal(random.getstate(),cp['rng_python']) and R.equal(np.random.get_state(),cp['rng_numpy'])
    assert R.equal(torch.get_rng_state(),cp['rng_cpu']) and R.equal(torch.cuda.get_rng_state_all(),cp['rng_cuda'])
    C.save(R.W/'live_restore.json',{'all_pass':True,'next_epoch':cp['next_epoch'],'checkpoint_sha256':C.sha(folder/'latest.pt'),
        'model_optimizer_scheduler_all_rng_equal':True,'prior_active_seconds':pre['prior_active_seconds']})
    return cp,pre['prior_active_seconds']


def main():
    source=(C.HERE/'train125.py').read_text(encoding='utf8')
    def change(old,new):
        nonlocal source
        assert source.count(old)==1,'Frozen anchor changed: '+old
        source=source.replace(old,new)
    change('folder.mkdir(parents=True,exist_ok=False)','assert folder.is_dir()')
    change('start=time.monotonic();reason=',"cp,prior=restore(model,opt,sched)\n    best,significant=cp['best_val_mse'],cp['significant_best']\n    best_epoch,last,low=cp['best_epoch'],cp['last_significant_epoch'],cp['low_lr_streak']\n    history=cp['history'];updates=history[-1]['updates']\n    start=time.monotonic()-prior;reason=")
    change('range(1,MAX_EPOCHS+1)','range(cp[\'next_epoch\'],MAX_EPOCHS+1)')
    original_save=C.save
    def save(path,obj):
        if path==R.FIT/'config.json':assert C.read(path)==obj,'Resume config drift';return
        original_save(path,obj)
    C.save=save
    ns={'__name__':'b125_continued_training','__file__':str(C.HERE/'train125.py'),'restore':restore}
    exec(compile(source,str(C.HERE/'train125.py'),'exec'),ns)
    import sys
    sys.path.insert(0,str(R.HERE.parent/'b127_observer_runtime'))
    from hybrid127 import HybridModel
    ns['Model']=HybridModel
    C.save(R.W/'backend_fits'/f'{R.UNIT}_{R.KIND}.json',{'unit':R.UNIT,'kind':R.KIND,'backend':'hybrid127','resumed':True,'sources':R.guard()[1]})
    # Validate the previously selected checkpoint against the archived VAL record.
    ns['C'].configure(R.UNIT);data,refs,meta=ns['D'].build(R.UNIT)
    m=ns['make'](R.KIND,meta,'cuda');m.load_state_dict(ns['torch'].load(R.FIT/'best.pt',map_location='cuda',weights_only=True))
    vals,_=ns['validate'](m,data['val'],refs)
    cp=ns['torch'].load(R.FIT/'latest.pt',map_location='cpu',weights_only=False)
    assert ns['np'].isclose(ns['np'].mean(vals),cp['best_val_mse'],atol=.01,rtol=1e-8),'Selected checkpoint mismatch'
    C.save(R.W/'best_before_resume.json',{'all_pass':True,'checkpoint_sha256':C.sha(R.FIT/'best.pt')})
    ns['run'](R.UNIT,R.KIND)


if __name__=='__main__':main()
