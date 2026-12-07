"""Independent aggregate arithmetic, split/statistics audit and CPU replay."""
import itertools,json,math
from pathlib import Path
import numpy as np
import torch
import data155 as D
import models155 as M


def verify(args,config,a,widths,stats):
    from run155 import load,save
    out=args.out;seal=load(out/'seal.json');selected=load(out/'selection.json')['common_epoch']
    assert seal['selection_sha256']==D.sha(out/'selection.json')
    checked=[]
    for stage in ('inner','final'):
        completions=sorted((out/stage).glob('**/complete.json'));assert completions
        budgets={}
        for p in completions:
            done=load(p);info=load(p.parent/'input.json');history=load(p.parent/'history.json')
            train,val=set(info['train_groups']),set(info['val_groups'])
            assert not train&val and not train&set(a.test_groups)
            assert info['stats']==a.stats(np.array(sorted(train)))
            assert done['weights_sha256']==D.sha(p.parent/'model.pt')
            assert done['input_sha256']==D.sha(p.parent/'input.json')
            assert done['history_sha256']==D.sha(p.parent/'history.json')
            assert len(history)==info['epochs']==(max(config['candidate_epochs']) if stage=='inner' else selected)
            assert all(v['rows']==info['rows'] and v['updates']==math.ceil(info['rows']/info['batch_size']) for v in history)
            key=(p.parent.parent.name,info['seed']) if stage=='inner' else ('final',info['seed'])
            budgets.setdefault(str(key),set()).add((done['updates'],done['rows_per_epoch'],done['epochs']))
            checked.append(str(p.relative_to(out)))
        assert all(len(s)==1 for s in budgets.values()),'Unequal neural sample/update budget'
    with np.load(out/'TEST_support.npz') as z:s={k:z[k] for k in z.files}
    with np.load(out/'TEST_predictions.npz') as z:pred={k:z[k] for k in z.files}
    assert np.array_equal(s['gi'],a.gi[a.test_q]) and np.array_equal(s['truth'],a.y[a.test_q])
    assert np.array_equal(s['group'],a.group[a.test_q])
    cache=D.Cache(a,stats,a.dev_groups,'cpu');q=a.test_q[np.linspace(0,len(a.test_q)-1,12,dtype=int)]
    replay={}
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    for arm in config['neural_arms']:
        for seed in config['seeds']:
            key=arm+'_s'+str(seed);p=out/'final'/key/'model.pt'
            assert D.sha(p)==seal['final_weights'][key]
            m=M.create(arm,seed,config,widths).cpu().eval();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            with torch.inference_mode():
                x,l=cache.windows(q);cpu=m(M.mask_modality(x,arm),l).numpy()*stats['target_sd']+stats['target_mu']
            saved=pred[key][np.linspace(0,len(a.test_q)-1,12,dtype=int)]
            assert np.allclose(cpu,saved,atol=.1,rtol=1e-5),key
            replay[key]=float(np.max(np.abs(cpu-saved)))
        assert np.array_equal(pred[arm],np.mean([pred[arm+'_s'+str(z)] for z in config['seeds']],axis=0))
    assert np.array_equal(pred['fixed_TCN_Mixer'],(pred['TCN']+pred['Mixer'])/2)
    names=list(pred);matrix=np.column_stack([pred[k] for k in names]);error=matrix-s['truth'][:,None]
    assert matrix.shape[0]==len(s['gi']) and np.isfinite(matrix).all()
    groups,inv=np.unique(s['group'],return_inverse=True);assert len(groups)>=config['minimum_test_clusters']
    count=np.bincount(inv);sse=np.array([np.bincount(inv,weights=error[:,j]**2) for j in range(len(names))]).T
    alt=np.zeros_like(sse);np.add.at(alt,inv,error**2)
    assert np.allclose(sse,alt,atol=1e-5,rtol=1e-12)
    rng=np.random.default_rng([155,20261207]);w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),config['bootstrap_draws'])
    draw=w@sse/(w@count)[:,None];point=np.mean(error**2,axis=0)
    equal=np.mean(sse/count[:,None],axis=0);equal_draw=w@(sse/count[:,None])/len(groups)
    def bounds(x):return np.quantile(x,[.025,.975],axis=0)
    metrics={}
    for j,name in enumerate(names):
        lo,hi=bounds(draw[:,j]);elo,ehi=bounds(equal_draw[:,j])
        metrics[name]=dict(MSE_eV2=float(point[j]),RMSE_eV=float(np.sqrt(point[j])),
            MSE_ci95=[float(lo),float(hi)],RMSE_ci95=[float(np.sqrt(lo)),float(np.sqrt(hi))],
            cluster_equal_MSE_eV2=float(equal[j]),cluster_equal_MSE_ci95=[float(elo),float(ehi)],
            bias_eV=float(error[:,j].mean()),MAE_eV=float(np.abs(error[:,j]).mean()))
    pairs=[(n,'HGB_history') for n in config['neural_arms']+['fixed_TCN_Mixer','HGB_snapshot']]
    pairs += [('TCN',n) for n in ('Snapshot','TCN_BES','TCN_ECEI','LSTM','Mixer')]
    pairs += [('fixed_TCN_Mixer',n) for n in ('TCN','Mixer')]
    contrasts={}
    for left,right in pairs:
        j,k=names.index(left),names.index(right);p=100*(point[j]/point[k]-1);lo,hi=bounds(100*(draw[:,j]/draw[:,k]-1))
        d=100*(equal_draw[:,j]/equal_draw[:,k]-1);elo,ehi=bounds(d)
        deleted=(sse.sum(0)[None,:]-sse)/(count.sum()-count)[:,None]
        loco=100*(deleted[:,j]/deleted[:,k]-1)
        contrasts[left+'_vs_'+right]=dict(MSE_change_percent=float(p),ci95=[float(lo),float(hi)],
            excludes_zero=bool(hi<0 or lo>0),cluster_equal_MSE_change_percent=float(100*(equal[j]/equal[k]-1)),
            cluster_equal_ci95=[float(elo),float(ehi)],cluster_equal_excludes_zero=bool(ehi<0 or elo>0),
            leave_one_cluster_out_range_percent=[float(loco.min()),float(loco.max())],
            leave_one_cluster_out_same_sign=bool(np.all(loco<0) if p<0 else np.all(loco>0)))
    bins={}
    for lo,hi in ((0,.1),(.1,.5),(.5,1.),(1.,3.),(3.,float('inf'))):
        use=(s['horizon']>=lo)&(s['horizon']<hi);label=str(lo)+'_'+('plus' if np.isinf(hi) else str(hi))
        bins[label]=dict(rows=int(use.sum()),clusters=int(len(np.unique(s['group'][use]))),
            RMSE_eV={name:float(np.sqrt(np.mean(error[use,j]**2))) for j,name in enumerate(names)} if use.any() else {})
    per_group={str(int(g)):dict(rows=int(count[i]),MSE_eV2={name:float(sse[i,j]/count[i]) for j,name in enumerate(names)})
               for i,g in enumerate(groups)}
    report=dict(batch='B155',protocol=load(out/'split.json'),selection=load(out/'selection.json'),
        sources=load(out/'started.json')['sources'],qualification=load(out/'qualification.json'),
        rows=len(s['gi']),clusters=len(groups),metrics=metrics,contrasts=contrasts,
        elapsed_time_bins_descriptive=bins,per_cluster=per_group,
        support_sha256=D.sha(out/'TEST_support.npz'),prediction_sha256=D.sha(out/'TEST_predictions.npz'),
        limits=['Historically explored archive: new held-out fitting protocol, not untouched external validation.',
                'Conditional group-percentile intervals do not include training/selection or guarantee finite-cluster coverage.',
                'Primary models share the same finite causal 127-row context and matched neural budgets; not all architectural ceilings.',
                'Sequence covers retained snapshots within each shot; does not establish missing native-bandwidth observations or PCS deployment.',
                'GP+fast requires measured current-shot CES and is excluded from the zero-CES same-input comparison.'])
    save(out/'report.json',report)
    save(out/'checks.json',dict(all_pass=True,report_sha256=D.sha(out/'report.json'),fits_checked=checked,
        split_isolation=True,train_only_stats=True,equal_neural_updates=True,all_models_same_TEST_rows=True,
        independent_group_sums=True,CPU_replay_max_eV=replay,seal_sha256=D.sha(out/'seal.json')))
