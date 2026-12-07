"""Independent looped sensor removal, CPU replay and paired group arithmetic."""
import math
from pathlib import Path
import numpy as np
import torch
import data155 as D
import models155 as M


def verify(args,config,a,widths,stats):
    from run155 import load,save
    out=args.out;report155=load(args.base/'report.json');seal=load(out/'seal.json')
    assert D.sha(args.base/'TEST_predictions.npz')==report155['prediction_sha256']
    assert D.sha(args.base/'TEST_support.npz')==report155['support_sha256']
    with np.load(args.base/'TEST_support.npz') as z:s={k:z[k] for k in z.files}
    assert np.array_equal(s['gi'],a.gi[a.test_q]) and np.array_equal(s['truth'],a.y[a.test_q])
    assert np.array_equal(s['group'],a.group[a.test_q])
    with np.load(out/'predictions.npz') as z:pred={k:z[k] for k in z.files}
    with np.load(args.base/'TEST_predictions.npz') as z:
        for key in ['TCN','LSTM','Mixer','Snapshot',*['TCN_s'+str(seed) for seed in config['seeds']]]:
            pred[key]=z[key].copy()
    assert np.array_equal(pred['TCN_current'],np.mean([pred['TCN_current_s'+str(s)] for s in config['seeds']],axis=0))
    cache=D.Cache(a,stats,a.dev_groups,'cpu');ix=np.linspace(0,len(a.test_q)-1,12,dtype=int);q=a.test_q[ix]
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    replay={};budgets={}
    for seed in config['seeds']:
        key='TCN_current_s'+str(seed);folder=out/'final'/key
        assert D.sha(folder/'model.pt')==seal['weights'][key]
        info=load(folder/'input.json');done=load(folder/'complete.json');history=load(folder/'history.json')
        reference=args.base/'final'/('TCN_s'+str(seed));old=load(reference/'complete.json');oldinfo=load(reference/'input.json')
        assert info['stats']==stats==oldinfo['stats'] and info['train_groups']==a.dev_groups.tolist()
        assert not set(info['train_groups'])&set(a.test_groups) and not info['val_groups']
        assert info['batch_size']==oldinfo['batch_size'] and info['epochs']==oldinfo['epochs']
        assert done['weights_sha256']==D.sha(folder/'model.pt') and done['input_sha256']==D.sha(folder/'input.json')
        assert done['history_sha256']==D.sha(folder/'history.json')
        assert len(history)==done['epochs']==old['epochs']
        assert all(v['rows']==len(a.dev_q) and v['updates']==math.ceil(len(a.dev_q)/info['batch_size']) for v in history)
        assert done['updates']==old['updates']==sum(v['updates'] for v in history)
        assert [v['learning_rate'] for v in history]==[v['learning_rate'] for v in load(reference/'history.json')]
        model=M.create('TCN',seed,config,widths).cpu().eval()
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
        with torch.inference_mode():
            x,l=cache.windows(q)
            # Independent intervention, not models156.current_sensors.
            for row,n in enumerate(l.tolist()):x[row,:n-1,:13]=0
            cpu=model(x,l).numpy()*stats['target_sd']+stats['target_mu']
        assert np.allclose(cpu,pred[key][ix],atol=.1,rtol=1e-5),key
        replay[key]=float(np.max(np.abs(cpu-pred[key][ix])));budgets[key]=done['updates']
    assert all(v.shape==s['truth'].shape and np.isfinite(v).all() for v in pred.values())
    names=list(pred);error=np.column_stack([pred[k]-s['truth'] for k in names])
    groups,inv=np.unique(s['group'],return_inverse=True);assert len(groups)>=config['minimum_test_clusters']
    count=np.bincount(inv);sse=np.zeros((len(groups),len(names)));np.add.at(sse,inv,error**2)
    independent=np.column_stack([np.bincount(inv,weights=error[:,j]**2,minlength=len(groups)) for j in range(len(names))])
    assert np.allclose(sse,independent,atol=1e-5,rtol=1e-12)
    point=sse.sum(0)/count.sum();assert np.allclose(point,(error**2).mean(0),atol=1e-8,rtol=1e-12)
    rng=np.random.default_rng([155,20261207])
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),config['bootstrap_draws'])
    draws=weights@sse/(weights@count)[:,None];equal=(sse/count[:,None]).mean(0)
    equal_draw=weights@(sse/count[:,None])/len(groups)
    def ci(v):return list(map(float,np.quantile(v,[.025,.975])))
    metrics={}
    for j,name in enumerate(names):
        bounds=ci(draws[:,j])
        metrics[name]=dict(MSE_eV2=float(point[j]),MSE_ci95=bounds,RMSE_eV=float(np.sqrt(point[j])),
            RMSE_ci95=list(map(float,np.sqrt(bounds))),MAE_eV=float(np.abs(error[:,j]).mean()),bias_eV=float(error[:,j].mean()),
            cluster_equal_MSE_eV2=float(equal[j]),cluster_equal_ci95=ci(equal_draw[:,j]))
    pairs=[('TCN','TCN_current'),('TCN_current','Snapshot')]
    pairs += [('TCN_s'+str(seed),'TCN_current_s'+str(seed)) for seed in config['seeds']]
    contrasts={}
    for left,right in pairs:
        j,k=names.index(left),names.index(right);value=float(100*(point[j]/point[k]-1))
        lo,hi=ci(100*(draws[:,j]/draws[:,k]-1));elo,ehi=ci(100*(equal_draw[:,j]/equal_draw[:,k]-1))
        deleted=sse.sum(0)[None,:]-sse;loco=100*(deleted[:,j]/deleted[:,k]-1)
        contrasts[left+'_vs_'+right]=dict(MSE_change_percent=value,ci95=[lo,hi],excludes_zero=bool(hi<0 or lo>0),
            cluster_equal_MSE_change_percent=float(100*(equal[j]/equal[k]-1)),cluster_equal_ci95=[elo,ehi],
            cluster_equal_excludes_zero=bool(ehi<0 or elo>0),leave_one_cluster_out_range_percent=[float(loco.min()),float(loco.max())],
            leave_one_cluster_out_same_sign=bool(np.all(loco<0) if value<0 else np.all(loco>0)))
    # Restore the original TCN metrics independently as an additional alignment check.
    for key in ('TCN','LSTM','Mixer','Snapshot'):
        assert np.isclose(metrics[key]['MSE_eV2'],report155['metrics'][key]['MSE_eV2'],rtol=1e-12)
        assert np.allclose(metrics[key]['MSE_ci95'],report155['metrics'][key]['MSE_ci95'],rtol=1e-12)
    bins={}
    for lo,hi in ((0,.1),(.1,.5),(.5,1.),(1.,3.),(3.,float('inf'))):
        use=(s['horizon']>=lo)&(s['horizon']<hi)
        bins[str(lo)+'_'+str(hi)]=dict(rows=int(use.sum()),clusters=int(len(np.unique(s['group'][use]))),
            RMSE_eV={name:float(np.sqrt(np.mean(error[use,j]**2))) for j,name in enumerate(names)} if use.any() else {})
    report=dict(batch='B156',protocol=load(args.base/'split.json'),selection=load(args.base/'selection.json'),
        sources=load(out/'started.json'),rows=len(a.test_q),clusters=len(groups),metrics=metrics,contrasts=contrasts,
        per_cluster={str(int(g)):dict(rows=int(count[i]),MSE_eV2={name:float(sse[i,j]/count[i]) for j,name in enumerate(names)}) for i,g in enumerate(groups)},
        elapsed_time_bins_descriptive=bins,prediction_sha256=D.sha(out/'predictions.npz'),support_sha256=D.sha(args.base/'TEST_support.npz'),
        estimand='Past BES/ECEI sensor values conditional on the same timing, validity metadata, architecture and fitting budget',
        endpoint_rule='B155 common endpoint retained; this additional control did not participate in its selection',
        legacy_V1_V4={key:'NOT RUN; historical records preserved' for key in ('V1','V2','V3','V4')},
        limits=['Previously explored campaign; conditional fixed-fit intervals.',
                'No native-bandwidth recovery, live PCS result or identified transport mechanism.',
                'Boosting outputs preserved in B155 internal records; omitted from paper by author choice before outcome readout.'])
    save(out/'report.json',report)
    save(out/'checks.json',dict(all_pass=True,report_sha256=D.sha(out/'report.json'),seal_sha256=D.sha(out/'seal.json'),
        identical_support=True,train_only_normalization=True,paired_updates=budgets,independent_CPU_replay_max_eV=replay,
        independent_group_sums=True,baseline_metrics_reproduced=True))
