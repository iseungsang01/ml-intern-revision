"""Separate CPU masks, paired budget checks and group/beam-state readout."""
import json,math,sys
import numpy as np
import torch
from torch import nn
import data155 as D
import models155 as M
import data159 as A
import models159 as C


def verify(args,cfg,a,stats,widths,pred,proof):
    from run155 import load,save
    sys.path.insert(0,str(args.source_root/'ces_prediction/experiments/b158_reference'))
    from run158 import comparison
    out=args.out;seal=load(out/'seal.json');batch=load(args.base/'qualification.json')['batch_size']
    with np.load(args.base/'TEST_support.npz') as z:
        assert np.array_equal(z['gi'],a.gi[a.test_q]) and np.array_equal(z['truth'],a.y[a.test_q])
    q=a.test_q[np.linspace(0,len(a.test_q)-1,12,dtype=int)];ix=np.linspace(0,len(a.test_q)-1,12,dtype=int)
    cache=A.Cache(a,stats,a.dev_groups,'cpu');replay={}
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    for arm in C.ARMS:
        assert np.array_equal(pred[arm],np.mean([pred[arm+'_s'+str(seed)] for seed in cfg['seeds']],axis=0))
        for seed in cfg['seeds']:
            key=arm+'_s'+str(seed);folder=out/'final'/key;done=load(folder/'complete.json');info=load(folder/'input.json');history=load(folder/'history.json')
            baseline=load(args.base/'final'/('TCN_s'+str(seed))/'complete.json')
            assert D.sha(folder/'model.pt')==done['weights_sha256']==seal['weights'][key]
            assert D.sha(folder/'input.json')==done['input_sha256'] and D.sha(folder/'history.json')==done['history_sha256']
            assert all(done[k]==baseline[k] for k in ('epochs','updates','rows_per_epoch')) and info['batch_size']==batch
            assert info['stats']==stats and info['train_groups']==a.dev_groups.tolist() and not info['val_groups']
            assert not set(info['train_groups'])&set(a.test_groups)
            assert len(history)==done['epochs'] and all(v['rows']==len(a.dev_q) and v['updates']==math.ceil(len(a.dev_q)/batch) for v in history)
            assert [v['learning_rate'] for v in history]==[v['learning_rate'] for v in load(args.base/'final'/('TCN_s'+str(seed))/'history.json')]
            model=M.create('TCN',seed,cfg,widths).cpu();model.stem=nn.Linear(36,128);model.eval()
            model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
            with torch.inference_mode():
                x,l=cache.windows(q)
                # Independently specified allowed signal columns; shared metadata kept.
                allowed=set(range(13,15))|set(range(17,19))|set(range(25,31))
                if arm!='NBI':allowed.update(range(9))
                if arm in ('BE','BE_MC','NBI_BE'):allowed.update(range(9,13))
                if arm in ('BES_MC','BE_MC'):allowed.update(range(15,17))
                if arm in ('NBI','NBI_BES','NBI_BE'):allowed.update(range(19,25));allowed.update(range(31,36))
                for col in range(36):
                    if col not in allowed:x[...,col]=0
                cpu=model(x,l).numpy()*stats['target_sd']+stats['target_mu']
            assert np.allclose(cpu,pred[key][ix],atol=.1,rtol=1e-5),key
            replay[key]=float(np.max(np.abs(cpu-pred[key][ix])))
    assert all(v.shape==(len(a.test_q),) and np.isfinite(v).all() for v in pred.values())
    primary=[('NBI_BES','NBI'),('NBI_BE','NBI_BES'),('BE','BES'),('BES_MC','BES'),('BE_MC','BE'),('NBI','BES')]
    pairs=list(dict.fromkeys(primary+[(arm,'BE') for arm in C.ARMS]))
    contrasts={left+'_vs_'+right:comparison(a.y[a.test_q],a.group[a.test_q],pred[left],pred[right],[159,k]) for k,(left,right) in enumerate(pairs)}
    metrics={arm:dict(RMSE_eV=contrasts[arm+'_vs_BE']['candidate_RMSE_eV'],
        RMSE_ci95=contrasts[arm+'_vs_BE']['candidate_RMSE_ci95'],MAE_eV=contrasts[arm+'_vs_BE']['candidate_MAE_eV'],
        bias_eV=contrasts[arm+'_vs_BE']['candidate_bias_eV']) for arm in C.ARMS}
    valid=a.aux_valid[:,2:4].all(1);state=(a.on[:,0].astype(int)+2*a.on[:,1].astype(int))
    same=np.r_[False,a.file[1:]==a.file[:-1]];previous=np.r_[False,valid[:-1]]
    edge=valid&previous&same&(a.dt>0)&(a.dt<=.03)&(state!=np.roll(state,1))
    indices=np.arange(len(state));block=np.maximum.accumulate(np.where((~same)|(~valid)|(a.dt>.03),indices,0))
    last=np.maximum.accumulate(np.where(edge,indices,-1));has=valid&(last>=block)
    age=np.full(len(state),np.inf);age[has]=a.t[has]-a.t[last[has]];q=a.test_q
    masks={'post_change_0_100ms':has[q]&(age[q]<=.1+1e-9),'later_after_observed_change':has[q]&(age[q]>.1+1e-9),
        'no_observed_change_yet':valid[q]&~has[q],'beam_state_unavailable':~valid[q],
        'diagnostic_beam_on':valid[q]&(state[q]>0),'diagnostic_beam_off':valid[q]&(state[q]==0)}
    strata={}
    for number,(label,mask) in enumerate(masks.items()):
        n=int(mask.sum());groups=int(len(np.unique(a.group[q][mask])))
        cell=dict(rows=n,groups=groups,interval_support_sufficient=n>=100 and groups>=5,contrasts={})
        cell['point_metrics']={arm:dict(RMSE_eV=float(np.sqrt(np.mean((pred[arm][mask]-a.y[q][mask])**2))),
            MAE_eV=float(np.mean(np.abs(pred[arm][mask]-a.y[q][mask]))),bias_eV=float(np.mean(pred[arm][mask]-a.y[q][mask]))) for arm in C.ARMS} if n else {}
        if n and groups>=2:
            for k,(left,right) in enumerate(primary):
                value=comparison(a.y[q][mask],a.group[q][mask],pred[left][mask],pred[right][mask],[159,number,k])
                if not cell['interval_support_sufficient']:
                    value['ci95']=None;value['excludes_zero']=None;value['candidate_RMSE_ci95']=None;value['reference_RMSE_ci95']=None
                cell['contrasts'][left+'_vs_'+right]=value
        elif n:
            for left,right in primary:
                first=float(np.mean((pred[left][mask]-a.y[q][mask])**2));second=float(np.mean((pred[right][mask]-a.y[q][mask])**2))
                cell['contrasts'][left+'_vs_'+right]=dict(MSE_change_percent=float(100*(first/second-1)),ci95=None,excludes_zero=None)
        strata[label]=cell
    report=dict(batch='B159',sources=load(out/'started.json'),selection=load(args.base/'selection.json'),
        rows=len(q),groups=len(np.unique(a.group[q])),qualification=proof,metrics=metrics,contrasts=contrasts,beam_state_strata=strata,
        prediction_sha256=D.sha(out/'predictions.npz'),support_sha256=D.sha(args.base/'TEST_support.npz'),
        interpretation='Paired signal-value contributions conditional on shared availability metadata; not a causal decomposition or unchanged B155 controls',
        legacy_V1_V4={key:'Separate historical records; not pooled' for key in ('V1','V2','V3','V4')})
    save(out/'report.json',report);save(out/'checks.json',dict(all_pass=True,report_sha256=D.sha(out/'report.json'),
        seal_sha256=D.sha(out/'seal.json'),CPU_replay_max_eV=replay,identical_rows=True,equal_updates=True,
        TRAIN_only_normalization=True,independent_group_sums=True))
