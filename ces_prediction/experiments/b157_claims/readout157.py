"""Fixed-prediction contribution/condition analysis; no fitting or GPU use."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,sys,time,traceback,zlib
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)


def dependency(p):
    if (p/'failure.json').exists():raise RuntimeError('Predecessor failed: '+str(p))
    if load(p/'status.json')['phase']!='verified_complete':return None
    c=load(p/'checks.json');assert c['all_pass'] and c['report_sha256']==sha(p/'report.json')
    return load(p/'report.json')


def summarize(truth,pred,group,draws,seed):
    names=list(pred);error=np.column_stack([pred[k]-truth for k in names])
    groups,inv=np.unique(group,return_inverse=True);count=np.bincount(inv)
    sse=np.zeros((len(groups),len(names)));np.add.at(sse,inv,error**2)
    other=np.column_stack([np.bincount(inv,weights=error[:,j]**2,minlength=len(groups)) for j in range(len(names))])
    assert np.allclose(sse,other,rtol=1e-12,atol=1e-5)
    mse=sse.sum(0)/count.sum();assert np.allclose(mse,(error**2).mean(0),rtol=1e-12)
    supported=len(truth)>=100 and len(groups)>=5
    bootstrap=None
    if supported:
        w=np.random.default_rng(seed).multinomial(len(groups),np.full(len(groups),1/len(groups)),draws)
        bootstrap=w@sse/(w@count)[:,None]
    def ci(v):return list(map(float,np.quantile(v,[.025,.975])))
    metrics={name:dict(MSE_eV2=float(mse[j]),RMSE_eV=float(np.sqrt(mse[j])),
        RMSE_ci95=ci(np.sqrt(bootstrap[:,j])) if supported else None,
        MAE_eV=float(np.abs(error[:,j]).mean()),bias_eV=float(error[:,j].mean()),
        group_equal_MSE_eV2=float(np.mean(sse[:,j]/count))) for j,name in enumerate(names)}
    pairs=[(k,'TRAIN_mean') for k in names if k!='TRAIN_mean']
    pairs += [('TCN','TCN_current'),('TCN','TCN_BES'),('TCN','TCN_ECEI'),('TCN','LSTM'),('TCN','Mixer'),
              ('fixed_TCN_Mixer','TCN'),('fixed_TCN_Mixer','Mixer')]
    effects={}
    def contrast(left,right):
        j,k=names.index(left),names.index(right);bounds=ci(100*(bootstrap[:,j]/bootstrap[:,k]-1)) if supported else None
        deleted=sse.sum(0)[None,:]-sse
        loco=100*(deleted[:,j]/deleted[:,k]-1) if len(groups)>1 else np.array([])
        return dict(MSE_change_percent=float(100*(mse[j]/mse[k]-1)),ci95=bounds,
            excludes_zero=bool(bounds[1]<0 or bounds[0]>0) if bounds else None,
            MSE_difference_eV2=float(mse[j]-mse[k]),RMSE_difference_eV=float(np.sqrt(mse[j])-np.sqrt(mse[k])),
            RMSE_difference_ci95=ci(np.sqrt(bootstrap[:,j])-np.sqrt(bootstrap[:,k])) if supported else None,
            group_equal_MSE_change_percent=float(100*(np.mean(sse[:,j]/count)/np.mean(sse[:,k]/count)-1)),
            leave_one_group_out_range_percent=[float(loco.min()),float(loco.max())] if len(loco) else None)
    for left,right in pairs:effects[left+'_vs_'+right]=contrast(left,right)
    removal={'past_sensors':'TCN_current','BES':'TCN_ECEI','ECEI':'TCN_BES'}
    penalties={name:contrast(model,'TCN') for name,model in removal.items()}
    order={};base=names.index('TCN');keys=list(removal)
    for i,left in enumerate(keys):
        for right in keys[i+1:]:
            j,k=names.index(removal[left]),names.index(removal[right])
            bounds=ci(100*(bootstrap[:,j]-bootstrap[:,k])/bootstrap[:,base]) if supported else None
            order[left+'_minus_'+right]=dict(penalty_difference_percent=float(100*(mse[j]-mse[k])/mse[base]),
                ci95=bounds,excludes_zero=bool(bounds[1]<0 or bounds[0]>0) if bounds else None)
    return dict(rows=len(truth),groups=len(groups),interval_support_sufficient=supported,metrics=metrics,
        contrasts=effects,component_removal_penalties=penalties,paired_penalty_ordering=order)


def run(args):
    manifest=load(args.source_root/'analysis_manifest.json');assert manifest['commit']==args.commit
    for rel,h in manifest['sha256'].items():assert sha(args.source_root/rel)==h
    args.out.mkdir(parents=True,exist_ok=True)
    while True:
        a155=dependency(args.base);a156=dependency(args.current)
        if a155 is not None and a156 is not None:break
        save(args.out/'status.json',dict(phase='waiting_verified_predictions',updated_utc=time.time()));time.sleep(30)
    sys.path.insert(0,str(args.frozen_package))
    import data155 as D
    from threadpoolctl import threadpool_limits
    config=load(args.frozen_package/'config.json')
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(config['pins'])
    for rel,h in load(args.base/'started.json')['sources'].items():assert sha(args.frozen_package.parents[2]/rel)==h
    assert sha(args.base/'TEST_predictions.npz')==a155['prediction_sha256']
    assert sha(args.current/'predictions.npz')==a156['prediction_sha256']
    assert sha(args.base/'TEST_support.npz')==a155['support_sha256']==a156['support_sha256']
    assert a155['protocol']==a156['protocol'] and a155['selection']==a156['selection']
    save(args.out/'status.json',dict(phase='condition_readout',updated_utc=time.time()))
    with threadpool_limits(limits=1):
        archive=D.Archive(args.data_root,config);stats=archive.stats(archive.dev_groups)
        with np.load(args.base/'TEST_support.npz') as z:s={k:z[k] for k in z.files}
        assert np.array_equal(s['gi'],archive.gi[archive.test_q]) and np.array_equal(s['truth'],archive.y[archive.test_q])
        keys=['TCN','LSTM','Mixer','Snapshot','TCN_BES','TCN_ECEI','fixed_TCN_Mixer','TRAIN_mean']
        with np.load(args.base/'TEST_predictions.npz') as z:pred={k:z[k].copy() for k in keys}
        with np.load(args.current/'predictions.npz') as z:pred['TCN_current']=z['TCN_current'].copy()
        finite=np.isfinite(archive.fast).all(1);z=(archive.fast-np.array(stats['sensor_mu']))/np.array(stats['sensor_sd'])
        level=np.sqrt(np.mean(z**2,axis=1));level[~finite]=np.nan
        previous=np.r_[False,archive.file[1:]==archive.file[:-1]]
        good=previous&finite&np.r_[False,finite[:-1]]&(archive.dt>0)&(archive.dt<=.03)
        activity=np.full(len(z),np.nan);difference=z-np.roll(z,1,axis=0)
        activity[good]=np.sqrt(np.mean(difference[good]**2,axis=1))/archive.dt[good]
        train=archive.dev_q;test=archive.test_q
        cuts=np.quantile(activity[train][np.isfinite(activity[train])],[1/3,2/3])
        boundary=float(np.quantile(level[train][np.isfinite(level[train])],.95))
        cells={'all':np.ones(len(test),bool)}
        for lo,hi in ((0,.1),(.1,.5),(.5,1),(1,3),(3,float('inf'))):
            cells['elapsed_'+str(lo)+'_'+str(hi)]=(s['horizon']>=lo)&(s['horizon']<hi)
        act=activity[test];lev=level[test]
        cells.update(activity_low=act<=cuts[0],activity_middle=(act>cuts[0])&(act<=cuts[1]),
            activity_high=act>cuts[1],activity_unavailable=~np.isfinite(act),
            sensor_in_support=lev<=boundary,sensor_outside_support=lev>boundary,sensor_unavailable=~np.isfinite(lev))
        for i,groups in enumerate(np.array_split(np.unique(s['group']),3),1):cells['chronological_'+str(i)]=np.isin(s['group'],groups)
        readout={}
        for name,mask in cells.items():
            if not mask.any():readout[name]=dict(rows=0,groups=0,interval_support_sufficient=False);continue
            readout[name]=summarize(s['truth'][mask],{k:v[mask] for k,v in pred.items()},s['group'][mask],
                config['bootstrap_draws'],[157,zlib.crc32(name.encode())])
        for key in keys:assert np.isclose(readout['all']['metrics'][key]['MSE_eV2'],a155['metrics'][key]['MSE_eV2'],rtol=1e-12)
        assert np.isclose(readout['all']['metrics']['TCN_current']['MSE_eV2'],a156['metrics']['TCN_current']['MSE_eV2'],rtol=1e-12)
        report=dict(batch='B157',scope='Exploratory fixed-prediction readout after global B155 results were known',
            source_manifest=manifest,base_report_sha256=sha(args.base/'report.json'),current_report_sha256=sha(args.current/'report.json'),
            thresholds=dict(activity_development_tertiles=cuts.tolist(),sensor_level_development_p95=boundary),
            cells=readout,legacy_V1_V4={k:'Separate historical evidence, not pooled' for k in ('V1','V2','V3','V4')},
            interpretation='Component penalties share the full-TCN denominator; conditional, nonadditive, not physical causation. Condition intervals are exploratory, not multiplicity-adjusted.')
        save(args.out/'report.json',report);save(args.out/'checks.json',dict(all_pass=True,report_sha256=sha(args.out/'report.json'),
            base_metrics_reproduced=True,independent_group_sums=True,identical_scoring_rows=True,TRAIN_only_thresholds=True))
        save(args.out/'status.json',dict(phase='verified_complete',updated_utc=time.time(),report_sha256=sha(args.out/'report.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','base','current','frozen-package','data-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:run(args)
    except BaseException:
        save(args.out/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
        save(args.out/'status.json',dict(phase='FAILED',updated_utc=time.time()));raise
