"""Conditional residual intervals for two fixed CES-free point estimators."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,gc,json,math,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b160_support'))
from common160 import read,save,sha,bootstrap,mean_interval

SEEDS=(16301,16302,16303)
ARMS=('sensor_cqr','magnetic_cqr')


def quantile95(scores):
    scores=np.asarray(scores);assert len(scores)>0 and np.isfinite(scores).all()
    return float(np.sort(scores)[min(len(scores),math.ceil((len(scores)+1)*.95))-1])


def cell_codes(elapsed,distance,threshold):
    return np.digitize(elapsed,[.5,3.])*2+(distance>threshold).astype(int)


def conditional_radius(residual,cells,groups,cal):
    radius=np.full(len(cells),quantile95(np.abs(residual[cal])));records={}
    for cell in range(6):
        use=cal&(cells==cell);enough=use.sum()>=200 and len(np.unique(groups[use]))>=3
        value=quantile95(np.abs(residual[use])) if enough else float(radius[0])
        radius[cells==cell]=value
        records[str(cell)]=dict(calibration_rows=int(use.sum()),calibration_groups=len(np.unique(groups[use])),global_fallback=not bool(enough),radius_eV=value)
    return radius,records


class Quantiles(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(94,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x):
        z=self.net(x);low=z[:,0];return torch.stack((low,low+F.softplus(z[:,1])+.01),1)


def pinball(bounds,target):
    difference=target[:,None]-bounds;tau=bounds.new_tensor([.025,.975])
    return torch.maximum(tau*difference,(tau-1)*difference).mean()


def run(args):
    manifest=read(ROOT/'local_revalidation_manifest.json')
    for rel,h in manifest['sha256'].items():assert sha(ROOT/rel)==h,rel
    source=read(args.pack/'report.json');checks=read(args.pack/'checks.json')
    assert checks['all_pass'] and checks['report_sha256']==sha(args.pack/'report.json')
    assert checks['pack_sha256']==source['pack_sha256']==sha(args.pack/'features.npz')
    rtc=read(args.adapter/'checks.json');rtr=read(args.adapter/'report.json')
    assert rtc['all_pass'] and rtc['report_sha256']==sha(args.adapter/'report.json') and rtr['prediction_sha256']==sha(args.adapter/'predictions.npz')
    base=read(args.base/'report.json');assert base['support_sha256']==sha(args.base/'TEST_support.npz') and base['prediction_sha256']==sha(args.base/'TEST_predictions.npz')
    config=read(HERE.parent/'b155_validation/config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(config['pins'])
    d=dict(np.load(args.pack/'features.npz',allow_pickle=False));support=dict(np.load(args.base/'TEST_support.npz',allow_pickle=False))
    grid=np.load(args.grid,allow_pickle=False);assert sha(args.grid)==base['protocol']['grid_sha256']
    keys={(int(shot),float(t)):i for i,(shot,t) in enumerate(zip(d['shot'],d['time']))};assert len(keys)==len(d['time'])
    pos=np.array([keys[(int(grid['shot'][f]),float(t))] for f,t in zip(support['file'],grid['time'][support['gi']])],np.int64)
    assert len(np.unique(pos))==len(pos) and np.array_equal(d['truth'][pos],support['truth'])
    point_tcn=d['point'];point_rt=np.full(len(point_tcn),np.nan)
    with np.load(args.adapter/'predictions.npz',allow_pickle=False) as z:point_rt[pos]=z['RT_BES']
    with np.load(args.base/'TEST_predictions.npz',allow_pickle=False) as z:assert np.array_equal(point_tcn[pos],z['TCN_BES'])
    y=d['truth'];group=d['group'];finite=np.isfinite(y);part=source['partitions']
    masks={name:finite&np.isin(group,part[key]) for name,key in [('fit','scale_fit'),('cal','calibration'),('test','evaluation')]}
    fit,cal,test=[masks[k] for k in ('fit','cal','test')]
    assert not np.any((fit&cal)|(fit&test)|(cal&test)) and np.isfinite(point_rt[finite]).all()
    # The physical-time origin uses all retained sensor rows, including missing-reference rows.
    elapsed=np.empty(len(y))
    for shot in np.unique(d['shot']):
        use=d['shot']==shot;elapsed[use]=d['time'][use]-d['time'][use].min()
    cells=cell_codes(elapsed,d['distance'],source['support_threshold'])
    x=np.c_[d['X'],np.zeros(len(y)),np.log1p(d['distance']),d['MC']].astype(np.float32)
    assert x.shape==(len(y),94) and np.isfinite(x).all()
    mu=x[fit].astype(np.float64).mean(0);sd=np.maximum(x[fit].astype(np.float64).std(0),1e-6)
    x=((x-mu)/sd).astype(np.float32);x[:,80]=0
    args.out.mkdir(parents=True,exist_ok=True)
    def status(phase,**fields):
        record=dict(phase=phase,time=time.time(),**fields);save(args.out/'status.json',record);print(json.dumps(record),flush=True)
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.5)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    save(args.out/'started.json',dict(manifest=manifest,pack_sha256=sha(args.pack/'features.npz'),adapter_report_sha256=sha(args.adapter/'report.json'),
        partitions=part,rows={k:int(v.sum()) for k,v in masks.items()},feature_mu=mu.tolist(),feature_sd=sd.tolist(),device=torch.cuda.get_device_name(),torch=torch.__version__,
        target_treatment=config['pins'],no_current_shot_CES=True))
    ids=np.flatnonzero(fit);target_sd=source['target_sd'];all_bounds={};weights={};replay={};qualification={}
    for point_name,point in [('TCN_BES',point_tcn),('RT_BES',point_rt)]:
        residual=y-point;bounds={};global_radius=quantile95(np.abs(residual[cal]))
        bounds['constant']=(point-global_radius,point+global_radius)
        radius,cmeta=conditional_radius(residual,cells,group,cal);bounds['conditional']=(point-radius,point+radius)
        neighbours=d['dev_truth'][d['neighbour_dev_position']]
        scale=np.sqrt(np.mean((neighbours-point[:,None])**2,axis=1));scale=np.maximum(scale,.01*target_sd)
        floor,ceiling=np.quantile(scale[fit],[.25,.75]);scale=np.clip(scale,floor,ceiling)
        factor=quantile95(np.abs(residual[cal])/scale[cal]);bounds['neighbour_scale']=(point-factor*scale,point+factor*scale)
        for arm in ARMS:
            xx=x.copy()
            if arm=='sensor_cqr':xx[:,-12:]=0
            tx=torch.tensor(xx,device='cuda');ty=torch.tensor((residual[fit]/target_sd).astype(np.float32),device='cuda');values=[]
            for seed in SEEDS:
                key=point_name+'_'+arm+'_'+str(seed);folder=args.out/key;folder.mkdir(parents=True,exist_ok=False)
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=Quantiles().cuda()
                probe=tx[ids[:256]];probe_cpu=Quantiles().eval();probe_cpu.load_state_dict({k:v.detach().cpu() for k,v in model.state_dict().items()})
                with torch.no_grad():cpu=probe_cpu(probe.cpu());gpu=model(probe).cpu()
                assert torch.allclose(cpu,gpu,atol=1e-4,rtol=1e-4)
                loss=pinball(model(probe),ty[:len(probe)]);loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                qualification[key]=float((cpu-gpu).abs().max());del model,loss,probe_cpu
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=Quantiles().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);history=[]
                for epoch in range(128):
                    order=np.random.default_rng([16320261208,seed,epoch]).permutation(len(ids));total=0.;model.train()
                    for start in range(0,len(order),256):
                        batch=order[start:start+256];opt.zero_grad(set_to_none=True);loss=pinball(model(tx[ids[batch]]),ty[batch])
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite pinball loss')
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(batch)
                    history.append(dict(epoch=epoch+1,loss=total/len(ids),rows=len(ids),updates=math.ceil(len(ids)/256)))
                    save(folder/'history.json',history)
                    if (epoch+1)%16==0:status('cqr_fitting',point=point_name,arm=arm,seed=seed,epoch=epoch+1,epochs=128)
                model.eval();state={k:v.detach().cpu() for k,v in model.state_dict().items()};torch.save(state,folder/'model.pt');weights[key]=sha(folder/'model.pt')
                plain=Quantiles().eval();plain.load_state_dict(state);chunks=[];maximum=0.
                with torch.inference_mode():
                    for start in range(0,len(y),2048):
                        actual=model(tx[start:start+2048]).cpu();expected=plain(tx[start:start+2048].cpu())
                        assert torch.allclose(actual,expected,atol=1e-4,rtol=1e-4),key
                        maximum=max(maximum,float((actual-expected).abs().max()));chunks.append(actual.numpy().astype(np.float64))
                replay[key]=maximum;values.append(np.concatenate(chunks));del model,plain,opt;gc.collect();torch.cuda.empty_cache()
            average=np.mean(values,axis=0)*target_sd+point[:,None]
            correction=quantile95(np.maximum.reduce((average[cal,0]-y[cal],y[cal]-average[cal,1],np.zeros(cal.sum()))))
            bounds[arm]=(average[:,0]-correction,average[:,1]+correction)
            save(args.out/(point_name+'_'+arm+'_calibration.json'),dict(correction_eV=correction))
            del tx
        all_bounds[point_name]=bounds
        save(args.out/(point_name+'_conditional_calibration.json'),cmeta)
    assert len(weights)==12
    save(args.out/'seal.json',dict(weights=weights,all_twelve_before_evaluation=True))
    save(args.out/'qualification.json',dict(all_pass=True,discarded_probe_weights=True,CPU_GPU_max_normalized=qualification))
    _,inv,n,w=bootstrap(group[test]);metrics={};raw={};conditional={};stored={}
    for name,bounds in all_bounds.items():
        metrics[name]={};conditional[name]={}
        point=point_tcn if name=='TCN_BES' else point_rt
        for method,(low,high) in bounds.items():
            assert np.all(high[test]>=low[test]) and np.isfinite(low[test]).all() and np.isfinite(high[test]).all()
            coverage=((y[test]>=low[test])&(y[test]<=high[test])).astype(float);width=high[test]-low[test]
            score=width+40*np.maximum(low[test]-y[test],0)+40*np.maximum(y[test]-high[test],0)
            key=name+'__'+method;raw[key]=dict(coverage=coverage,width=width,score=score)
            metrics[name][method]=dict(coverage=mean_interval(coverage,inv,n,w),mean_width_eV=mean_interval(width,inv,n,w),
                median_width_eV=float(np.median(width)),interval_score=mean_interval(score,inv,n,w),point_RMSE_eV=float(np.sqrt(np.mean((point[test]-y[test])**2))))
            stored[key+'_low']=low;stored[key+'_high']=high
            conditional[name][method]={}
            for cell in range(6):
                use=test&(cells==cell);rows=int(use.sum());groups=len(np.unique(group[use]));record=dict(rows=rows,groups=groups,sufficient=rows>=100 and groups>=5)
                if rows:
                    record.update(coverage=float(np.mean((y[use]>=low[use])&(y[use]<=high[use]))),mean_width_eV=float(np.mean(high[use]-low[use])))
                    if record['sufficient']:
                        _,ii,nn,ww=bootstrap(group[use]);record['coverage_ci95']=mean_interval(((y[use]>=low[use])&(y[use]<=high[use])).astype(float),ii,nn,ww)['ci95'];record['width_ci95_eV']=mean_interval(high[use]-low[use],ii,nn,ww)['ci95']
                conditional[name][method][str(cell)]=record
    pairs=[]
    for name in all_bounds:
        pairs.extend([(name+'__'+method,name+'__constant') for method in ('conditional','neighbour_scale',*ARMS)])
        pairs.append((name+'__magnetic_cqr',name+'__sensor_cqr'))
    pairs.extend([('TCN_BES__'+method,'RT_BES__'+method) for method in ('constant','conditional','neighbour_scale',*ARMS)])
    contrasts={}
    for left,right in pairs:
        contrast={}
        for key,factor in [('coverage',100),('width',1),('score',1)]:
            result=mean_interval(factor*(raw[left][key]-raw[right][key]),inv,n,w);lo,hi=result['ci95'];result['excludes_zero']=bool(lo>0 or hi<0);contrast[key]=result
        contrast['narrower_and_higher_coverage']=bool(contrast['width']['ci95'][1]<0 and contrast['coverage']['ci95'][0]>0);contrasts[left+'_vs_'+right]=contrast
    np.savez_compressed(args.out/'intervals.npz',**stored)
    report=dict(batch='B163',scope='Exploratory conditional calibrated intervals; identical fit/cal/evaluation groups for two frozen point estimators',
        nominal_coverage=.95,partitions=part,evaluation_rows=int(test.sum()),evaluation_groups=len(n),metrics=metrics,contrasts=contrasts,conditional=conditional,
        point_models_fixed=True,source_manifest_sha256=sha(ROOT/'local_revalidation_manifest.json'),intervals_sha256=sha(args.out/'intervals.npz'),
        legacy_designs={k:'NOT RUN' for k in ('V1','V2','V3','V4')},limitations=['Previously inspected campaign; empirical chronological coverage, not a distribution-free guarantee.','Intervals target measured CES Ti, not independent bulk-ion temperature.','RT_BES is a scalar literature adaptation, not original RTCAKENN.'])
    save(args.out/'report.json',report);save(args.out/'checks.json',dict(all_pass=True,report_sha256=sha(args.out/'report.json'),all_model_CPU_replay=replay,
        exact_scoring_alignment=True,point_means_fixed=True,fit_calibration_evaluation_disjoint=True,paired_group_arithmetic_verified=True))
    status('verified_complete',report_sha256=sha(args.out/'report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('pack','adapter','base','grid','out'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    try:
        with threadpool_limits(limits=1):run(args)
    except BaseException:
        save(args.out/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()));raise
