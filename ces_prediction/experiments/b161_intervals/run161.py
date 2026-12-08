"""Small residual-scale heads and honestly separated interval calibration."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,gc,json,math,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'b160_support'))
from common160 import read,save,sha,bootstrap,mean_interval

SEEDS=(16101,16102,16103)
ARMS=('sensor_scale','magnetic_scale')


def network():return nn.Sequential(nn.Linear(94,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))


class Scale(nn.Module):
    def __init__(self,magnetic):super().__init__();self.net=network();self.magnetic=magnetic
    def forward(self,x):
        if not self.magnetic:x=x.clone();x[...,-12:]=0
        return F.softplus(self.net(x).squeeze(-1))+.01


def make(arm,seed):torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);return Scale(arm=='magnetic_scale')


def replay(model,state,arm,x):
    plain=network().cpu().eval();plain.load_state_dict(state['net'] if 'net' in state else {k.removeprefix('net.'):v for k,v in state.items()})
    xx=x.cpu().clone()
    if arm=='sensor_scale':xx[:,-12:]=0
    with torch.inference_mode():expected=(F.softplus(plain(xx).squeeze(-1))+.01).numpy();actual=model(x.cuda()).cpu().numpy()
    assert np.allclose(expected,actual,rtol=1e-5,atol=1e-5)
    return float(np.max(np.abs(expected-actual)))


def main(args):
    root=Path(__file__).resolve().parents[3];manifest=read(root/'uncertainty_manifest.json')
    for rel,h in manifest['sha256'].items():assert sha(root/rel)==h
    source=read(args.pack_root/'report.json');checks=read(args.pack_root/'checks.json')
    assert checks['all_pass'] and checks['report_sha256']==sha(args.pack_root/'report.json')
    assert source['pack_sha256']==checks['pack_sha256']==sha(args.pack_root/'features.npz')
    args.out.mkdir(parents=True,exist_ok=True)
    def status(phase,**fields):save(args.out/'status.json',dict(phase=phase,time=time.time(),**fields));print(json.dumps(dict(phase=phase,**fields)),flush=True)
    torch.set_num_threads(1);assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.5)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    data=dict(np.load(args.pack_root/'features.npz',allow_pickle=False));y=data['truth'];point=data['point'];group=data['group'];finite=np.isfinite(y)
    partitions=source['partitions'];fit=finite&np.isin(group,partitions['scale_fit']);cal=finite&np.isin(group,partitions['calibration']);test=finite&np.isin(group,partitions['evaluation'])
    assert not np.any((fit&cal)|(fit&test)|(cal&test)) and len(np.unique(group[test]))==18 and all(m.sum()>0 for m in (fit,cal,test))
    sd=source['target_sd'];seed_scale=np.std(data['seed_prediction'],axis=1)
    x=np.c_[data['X'],seed_scale/sd,np.log1p(data['distance']),data['MC']].astype(np.float32);assert x.shape[1]==94 and np.isfinite(x).all()
    save(args.out/'started.json',dict(manifest=manifest,source_report_sha256=sha(args.pack_root/'report.json'),pack_sha256=sha(args.pack_root/'features.npz'),
        partitions=partitions,fit_rows=int(fit.sum()),calibration_rows=int(cal.sum()),evaluation_rows=int(test.sum()),device=torch.cuda.get_device_name(),torch=torch.__version__,CUDA=torch.version.cuda))
    scales={'constant':np.ones(len(y)),'seed_scale':np.maximum(seed_scale,.01*sd)};proof={};weights={}
    with threadpool_limits(limits=1):
        tx=torch.tensor(x,device='cuda');ids=np.flatnonzero(fit);target=torch.tensor(((y[fit]-point[fit])/sd).astype(np.float32),device='cuda')
        q=torch.tensor(x[ids[:min(256,len(ids))]])
        for arm in ARMS:
            model=make(arm,SEEDS[0]).cuda().eval();proof[arm]=replay(model,model.state_dict(),arm,q)
            loss=(torch.log(model(q.cuda()))+.5*(target[:len(q)]/model(q.cuda())).square()).mean();loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
            del model,loss;gc.collect();torch.cuda.empty_cache()
        save(args.out/'qualification.json',dict(all_pass=True,CPU_GPU_max_normalized=proof,real_fit_rows=len(q),discarded_updates=True))
        for arm in ARMS:
            values=[]
            for seed in SEEDS:
                folder=args.out/arm/str(seed);folder.mkdir(parents=True,exist_ok=True);assert not (folder/'model.pt').exists()
                model=make(arm,seed).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);history=[]
                for epoch in range(128):
                    order=np.random.default_rng([16120261208,seed,epoch]).permutation(len(ids));total=0.;model.train()
                    for start in range(0,len(order),256):
                        pos=order[start:start+256];rows=ids[pos];opt.zero_grad(set_to_none=True);sigma=model(tx[rows]);loss=(torch.log(sigma)+.5*(target[pos]/sigma).square()).mean()
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite scale NLL')
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(pos)
                    history.append(dict(epoch=epoch+1,rows=len(ids),updates=math.ceil(len(ids)/256),NLL=total/len(ids)))
                    save(folder/'history.json',history);status('scale_fitting',arm=arm,seed=seed,epoch=epoch+1,epochs=128)
                model.eval();state={k:v.detach().cpu() for k,v in model.state_dict().items()};torch.save(state,folder/'model.pt');weights[arm+'_'+str(seed)]=sha(folder/'model.pt')
                replay(model,state,arm,q[:12]);pred=[]
                with torch.inference_mode():
                    for start in range(0,len(y),4096):pred.append(model(tx[start:start+4096]).cpu().numpy().astype(np.float64)*sd)
                values.append(np.concatenate(pred));del model,opt;gc.collect();torch.cuda.empty_cache()
            scales[arm]=np.sqrt(np.mean(np.stack(values)**2,axis=0))
        assert len(weights)==6
        save(args.out/'seal.json',dict(weights=weights,point_mean_unchanged=True))
        _,inverse,counts,w=bootstrap(group[test]);evaluation={};primary={};bands={};scored_point_rmse=float(np.sqrt(np.mean((y[test]-point[test])**2)))
        for name in ('persistence','constant','seed_scale',*ARMS):
            centre=np.full(len(y),source['target_mean']) if name=='persistence' else point
            scale=np.ones(len(y)) if name=='persistence' else scales[name];scores=np.sort(np.abs(y[cal]-centre[cal])/scale[cal]);evaluation[name]={}
            for alpha in (.2,.1,.05,.01):
                rank=min(len(scores),math.ceil((len(scores)+1)*(1-alpha)));factor=float(scores[rank-1]);radius=scale*factor
                cover=(np.abs(y[test]-centre[test])<=radius[test]).astype(float);width=2*radius[test];error=np.abs(y[test]-centre[test])
                score=width+2/alpha*np.maximum(error-radius[test],0)
                metrics=dict(nominal_coverage=1-alpha,calibration_rank=rank,calibration_factor=factor,
                    coverage=mean_interval(cover,inverse,counts,w),mean_width_eV=mean_interval(width,inverse,counts,w),median_width_eV=float(np.median(width)),
                    interval_score=mean_interval(score,inverse,counts,w),point_RMSE_eV=float(np.sqrt(np.mean(error**2))))
                evaluation[name][str(1-alpha)]=metrics
                if alpha==.05:primary[name]=dict(cover=cover,width=width,score=score);bands[name]=radius
        comparisons={}
        for candidate,reference in [('seed_scale','constant'),('sensor_scale','constant'),('magnetic_scale','constant'),('magnetic_scale','sensor_scale')]:
            result={}
            for key,factor in [('cover',100),('width',1),('score',1)]:
                value=mean_interval(factor*(primary[candidate][key]-primary[reference][key]),inverse,counts,w);lo,hi=value['ci95'];value['excludes_zero']=bool(lo>0 or hi<0);result[key]=value
            result['narrower_and_higher_coverage']=bool(result['width']['ci95'][1]<0 and result['cover']['ci95'][0]>0);comparisons[candidate+'_vs_'+reference]=result
        support_far=data['distance']>source['support_threshold'];large=np.abs(y-point)>sd;conditional={}
        for cell,mask in [('support_near',test&~support_far),('support_distant',test&support_far),('near_large_error',test&~support_far&large),('distant_large_error',test&support_far&large)]:
            rows=int(mask.sum());groups=len(np.unique(group[mask]));conditional[cell]=dict(rows=rows,groups=groups,sufficient_interval_support=rows>=100 and groups>=5,methods={})
            if rows:
                for name,radius in bands.items():
                    centre=np.full(len(y),source['target_mean']) if name=='persistence' else point
                    conditional[cell]['methods'][name]=dict(coverage=float(np.mean(np.abs(y[mask]-centre[mask])<=radius[mask])),mean_width_eV=float(np.mean(2*radius[mask])))
                    if rows>=100 and groups>=5:
                        _,ci,cn,cw=bootstrap(group[mask])
                        conditional[cell]['methods'][name]['coverage_ci95']=mean_interval((np.abs(y[mask]-centre[mask])<=radius[mask]).astype(float),ci,cn,cw)['ci95']
                        conditional[cell]['methods'][name]['width_ci95_eV']=mean_interval(2*radius[mask],ci,cn,cw)['ci95']
        np.savez_compressed(args.out/'intervals.npz',point=point,**{k:v for k,v in bands.items()})
        result=dict(batch='B161',scope='Exploratory predictive intervals; fixed Ti mean; distinct scale-fit/calibration/evaluation groups',manifest=manifest,source_report_sha256=sha(args.pack_root/'report.json'),
            partitions=partitions,fit_rows=int(fit.sum()),calibration_rows=int(cal.sum()),evaluation_rows=int(test.sum()),evaluation_groups=len(counts),
            primary_nominal_coverage=.95,metrics=evaluation,comparisons=comparisons,conditional=conditional,point_RMSE_eV=scored_point_rmse,
            limitations='Empirical chronological evaluation; dependent groups; no unconditional coverage guarantee; point model chosen after pooled errors were inspected',
            legacy_designs={k:'NOT RUN' for k in ('V1','V2','V3','V4')})
        save(args.out/'report.json',result);save(args.out/'checks.json',dict(all_pass=True,report_sha256=sha(args.out/'report.json'),intervals_sha256=sha(args.out/'intervals.npz'),
            source_pack_verified=True,qualification_and_final_CPU_replay=True,partitions_disjoint=True,point_mean_unchanged=True,all_six_heads_sealed=True,paired_group_arithmetic_verified=True))
        plot(args.out,data,source,bands);status('verified_complete',report_sha256=sha(args.out/'report.json'))


def plot(out,data,source,bands):
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    seen=set()
    for case in source['cases']:
        if case['shot'] in seen:continue
        seen.add(case['shot']);use=data['shot']==case['shot'];t=data['time'][use];mean=data['point'][use];truth=data['truth'][use];radius=bands['magnetic_scale'][use]
        fig,ax=plt.subplots(figsize=(9,3.8));ix=np.flatnonzero(use);segments=np.split(np.arange(len(t)),np.flatnonzero(np.diff(t)>.03)+1)
        for i,segment in enumerate(segments):
            ax.fill_between(t[segment],(mean-radius)[segment]/1000,(mean+radius)[segment]/1000,color='#008B83',alpha=.18,label='Nominal 95% prediction interval' if i==0 else None)
            ax.plot(t[segment],mean[segment]/1000,c='#136FAD',lw=1.2,label='Zero-CES TCN estimate' if i==0 else None)
        ax.scatter(t,truth/1000,s=7,c='#243444',label='Available CES reference');ax.axhline(source['target_mean']/1000,c='grey',ls='--',lw=.8,label='Persistence')
        ax.set(xlabel='Archived time (s)',ylabel='Ti (keV)',title=f"Shot {case['shot']} | support-distant={case['support_distant']} | error-selected diagnostic example")
        ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f"case_{case['shot']}.pdf");fig.savefig(out/f"case_{case['shot']}.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    report=read(out/'report.json')
    for name,levels in report['metrics'].items():ax.plot([v['mean_width_eV']['point'] for v in levels.values()],[100*v['coverage']['point'] for v in levels.values()],marker='o',label=name)
    ax.set(xlabel='Mean prediction-interval width (eV)',ylabel='Observed coverage (%)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'coverage_width.pdf');fig.savefig(out/'coverage_width.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pack-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    try:main(args)
    except BaseException:
        args.out.mkdir(parents=True,exist_ok=True);save(args.out/'failure.json',dict(traceback=traceback.format_exc(),time=time.time()));raise
