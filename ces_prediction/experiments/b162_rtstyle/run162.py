"""Matched local revalidation using frozen B155 fitting equations."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,gc,json,math,sys,time,traceback,types
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b155_validation'))
sys.path.insert(0,str(HERE.parent/'b160_support'))
import data155 as D
import run155 as R
from common160 import bootstrap,mean_interval
import models162 as M

ARMS=('RT_BES','RT_BE')


class SnapshotCache(D.Cache):
    def windows(self,q):
        q=torch.as_tensor(q,device=self.device,dtype=torch.long)
        x=self.x[q,None,:]
        return torch.cat((x,torch.ones_like(x[...,:1])),dim=-1),torch.ones(len(q),device=self.device,dtype=torch.long)


def run(args):
    manifest=R.load(ROOT/'local_revalidation_manifest.json')
    for rel,h in manifest['sha256'].items():assert D.sha(ROOT/rel)==h,rel
    config=R.load(HERE.parent/'b155_validation/config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(config['pins']);args.out.mkdir(parents=True,exist_ok=True)
    checks=R.load(args.base/'checks.json');base_report=R.load(args.base/'report.json')
    assert checks['all_pass'] and checks['report_sha256']==D.sha(args.base/'report.json')
    for name,field in [('TEST_predictions.npz','prediction_sha256'),('TEST_support.npz','support_sha256')]:
        assert D.sha(args.base/name)==base_report[field],name
    for rel,h in R.load(args.base/'started.json')['sources'].items():assert D.sha(ROOT/rel)==h,rel
    a=D.Archive(args.data_root,config);assert R.plan(a,config)==R.load(args.base/'split.json')
    stats=a.stats(a.dev_groups);canonical=R.load(args.base/'final/TCN_s15501/input.json')['stats']
    for key in ('sensor_mu','sensor_sd','target_mu','target_sd'):assert np.allclose(stats[key],canonical[key],atol=1e-12,rtol=1e-12),key
    assert stats['train_groups']==canonical['train_groups'] and stats['train_rows']==canonical['train_rows']
    a.stats=lambda groups: canonical if np.array_equal(groups,a.dev_groups) else (_ for _ in ()).throw(ValueError('Unexpected fitting groups'))
    stats=canonical;batch=R.load(args.base/'qualification.json')['batch_size'];epochs=R.load(args.base/'selection.json')['common_epoch']
    assert batch==128 and epochs==32 and len(a.dev_q)%batch!=1
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.5)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    R.save(args.out/'started.json',dict(manifest=manifest,base_report_sha256=D.sha(args.base/'report.json'),
        split_sha256=D.sha(args.base/'split.json'),config=config,device=torch.cuda.get_device_name(),torch=torch.__version__,pins=dict(config['pins'])))
    # Real-input equivalence against the original history cache.
    q=a.dev_q[np.linspace(0,len(a.dev_q)-1,batch,dtype=int)]
    cpu=D.Cache(a,stats,a.dev_groups,'cpu');fast=SnapshotCache(a,stats,a.dev_groups,'cpu')
    x,l=cpu.windows(q);xx,ll=fast.windows(q)
    assert torch.equal(x[torch.arange(len(x)),l-1],xx[:,0])
    proof={};R.precision(False)
    for arm in ARMS:
        model=M.create(arm,config['seeds'][0],config,{}).eval()
        with torch.inference_mode():p=model(xx,ll);independent=M.numpy_forward(model,xx[:,0].numpy())
        assert np.allclose(p.numpy(),independent,atol=1e-4,rtol=1e-4)
        cuda=copy.deepcopy(model).cuda().eval()
        with torch.inference_mode():gpu=cuda(xx.cuda(),ll.cuda()).cpu()
        assert torch.allclose(p,gpu,atol=1e-4,rtol=1e-4)
        cuda.train();target=torch.tensor((a.y[q]-stats['target_mu'])/stats['target_sd'],device='cuda',dtype=torch.float32)
        loss=(cuda(xx.cuda(),ll.cuda())-target).square().mean();loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in cuda.parameters() if v.grad is not None)
        proof[arm]=dict(parameters=M.count(model),CPU_GPU_max_normalized=float((gpu-p).abs().max()),finite_gradient=True)
        del model,cuda,loss
    del cpu,fast;gc.collect();torch.cuda.empty_cache()
    R.save(args.out/'qualification.json',dict(all_pass=True,snapshot_cache_equal=True,discarded_qualification_weights=True,proof=proof))
    data_namespace=types.SimpleNamespace(Cache=SnapshotCache,sha=D.sha)
    fit=types.FunctionType(R.fit.__code__,{**R.__dict__,'D':data_namespace,'M':M},'fit162')
    for seed in config['seeds']:
        for arm in ARMS:
            done=fit(a,a.dev_groups,np.array([],np.int64),arm,seed,epochs,config,{},args.out/'final'/(arm+'_s'+str(seed)),args.out,batch)
            old=R.load(args.base/'final'/('TCN_s'+str(seed))/'complete.json')
            hist=R.load(args.out/'final'/(arm+'_s'+str(seed))/'history.json');reference=R.load(args.base/'final'/('TCN_s'+str(seed))/'history.json')
            assert all(done[k]==old[k] for k in ('seed','epochs','updates','rows_per_epoch'))
            assert [v['learning_rate'] for v in hist]==[v['learning_rate'] for v in reference]
    seal={p.parent.name:D.sha(p) for p in sorted((args.out/'final').glob('*/model.pt'))};assert len(seal)==6
    R.save(args.out/'seal.json',dict(weights=seal,all_fits_before_scoring=True))
    R.status(args.out,'predicting_and_independent_replay');cache=SnapshotCache(a,stats,a.dev_groups,'cuda');pred={};replay={}
    for arm in ARMS:
        for seed in config['seeds']:
            key=arm+'_s'+str(seed);path=args.out/'final'/key/'model.pt';assert D.sha(path)==seal[key]
            model=M.create(arm,seed,config,{}).cuda().eval();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            pred[key]=R.predict(model,cache,a.test_q,arm,stats,batch)
            current=torch.cat((cache.x[torch.tensor(a.test_q,device='cuda')],torch.ones((len(a.test_q),1),device='cuda')),1).cpu().numpy()
            plain=model.cpu().eval();expected=[]
            for start in range(0,len(current),1024):expected.append(M.numpy_forward(plain,current[start:start+1024]))
            expected=np.concatenate(expected);saved=(pred[key]-stats['target_mu'])/stats['target_sd']
            assert np.allclose(expected,saved,atol=1e-4,rtol=1e-4),key
            replay[key]=float(np.max(np.abs(expected-saved)));del model,plain
        pred[arm]=np.mean([pred[arm+'_s'+str(s)] for s in config['seeds']],axis=0)
    np.savez_compressed(args.out/'predictions.npz',**pred)
    with np.load(args.base/'TEST_support.npz',allow_pickle=False) as z:s={k:z[k] for k in z.files}
    for key,value in [('gi',a.gi[a.test_q]),('truth',a.y[a.test_q]),('group',a.group[a.test_q])]:assert np.array_equal(s[key],value)
    with np.load(args.base/'TEST_predictions.npz',allow_pickle=False) as z:
        for key in ('TCN','TCN_BES','Snapshot','LSTM','Mixer','TRAIN_mean'):pred[key]=z[key].copy()
    names=list(ARMS)+['TCN','TCN_BES','Snapshot','LSTM','Mixer','TRAIN_mean']
    error=np.column_stack([pred[k]-s['truth'] for k in names]);assert np.isfinite(error).all()
    groups,inv,n,w=bootstrap(s['group']);sse=np.zeros((len(groups),len(names)));np.add.at(sse,inv,error**2)
    alt=np.column_stack([np.bincount(inv,weights=error[:,j]**2) for j in range(len(names))]);assert np.allclose(sse,alt,atol=1e-5,rtol=1e-12)
    point=sse.sum(0)/n.sum();assert np.allclose(point,np.mean(error**2,axis=0),rtol=1e-12)
    draws=w@sse/(w@n)[:,None];equal=(sse/n[:,None]).mean(0);ed=w@(sse/n[:,None])/len(groups)
    ci=lambda v:np.quantile(v,[.025,.975]).tolist()
    metrics={key:dict(RMSE_eV=float(np.sqrt(point[j])),RMSE_ci95=ci(np.sqrt(draws[:,j])),MSE_eV2=float(point[j]),MSE_ci95=ci(draws[:,j]),
        MAE_eV=float(np.abs(error[:,j]).mean()),bias_eV=float(error[:,j].mean())) for j,key in enumerate(names)}
    pairs=[('RT_BES','TCN_BES'),('RT_BE','TCN'),('RT_BE','RT_BES')]+[(arm,ref) for arm in ARMS for ref in ('Snapshot','TRAIN_mean')]
    contrasts={}
    for left,right in pairs:
        j,k=names.index(left),names.index(right);bounds=ci(100*(draws[:,j]/draws[:,k]-1));deleted=sse.sum(0)[None,:]-sse
        contrasts[left+'_vs_'+right]=dict(MSE_change_percent=float(100*(point[j]/point[k]-1)),ci95=bounds,excludes_zero=bool(bounds[0]>0 or bounds[1]<0),
            group_equal_change_percent=float(100*(equal[j]/equal[k]-1)),group_equal_ci95=ci(100*(ed[:,j]/ed[:,k]-1)),
            leave_one_group_out_range_percent=[float(v) for v in (np.min(100*(deleted[:,j]/deleted[:,k]-1)),np.max(100*(deleted[:,j]/deleted[:,k]-1)))])
    for key in ('TCN','TCN_BES','Snapshot'):assert np.isclose(metrics[key]['MSE_eV2'],base_report['metrics'][key]['MSE_eV2'],rtol=1e-12)
    report=dict(batch='B162',scope='Matched scalar RTCAKENN-style application; not original RTCAKENN reproduction',rows=len(a.test_q),groups=len(groups),
        metrics=metrics,contrasts=contrasts,qualification=R.load(args.out/'qualification.json'),source=R.load(args.out/'started.json'),
        prediction_sha256=D.sha(args.out/'predictions.npz'),support_sha256=D.sha(args.base/'TEST_support.npz'),
        legacy_designs={k:'NOT RUN' for k in ('V1','V2','V3','V4')},
        limitations=['Historically inspected campaign, exploratory comparison.','Different parameter counts; whole-system comparison, not an isolated history effect.','CES measurement reference, not independent main-ion ground truth.'])
    R.save(args.out/'report.json',report);R.save(args.out/'checks.json',dict(all_pass=True,report_sha256=D.sha(args.out/'report.json'),full_numpy_replay=replay,
        source_manifest_sha256=D.sha(ROOT/'local_revalidation_manifest.json'),identical_scoring_rows=True,paired_budgets=True,TRAIN_only_stats=True,all_six_weights_sealed=True))
    R.status(args.out,'verified_complete',report_sha256=D.sha(args.out/'report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    try:
        with threadpool_limits(limits=1):run(args)
    except BaseException:
        R.save(args.out/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()));raise
