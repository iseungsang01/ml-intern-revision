"""Frozen-model dense inference and TRAIN-only support diagnostics on Elice."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,csv,gc,json,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common160 import read,save,sha,summaries,paired_mse


def main(args):
    manifest=read(args.source_root/'uncertainty_manifest.json')
    for rel,h in manifest['sha256'].items():assert sha(args.source_root/rel)==h
    sys.path.insert(0,str(args.frozen_package));import data155 as D,models155 as M,run155 as R
    args.out.mkdir(parents=True,exist_ok=True)
    def status(phase,**kwargs):R.status(args.out,phase,**kwargs)
    base=args.base;cfg=read(args.frozen_package/'config.json');report=read(base/'report.json')
    assert read(base/'checks.json')['all_pass'] and read(base/'checks.json')['report_sha256']==sha(base/'report.json')
    for rel,h in read(base/'started.json')['sources'].items():assert sha(args.frozen_package.parents[2]/rel)==h
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(cfg['pins']);torch.set_num_threads(1);assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.cuda.set_per_process_memory_fraction(.2)
    while torch.cuda.mem_get_info()[0]<2*1024**3:status('waiting_GPU_memory');time.sleep(20)
    with threadpool_limits(limits=1):
        status('real_input_checks');a=D.Archive(args.data_root,cfg);stats=a.stats(a.dev_groups)
        assert R.plan(a,cfg)==read(base/'split.json')
        with np.load(base/'TEST_support.npz') as z:assert np.array_equal(z['gi'],a.gi[a.test_q]) and np.array_equal(z['truth'],a.y[a.test_q])
        widths=M.dimensions(cfg['dropout']);batch=read(base/'qualification.json')['batch_size'];cache=D.Cache(a,stats,a.dev_groups,'cuda')
        dense=[];cpu=D.Cache(a,stats,a.dev_groups,'cpu');checkq=a.dev_q[np.linspace(0,len(a.dev_q)-1,12,dtype=int)]
        allq=np.arange(len(a.gi));R.precision(False)
        for seed in cfg['seeds']:
            key='TCN_BES_s'+str(seed);folder=base/'final'/key;done=read(folder/'complete.json');assert done['weights_sha256']==sha(folder/'model.pt')
            model=M.create('TCN_BES',seed,cfg,widths);model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True));model.eval()
            with torch.inference_mode():
                x,l=cpu.windows(checkq);expected=model(M.mask_modality(x,'TCN_BES'),l).numpy()
                model=model.cuda();xx,ll=cache.windows(checkq);actual=model(M.mask_modality(xx,'TCN_BES'),ll).cpu().numpy()
            assert np.allclose(expected*stats['target_sd'],actual*stats['target_sd'],atol=.1,rtol=1e-5)
            status('dense_point_inference',seed=seed);dense.append(R.predict(model,cache,allq,'TCN_BES',stats,batch));del model;gc.collect();torch.cuda.empty_cache()
        dense=np.stack(dense,axis=1);stored=dict(np.load(base/'TEST_predictions.npz'))
        for j,seed in enumerate(cfg['seeds']):
            old=stored['TCN_BES_s'+str(seed)];assert np.allclose(dense[a.test_q,j],old,atol=.1,rtol=1e-5);dense[a.test_q,j]=old
        point=dense.mean(1);point[a.test_q]=stored['TCN_BES'];del cache,cpu;gc.collect();torch.cuda.empty_cache()
        status('causal_feature_summaries')
        valid=np.isfinite(a.fast);x=np.where(valid,(a.fast-np.array(stats['sensor_mu']))/np.array(stats['sensor_sd']),0.)
        be=summaries(x,valid,a.start,a.t);bes=summaries(x[:,:9],valid[:,:9],a.start,a.t)
        def standardized(v):
            mu=v[a.dev_q].mean(0);sd=v[a.dev_q].std(0);sd=np.where(sd>1e-8,sd,1.)
            return (v-mu)/sd,dict(mean=mu.tolist(),sd=sd.tolist())
        be,be_stats=standardized(be);bes,bes_stats=standardized(bes);assert be.shape[1]==80 and bes.shape[1]==56
        grid=next(p for p in (args.data_root/'.b73/grid.npz',args.data_root/'current/runs/b73/grid.npz') if p.exists())
        with np.load(grid) as z:names=z['names'];grow=z['grow'][a.gi]
        information=read(args.information/'artifacts/started.json');mc=np.full((len(a.gi),2),np.nan)
        for fid in np.unique(a.file):
            path=args.data_root/str(names[fid]);assert sha(path)==information['raw_sources'][str(int(a.shots[fid]))]['CES_sha256']
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f);rows=[(float(r['time']),float(r['MC1T03']) if r['MC1T03'].strip() else np.nan,float(r['MC1T16']) if r['MC1T16'].strip() else np.nan) for r in reader]
            rows=np.array(rows);use=a.file==fid;ix=grow[use].astype(int);assert np.allclose(rows[ix,0],a.t[use],rtol=0,atol=1e-6);mc[use]=rows[ix,1:]
        devrows=np.isin(a.group,a.dev_groups);mm=np.nanmean(mc[devrows],axis=0);ms=np.nanstd(mc[devrows],axis=0)
        assert np.allclose(mm,information['normalization']['aux_mu'][:2],atol=1e-12,rtol=1e-12)
        assert np.allclose(ms,information['normalization']['aux_sd'][:2],atol=1e-12,rtol=1e-12)
        assert (ms>0).all()
        mv=np.isfinite(mc);mc=np.where(mv,(mc-mm)/ms,0.);mc,mc_stats=standardized(summaries(mc,mv,a.start,a.t,False));assert mc.shape[1]==12
        reference=torch.tensor(bes[a.dev_q],dtype=torch.float64,device='cuda');rf=torch.tensor(a.file[a.dev_q],device='cuda');norm=(reference*reference).sum(1)
        def nearest(q,label):
            ds=[];indices=[]
            for start in range(0,len(q),128):
                ix=q[start:start+128];query=torch.tensor(bes[ix],dtype=torch.float64,device='cuda');dist=((query*query).sum(1)[:,None]+norm[None]-2*query@reference.T).clamp_min_(0)
                dist.masked_fill_(torch.tensor(a.file[ix],device='cuda')[:,None]==rf[None],float('inf'));dd=[];ii=[]
                for k in range(5):
                    val,pos=dist.min(1);dd.append(torch.sqrt(val/56).cpu().numpy());ii.append(pos.cpu().numpy());dist.masked_fill_(rf[None]==rf[pos][:,None],float('inf'))
                ds.append(np.stack(dd,1));indices.append(np.stack(ii,1));status(label,rows_done=min(start+128,len(q)),rows=len(q)) if start%4096==0 else None
            return np.concatenate(ds),np.concatenate(indices)
        traincal=[]
        for fid in np.unique(a.file[a.dev_q]):
            rows=a.dev_q[a.file[a.dev_q]==fid];traincal.extend(rows[np.unique(np.linspace(0,len(rows)-1,min(24,len(rows)),dtype=int))])
        traincal=np.array(traincal);td,ti=nearest(traincal,'TRAIN_cross_shot_distances');threshold=float(np.quantile(td[:,0],.95,method='higher'))
        outer=np.flatnonzero(np.isin(a.group,a.test_groups));dist,nn=nearest(outer,'outer_support_distances')
        for j in range(min(12,len(outer))):
            for k in range(5):
                expected=float(np.sqrt(np.mean((bes[outer[j]]-bes[a.dev_q[nn[j,k]]])**2)))
                assert np.isclose(dist[j,k],expected,rtol=1e-7,atol=1e-8)
        groups=np.unique(a.group[a.test_q]);assert len(groups)==27
        partitions=dict(scale_fit=groups[:4].tolist(),calibration=groups[4:9].tolist(),evaluation=groups[9:].tolist())
        labeled=np.isfinite(a.y[outer]);far=dist[:,0]>threshold;error=np.abs(point[outer]-a.y[outer]);large=error>stats['target_sd'];cells={}
        for name,mask in [('all',labeled),('support_near',labeled&~far),('support_distant',labeled&far),('near_small_error',labeled&~far&~large),('distant_small_error',labeled&far&~large),('near_large_error',labeled&~far&large),('distant_large_error',labeled&far&large)]:
            cells[name]=dict(rows=int(mask.sum()),groups=int(len(np.unique(a.group[outer][mask]))),RMSE_eV=float(np.sqrt(np.mean(error[mask]**2))) if mask.any() else None)
        cases=[];evalmask=np.isin(a.group[outer],partitions['evaluation'])
        for flag in (False,True):
            selected=set()
            for j in np.argsort(np.where(labeled&evalmask&(far==flag),error,-np.inf))[::-1]:
                if not (labeled[j] and evalmask[j] and far[j]==flag) or len(selected)>=3:break
                fid=int(a.file[outer[j]])
                if fid in selected:continue
                selected.add(fid);pos=nn[j];neighbours=a.dev_q[pos]
                cases.append(dict(outer_position=int(j),shot=int(a.shots[fid]),support_distant=bool(flag),absolute_error_eV=float(error[j]),nearest_TRAIN_shots=a.shots[a.file[neighbours]].tolist(),nearest_TRAIN_target_eV=a.y[neighbours].tolist(),nearest_TRAIN_prediction_eV=point[neighbours].tolist(),
                    neighbour_target_spread_eV=float(np.ptp(a.y[neighbours])),target_difference_from_neighbour_mean_eV=float(abs(a.y[outer[j]]-a.y[neighbours].mean())),neighbour_fit_RMSE_eV=float(np.sqrt(np.mean((point[neighbours]-a.y[neighbours])**2)))))
        status('packing');pack=args.out/'features.npz'
        np.savez_compressed(pack,X=be[outer].astype(np.float32),MC=mc[outer].astype(np.float32),distance=dist[:,0],neighbour_dev_position=nn,
            truth=a.y[outer],point=point[outer],seed_prediction=dense[outer],group=a.group[outer],shot=a.shots[a.file[outer]],time=a.t[outer],
            dev_truth=a.y[a.dev_q],dev_point=point[a.dev_q],dev_shot=a.shots[a.file[a.dev_q]])
        contrasts={}
        for candidate,reference_name in [('Snapshot','TRAIN_mean'),('TCN','Snapshot'),('fixed_TCN_Mixer','TCN'),('TCN_BES','TRAIN_mean'),('TCN','TRAIN_mean'),('LSTM','TRAIN_mean'),('Mixer','TRAIN_mean')]:
            contrasts[candidate+'_vs_'+reference_name]=paired_mse(stored[candidate],stored[reference_name],a.y[a.test_q],a.group[a.test_q])
        result=dict(batch='B160',scope='Exploratory fixed-model support audit; no new point fit',manifest=manifest,base_report_sha256=sha(base/'report.json'),pack_sha256=sha(pack),
            target_mean=stats['target_mu'],target_sd=stats['target_sd'],support_threshold=threshold,support_rule='TRAIN cross-shot nearest RMS distance above TRAIN p95',
            partitions=partitions,cells=cells,cases=cases,contrasts=contrasts,normalization=dict(BES=bes_stats,BE=be_stats,MC=mc_stats),
            target_outside_TRAIN_range_rows=int(np.sum(labeled&((a.y[outer]<a.y[a.dev_q].min())|(a.y[outer]>a.y[a.dev_q].max())))),
            dense_rows=len(outer),scored_rows=int(labeled.sum()),device=torch.cuda.get_device_name(),legacy_designs={k:'NOT RUN' for k in ('V1','V2','V3','V4')})
        save(args.out/'report.json',result);save(args.out/'checks.json',dict(all_pass=True,report_sha256=sha(args.out/'report.json'),pack_sha256=sha(pack),source_identity=True,original_scored_predictions_retained=True,independent_distance_checks=True))
        status('READY',report_sha256=sha(args.out/'report.json'),pack_sha256=sha(pack))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','frozen-package','data-root','base','information','out'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    try:main(args)
    except BaseException:
        args.out.mkdir(parents=True,exist_ok=True);save(args.out/'failure.json',dict(traceback=traceback.format_exc(),time=time.time()));raise
