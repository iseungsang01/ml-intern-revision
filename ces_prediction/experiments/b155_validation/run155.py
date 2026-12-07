"""Fresh nested development and one common chronological evaluation cohort."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,gc,hashlib,json,math,subprocess,time,traceback
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import data155 as D
import models155 as M

HERE=Path(__file__).resolve().parent


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(tmp,path)


def load(path):return json.loads(Path(path).read_text(encoding='utf8'))


def status(out,phase,**fields):
    record=dict(phase=phase,updated_utc=time.time(),**fields)
    save(out/'status.json',record)
    with (out/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(record)+'\n')
    print(json.dumps(record),flush=True)


def sources(repo,commit):
    paths=[*HERE.glob('*.py'),HERE/'config.json',HERE.parent/'PREREGISTRATION_B155.md']
    result={}
    for p in paths:
        rel='ces_prediction/experiments/'+(('b155_validation/'+p.name) if p.parent==HERE else p.name)
        expected=subprocess.check_output(['git','-C',str(repo),'show',commit+':'+rel])
        assert expected.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel
        result[rel]=D.sha(p)
    return result


def plan(a,config):
    inner=[]
    for fold in range(config['inner_folds']):
        val=np.array([g for g in a.dev_groups if a.inner[int(g)]==fold])
        train=np.array([g for g in a.dev_groups if a.inner[int(g)]!=fold])
        assert not set(train)&set(val) and not set(np.r_[train,val])&set(a.test_groups)
        inner.append(dict(name='inner'+str(fold),train=train.tolist(),val=val.tolist(),
            train_support=a.support(train),val_support=a.support(val)))
    return dict(scope='Prospectively locked revalidation of a historically explored archive; not a pristine external test',
        grid_sha256=a.grid_sha256,dev=a.dev_groups.tolist(),test=a.test_groups.tolist(),
        development=a.support(a.dev_groups),chronological_test=a.support(a.test_groups),inner=inner,
        group_rule='Consecutive delivered shot-number gap <= 3; groups never cross a fit/evaluation boundary',
        sequence_rule='Every retained snapshot from first to last archived row of each shot; no reset at internal gaps; no inserted samples',
        legacy_V1_V4={k:'NOT RUN in B155; previous reports preserved, not pooled with this protocol' for k in ('V1','V2','V3','V4')})


def precision(training):
    torch.backends.cuda.matmul.allow_tf32=training
    torch.backends.cudnn.allow_tf32=training
    torch.set_float32_matmul_precision('high' if training else 'highest')


def predict(model,cache,q,arm,stats,batch):
    model.eval();precision(False);result=[]
    with torch.inference_mode():
        for start in range(0,len(q),batch):
            x,l=cache.windows(q[start:start+batch]);p=model(M.mask_modality(x,arm),l)
            assert torch.isfinite(p).all()
            result.append(p.cpu().numpy().astype(np.float64)*stats['target_sd']+stats['target_mu'])
    return np.concatenate(result)


def qualify(a,config,widths,device,out):
    train=np.array([g for g in a.dev_groups if a.inner[int(g)]!=0])
    q=a.queries(train);stats=a.stats(train);cache=D.Cache(a,stats,train,device)
    attempts=[]
    for batch in (128,64,32):
        try:
            counts={};proof={}
            for arm in config['neural_arms']:
                model=M.create(arm,config['seeds'][0],config,widths).to(device)
                counts[arm]=M.count(model)
                x,l=cache.windows(q[:batch]);model.train();precision(True)
                p=model(M.mask_modality(x,arm),l)
                loss=(p-cache.y[torch.as_tensor(q[:batch],device=device)]).square().mean()
                assert torch.isfinite(loss);loss.backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                model.eval();precision(False)
                with torch.inference_mode():
                    xx,ll=cache.windows(q[np.linspace(0,len(q)-1,5,dtype=int)]);xx=M.mask_modality(xx,arm)
                    gpu=model(xx,ll).cpu().numpy();cpu=copy.deepcopy(model).cpu()(xx.cpu(),ll.cpu()).numpy()
                assert np.allclose(gpu,cpu,atol=1e-4,rtol=1e-4),arm
                proof[arm]={'CPU_GPU_max_normalized':float(np.max(np.abs(gpu-cpu))),'finite_gradient':True}
                del model,p,loss;gc.collect();torch.cuda.empty_cache()
            assert all(abs(n/counts['TCN']-1)<=config['parameter_relative_tolerance'] for n in counts.values())
            # Construction-only causality: every nonpadding source <= query, same shot.
            for query in q[::max(1,len(q)//1000)]:
                start=max(int(a.start[query]),int(query)-126)
                assert (a.file[start:query+1]==a.file[query]).all()
                assert (a.t[start:query+1]<=a.t[query]).all()
            result=dict(all_pass=True,batch_size=batch,widths=widths,parameters=counts,proof=proof,
                        discarded_qualification_updates=True,attempts=attempts)
            save(out/'qualification.json',result);del cache;return result
        except torch.cuda.OutOfMemoryError:
            attempts.append({'batch_size':batch,'status':'GPU_OOM_before_scientific_fitting'})
            if 'model' in locals():del model
            if 'p' in locals():del p
            if 'loss' in locals():del loss
            gc.collect();torch.cuda.empty_cache()
    raise RuntimeError('No common batch fits within the registered GPU cap')


def fit(a,train,val,arm,seed,epochs,config,widths,folder,out,batch):
    if (folder/'complete.json').is_file():return load(folder/'complete.json')
    folder.mkdir(parents=True,exist_ok=True);stats=a.stats(train);q=a.queries(train)
    assert not set(train)&set(val) and not set(train)&set(a.test_groups)
    cache=D.Cache(a,stats,train,'cuda');model=M.create(arm,seed,config,widths).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    history=[];scores={};begin=0
    resume=folder/'resume.pt'
    if resume.is_file():
        old=torch.load(resume,map_location='cpu',weights_only=False)
        assert old['stats']==stats and old['arm']==arm and old['seed']==seed
        model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer'])
        for state in opt.state.values():
            for key,value in state.items():
                if torch.is_tensor(value):state[key]=value.cuda()
        history=old['history'];scores=old['scores'];begin=old['epoch']
    save(folder/'input.json',dict(stats=stats,train_groups=list(map(int,train)),
        val_groups=list(map(int,val)),arm=arm,seed=seed,epochs=epochs,rows=len(q),batch_size=batch))
    for epoch in range(begin,epochs):
        # Same schedule through the selected endpoint: no compression on refit.
        lr=config['learning_rate_floor']+(config['learning_rate']-config['learning_rate_floor'])*(1+math.cos(math.pi*epoch/(max(config['candidate_epochs'])-1)))/2
        for group in opt.param_groups:group['lr']=lr
        torch.manual_seed(seed+epoch);torch.cuda.manual_seed_all(seed+epoch)
        order=np.random.default_rng([config['split_seed'],seed,epoch]).permutation(q)
        order=torch.from_numpy(order).cuda();model.train();precision(True);total=torch.zeros((),device='cuda');seen=0
        started=time.monotonic()
        for bi,start in enumerate(range(0,len(q),batch)):
            ids=order[start:start+batch];x,l=cache.windows(ids);opt.zero_grad(set_to_none=True)
            p=model(M.mask_modality(x,arm),l);loss=(p-cache.y[ids]).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite TRAIN loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            opt.step();total+=loss.detach()*len(ids);seen+=len(ids)
            if bi%100==0:status(out,'training',fit=folder.name,parent=folder.parent.name,arm=arm,seed=seed,
                epoch=epoch+1,epochs=epochs,batch=bi+1,batches=int(math.ceil(len(q)/batch)))
        assert seen==len(q)
        history.append(dict(epoch=epoch+1,learning_rate=lr,rows=seen,updates=int(math.ceil(len(q)/batch)),
            normalized_MSE=float(total.cpu())/seen,seconds=time.monotonic()-started))
        if val.size and epoch+1 in config['candidate_epochs']:
            vq=a.queries(val);pred=predict(model,cache,vq,arm,stats,batch)
            scores[str(epoch+1)]=dict(rows=len(vq),SSE_eV2=float(((pred-a.y[vq])**2).sum()))
        state=dict(epoch=epoch+1,arm=arm,seed=seed,stats=stats,history=history,scores=scores,
                   model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict())
        temp=folder/'resume.tmp.pt';torch.save(state,temp);os.replace(temp,resume)
        save(folder/'history.json',history)
    weights=folder/'model.pt';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},weights)
    record=dict(arm=arm,seed=seed,epochs=epochs,stats=stats,history_sha256=D.sha(folder/'history.json'),
        input_sha256=D.sha(folder/'input.json'),weights_sha256=D.sha(weights),inner_scores=scores,
        updates=sum(v['updates'] for v in history),rows_per_epoch=len(q))
    save(folder/'complete.json',record);del cache,model,opt;gc.collect();torch.cuda.empty_cache()
    return record


def run(args):
    assert os.name!='nt','Scientific execution is authorized on Elice only'
    config=load(HERE/'config.json');out=args.out;out.mkdir(parents=True,exist_ok=True)
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(config['pins']);receipt=sources(args.source_repo,args.commit)
    if (out/'started.json').is_file():assert load(out/'started.json')['sources']==receipt
    else:save(out/'started.json',dict(sources=receipt,commit=args.commit,config=config))
    status(out,'loading_real_data');a=D.Archive(args.data_root,config);master=plan(a,config)
    if (out/'split.json').exists():assert load(out/'split.json')==master
    else:save(out/'split.json',master)
    assert torch.cuda.is_available(),'Elice CUDA required; no CPU training fallback'
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(config['GPU_memory_fraction'])
    while True:
        free,total=torch.cuda.mem_get_info()
        if free>=config['minimum_free_GPU_bytes']:break
        status(out,'waiting_for_GPU_memory',free_bytes=free,required_bytes=config['minimum_free_GPU_bytes']);time.sleep(30)
    widths=M.dimensions(config['dropout'])
    qualification=load(out/'qualification.json') if (out/'qualification.json').exists() else qualify(a,config,widths,'cuda',out)
    batch=qualification['batch_size'];seed=config['seeds'][0];inner=[]
    for split in master['inner']:
        train=np.array(split['train']);val=np.array(split['val'])
        for arm in config['neural_arms']:
            folder=out/'inner'/split['name']/arm
            inner.append(fit(a,train,val,arm,seed,max(config['candidate_epochs']),config,widths,folder,out,batch))
    totals={str(e):sum(r['inner_scores'][str(e)]['SSE_eV2'] for r in inner) for e in config['candidate_epochs']}
    chosen=min(config['candidate_epochs'],key=lambda e:(totals[str(e)],e))
    selection=dict(common_epoch=chosen,inner_pooled_SSE_eV2=totals,rule='Minimum pooled inner SSE across all six arms; tie goes to earlier epoch',
                   outer_TEST_labels_used=False,split_sha256=D.sha(out/'split.json'))
    if (out/'selection.json').exists():assert load(out/'selection.json')==selection
    else:save(out/'selection.json',selection)
    final=[]
    for seed in config['seeds']:
        for arm in config['neural_arms']:
            folder=out/'final'/(arm+'_s'+str(seed))
            final.append(fit(a,a.dev_groups,np.array([],np.int64),arm,seed,chosen,config,widths,folder,out,batch))
    seal=dict(selection_sha256=D.sha(out/'selection.json'),
              final_weights={p.parent.name:D.sha(p) for p in sorted((out/'final').glob('*/model.pt'))},
              state='All final neural fits immutable before any outer TEST scoring')
    if (out/'seal.json').exists():assert load(out/'seal.json')==seal
    else:save(out/'seal.json',seal)
    status(out,'outer_test_prediction');stats=a.stats(a.dev_groups);cache=D.Cache(a,stats,a.dev_groups,'cuda')
    pred={}
    for arm in config['neural_arms']:
        for seed in config['seeds']:
            key=arm+'_s'+str(seed);m=M.create(arm,seed,config,widths).cuda()
            p=out/'final'/key/'model.pt';assert D.sha(p)==seal['final_weights'][key]
            m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            pred[key]=predict(m,cache,a.test_q,arm,stats,batch);del m
        pred[arm]=np.mean([pred[arm+'_s'+str(s)] for s in config['seeds']],axis=0)
    pred['fixed_TCN_Mixer']=(pred['TCN']+pred['Mixer'])/2
    status(out,'tree_baselines');x=D.tree_features(cache,a.dev_q);xt=D.tree_features(cache,a.test_q)
    import joblib
    for name,cols in [('HGB_snapshot',14),('HGB_history',56)]:
        model=HistGradientBoostingRegressor(max_iter=config['HGB_iterations'],learning_rate=config['HGB_learning_rate'],
            max_leaf_nodes=config['HGB_max_leaf_nodes'],early_stopping=False,random_state=config['split_seed'])
        model.fit(x[:,:cols],a.y[a.dev_q]);joblib.dump(model,out/(name+'.joblib'));pred[name]=model.predict(xt[:,:cols])
    pred['TRAIN_mean']=np.full(len(a.test_q),stats['target_mu'])
    assert all(np.isfinite(p).all() for p in pred.values())
    np.savez(out/'TEST_predictions.npz',**pred)
    np.savez(out/'TEST_support.npz',gi=a.gi[a.test_q],truth=a.y[a.test_q],group=a.group[a.test_q],
        file=a.file[a.test_q],horizon=a.horizon[a.test_q])
    status(out,'independent_readout_and_CPU_replay')
    import verify155
    verify155.verify(args,config,a,widths,stats)
    status(out,'verified_complete',report_sha256=D.sha(out/'report.json'),checks_sha256=D.sha(out/'checks.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-repo',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:
        import fcntl
        args.out.mkdir(parents=True,exist_ok=True)
        with (args.out/'run.lock').open('a') as lock,threadpool_limits(limits=1):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args)
    except BaseException:
        args.out.mkdir(parents=True,exist_ok=True)
        save(args.out/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
        status(args.out,'FAILED');raise
