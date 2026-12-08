"""Bounded, registered local B159 fits and non-overwriting Elice import."""
import argparse,copy,hashlib,json,os,shlex,subprocess,sys,time,zipfile
from pathlib import Path

TASKS=('NBI_s15503','NBI_BES_s15503','NBI_BE_s15503')
SCIENTIFIC_COMMIT='d0bec8686daf1b3663171f15b07adf7a39c0fd89'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(q,p)


def sources(root):
    m=read(root/'dispatch_manifest.json')
    for name,digest in m['sha256'].items():assert sha(root/name)==digest,name
    return m


def import_bundle(root,bundle):
    """Linux only; a live worker can never have its directory overwritten."""
    import ctypes,errno
    assert sys.platform.startswith('linux');manifest=sources(root)
    batch=root.parent.parent/'information_b159';out=batch/'artifacts'
    stage=root/'imports'/bundle.stem;stage.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(bundle) as z:
        for name in z.namelist():assert (stage/name).resolve().is_relative_to(stage.resolve())
        z.extractall(stage)
    receipt=read(stage/'transfer.json');task=receipt['task'];assert task in TASKS
    assert receipt['dispatch_commit']==manifest['commit'] and receipt['scientific_commit']==SCIENTIFIC_COMMIT
    for rel,digest in receipt['sha256'].items():assert sha(stage/task/rel)==digest,rel
    device=read(stage/task/'device159.json');assert device['replay']['all_pass']
    canonical=read(out/'started.json')['normalization'];info=read(stage/task/'input.json')
    base=batch.parent/'validation_b155/artifacts';previous=read(base/'final/TCN_s15503/complete.json')
    assert info['stats']==canonical and info['seed']==15503
    assert info['arm']==task.rsplit('_s',1)[0] and info['rows']==previous['rows_per_epoch']
    assert info['epochs']==previous['epochs'] and info['batch_size']==read(base/'qualification.json')['batch_size']
    assert not info['val_groups'] and info['train_groups']==canonical['train_groups']
    if receipt['complete']:
        done=read(stage/task/'complete.json')
        assert done['weights_sha256']==sha(stage/task/'model.pt')
        assert done['history_sha256']==sha(stage/task/'history.json') and done['input_sha256']==sha(stage/task/'input.json')
        assert all(done[k]==previous[k] for k in ('seed','epochs','updates','rows_per_epoch'))
        assert [v['learning_rate'] for v in read(stage/task/'history.json')]==[v['learning_rate'] for v in read(base/'final/TCN_s15503/history.json')]
    assert device['fit_state_sha256']==sha(stage/task/('model.pt' if receipt['complete'] else 'resume.pt'))
    destination=out/'final'/task;libc=ctypes.CDLL(None,use_errno=True)
    result=libc.renameat2(-100,os.fsencode(stage/task),-100,os.fsencode(destination),1)
    if result:
        code=ctypes.get_errno()
        if code in (errno.EEXIST,errno.ENOTEMPTY):outcome='ELICE_ALREADY_CLAIMED_NOT_OVERWRITTEN'
        else:raise OSError(code,os.strerror(code))
    else:outcome='IMPORTED_COMPLETE' if receipt['complete'] else 'IMPORTED_PARTIAL'
    record=dict(receipt=receipt,outcome=outcome,time=time.time())
    save(root/'receipts'/(bundle.stem+'.json'),record)
    save(out/'distributed_execution'/ (bundle.stem+'.json'),record)
    print(json.dumps(dict(task=task,outcome=outcome)))


def upload(root,work,task,complete,transport):
    cfg=read(transport);folder=work/'final'/task
    if not (folder/'resume.pt').is_file():return
    manifest=sources(root);tag=task+'_'+str(time.time_ns());bundle=work/'transfer'/(tag+'.zip');bundle.parent.mkdir(exist_ok=True)
    files=[p for p in folder.iterdir() if p.is_file() and not p.name.endswith('.tmp')]
    receipt=dict(task=task,complete=complete,dispatch_commit=manifest['commit'],scientific_commit=SCIENTIFIC_COMMIT,
        sha256={p.name:sha(p) for p in files})
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,task+'/'+p.name)
        z.writestr('transfer.json',json.dumps(receipt,indent=2)+'\n')
    target=cfg['user']+'@'+cfg['host'];common=['-F','NUL','-i',cfg['key'],'-o','BatchMode=yes','-o','ConnectTimeout=15']
    remote=cfg['dispatch_root']+'/incoming/'+bundle.name
    subprocess.run(['scp',*common,'-P',str(cfg['port']),str(bundle),target+':'+remote],check=True,timeout=120)
    command=[cfg['python'],cfg['dispatch_root']+'/ces_prediction/experiments/b159_dispatch/worker159.py',
        'import','--root',cfg['dispatch_root'],'--bundle',remote]
    result=subprocess.run(['ssh',*common,'-p',str(cfg['port']),target,' '.join(map(shlex.quote,command))],check=True,capture_output=True,text=True,timeout=120)
    save(work/'transfer'/(tag+'.json'),dict(receipt=receipt,server_result=json.loads(result.stdout)))
    print(result.stdout.strip(),flush=True)


class BudgetReached(Exception):pass


def local(root,work,data_root,nbi_root,transport):
    started=time.monotonic();deadline=started+108*60;manifest=sources(root)
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path[:0]=[str(root/'ces_prediction/experiments/b155_validation'),str(root/'ces_prediction/experiments/b159_information')]
    import numpy as np
    import torch,types,gc
    from torch import nn
    from threadpoolctl import threadpool_limits
    import data155 as D,models155 as M,run155 as R,data159 as A,models159 as C
    base=work/'base';server=read(work/'server159.json');canonical=server['normalization'];cfg=read(root/'ces_prediction/experiments/b155_validation/config.json')
    assert read(base/'checks.json')['report_sha256']==sha(base/'report.json') and read(base/'checks.json')['all_pass']
    for rel,digest in read(base/'started.json')['sources'].items():assert sha(root/rel)==digest
    for rel,digest in server['manifest']['sha256'].items():assert sha(root/rel)==digest
    assert server['manifest']['commit']==SCIENTIFIC_COMMIT
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(cfg['pins']);torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.50)
    class CanonicalArchive(A.Archive):
        def stats(self,groups):
            calculated=super().stats(groups);assert calculated.keys()==canonical.keys()
            for key,value in calculated.items():
                if key in ('train_groups','train_rows'):assert value==canonical[key]
                else:assert np.allclose(value,canonical[key],rtol=1e-12,atol=1e-12),key
            return copy.deepcopy(canonical)
    def status(out,phase,**fields):
        if phase=='training' and fields.get('batch')==1 and time.monotonic()>=deadline:
            R.status(out,'PAUSED_LOCAL_TIME_BUDGET',**fields);raise BudgetReached()
        R.status(out,phase,**fields)
    with threadpool_limits(limits=1):
        R.status(work,'loading_real_inputs');a=CanonicalArchive(data_root,nbi_root,cfg)
        assert a.raw_sources==server['raw_sources'] and R.plan(a,cfg)==read(base/'split.json')
        stats=a.stats(a.dev_groups);widths=M.dimensions(cfg['dropout']);batch=read(base/'qualification.json')['batch_size'];epochs=read(base/'selection.json')['common_epoch']
        cpu=A.Cache(a,stats,a.dev_groups,'cpu');q=a.dev_q[np.linspace(0,len(a.dev_q)-1,batch,dtype=int)];x,lengths=cpu.windows(q)
        for j,query in enumerate(q):
            start=max(int(a.start[query]),int(query)-126);assert lengths[j]==query-start+1
            assert (a.file[start:query+1]==a.file[query]).all() and (a.t[start:query+1]<=a.t[query]).all()
            assert torch.count_nonzero(x[j,int(lengths[j]):])==0
        def independent(model,state,arm,xx,ll):
            plain=M.create('TCN',15503,cfg,widths).cpu();plain.stem=nn.Linear(36,128);plain.load_state_dict(state);plain.eval()
            allowed=[13,14,17,18,*range(19,36)]
            if arm=='NBI_BES':allowed+=list(range(9))
            elif arm=='NBI_BE':allowed+=list(range(13))
            masked=xx.clone();masked[...,[i for i in range(36) if i not in allowed]]=0
            with torch.inference_mode():expected=plain(masked,ll).numpy();actual=model(xx.cuda(),ll.cuda()).cpu().numpy()
            return expected,actual
        proof={};initial=None
        for task in TASKS:
            arm=task.rsplit('_s',1)[0];model=C.create(arm,15503,cfg,widths)
            state=copy.deepcopy(model.state_dict())
            if initial is None:initial=state
            else:assert all(torch.equal(v,initial[k]) for k,v in state.items())
            model=model.cuda().eval();R.precision(False);expected,actual=independent(model,state,arm,x,lengths)
            assert np.allclose(expected,actual,atol=1e-4,rtol=1e-4),arm
            model.train();R.precision(True);target=torch.tensor((a.y[q]-stats['target_mu'])/stats['target_sd'],device='cuda',dtype=torch.float32)
            loss=(model(x.cuda(),lengths.cuda())-target).square().mean();loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
            proof[arm]=dict(CPU_GPU_max_normalized=float(np.max(np.abs(expected-actual))),parameters=C.count(model))
            del model,loss,target;gc.collect();torch.cuda.empty_cache()
        save(work/'qualification.json',dict(all_pass=True,proof=proof,real_development_rows=len(q),source_commit=manifest['commit']))
        fit=types.FunctionType(R.fit.__code__,{**R.__dict__,'D':types.SimpleNamespace(**{**D.__dict__,'Cache':A.Cache}),'M':C,'status':status},'fit159_local')
        for task in TASKS:
            if time.monotonic()>=deadline:break
            arm=task.rsplit('_s',1)[0];folder=work/'final'/task;paused=False
            while torch.cuda.mem_get_info()[0]<cfg['minimum_free_GPU_bytes']:
                if time.monotonic()>=deadline:raise BudgetReached()
                R.status(work,'waiting_GPU_memory');time.sleep(15)
            try:done=fit(a,a.dev_groups,np.array([],np.int64),arm,15503,epochs,cfg,widths,folder,work,batch)
            except BudgetReached:paused=True
            complete=(folder/'complete.json').is_file()
            if not (folder/'resume.pt').is_file():break
            state_path=folder/('model.pt' if complete else 'resume.pt');saved=torch.load(state_path,map_location='cpu',weights_only=False)
            state=saved if complete else saved['model'];R.precision(False);model=C.create(arm,15503,cfg,widths).cuda().eval();model.load_state_dict(state)
            expected,actual=independent(model,state,arm,x[:12],lengths[:12]);ev1=expected*stats['target_sd']+stats['target_mu'];ev2=actual*stats['target_sd']+stats['target_mu']
            assert np.allclose(ev1,ev2,atol=.1,rtol=1e-5),task
            if complete:
                reference=read(base/'final/TCN_s15503/complete.json')
                assert all(done[k]==reference[k] for k in ('seed','epochs','updates','rows_per_epoch'))
                assert [v['learning_rate'] for v in read(folder/'history.json')]==[v['learning_rate'] for v in read(base/'final/TCN_s15503/history.json')]
            save(folder/'device159.json',dict(dispatch_commit=manifest['commit'],scientific_commit=SCIENTIFIC_COMMIT,
                torch=torch.__version__,CUDA=torch.version.cuda,python=sys.version.split()[0],device=torch.cuda.get_device_name(),
                complete=complete,fit_state_sha256=sha(state_path),replay=dict(all_pass=True,max_eV=float(np.max(np.abs(ev1-ev2))),development_rows=12)))
            del model;gc.collect();torch.cuda.empty_cache();upload(root,work,task,complete,transport)
            if paused:break
        R.status(work,'LOCAL_WORK_FINISHED',completed=sum((work/'final'/t/'complete.json').exists() for t in TASKS),elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['local','import']);parser.add_argument('--root',type=Path,required=True)
    for name in ('work','data-root','nbi-root','transport','bundle'):parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    try:
        if args.mode=='import':import_bundle(args.root,args.bundle)
        else:local(args.root,args.work,args.data_root,args.nbi_root,args.transport)
    except BaseException:
        import traceback
        if args.work:save(args.work/'failure_local.json',dict(time=time.time(),traceback=traceback.format_exc()))
        raise
