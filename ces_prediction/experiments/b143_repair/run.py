"""Preserve valid components, refit incorrect residuals, then original audits."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import common143 as C
from pathlib import Path
import argparse,threading,subprocess,sys,concurrent.futures,copy,inspect,shutil,time,traceback,fcntl
O=C.O;H=C.H;ROOT=C.ROOT;OUT=C.OUT;ABORT=threading.Event()


def status(state,**kw):O.save(OUT/'status.json',{'state':state,'updated':time.time(),'pid':os.getpid(),**kw})


def old_component(unit,family,policy):
    folder=ROOT/'data/.b137/fits'/unit/family;info=O.load(folder/'complete.json');p=folder/(policy+'.pt')
    assert info['epochs']==16 and len(info['history'])==16 and O.sha(p)==info['files'][p.name]
    job,_=C.packet(unit,family)
    if policy=='PRIOR_LOOP':
        assert (unit,family)==('V3_q3','LSTM')
        decision=O.load(ROOT.parent/'jobs'/('compact1_B137_'+unit+'_'+family)/'block_decision.json')
        assert not decision['packed']['use_packed'] and job['offset'] is not None
    dst=OUT/'fits'/unit/family;dst.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst/p.name)
    h=[{'epoch':v['epoch'],'learning_rate':v['learning_rate'],'count':v['counts'][policy],'updates':v['updates'][policy],'sse':v['normalized_sse'][policy],'seconds':v['seconds']} for v in info['history']]
    O.save(dst/(policy+'_complete.json'),{'all_pass':True,'epochs':16,'policy':policy,'history':h,'file_sha256':O.sha(dst/p.name),'reused_original':p.relative_to(ROOT).as_posix(),'source_complete_sha256':O.sha(folder/'complete.json')})
    return {'unit':unit,'family':family,'policy':policy,'action':'reuse','source':p.relative_to(ROOT).as_posix(),'sha256':O.sha(p)}


def verify_oof(ctx,unit):
    old=ROOT/'data/.b137/fits'/unit;dst=OUT/'fits'/unit;dst.mkdir(parents=True,exist_ok=True)
    info=O.load(old/'oof.json');assert O.sha(old/'oof.npz')==info['data_sha256']
    with C.np.load(old/'oof.npz') as z:data={k:z[k] for k in z.files}
    _,train=H.verify_fast(unit);assert C.np.array_equal(data['gi'],train['gi'])
    assert C.np.array_equal(data['cluster'],ctx.R['clus'][ctx.lookup[train['gi']]])
    for v in info['models']:
        f=v['fold'];held=data['fold']==f;assert not set(data['cluster'][held])&set(data['cluster'][~held])
        p=old/('oof'+str(f)+'.joblib');assert O.sha(p)==v['model_sha256'];m=O.joblib.load(p)
        assert C.np.allclose(data['prediction'][held][:128],O.tree_prediction(m,train['X'][held][:128]),atol=1e-8)
        shutil.copy2(p,dst/p.name)
    for name in ('oof.json','oof.npz'):shutil.copy2(old/name,dst/name)
    for family in ('LSTM','TCN'):
        job,_=C.packet(unit,family);assert C.np.array_equal(job['offset'][train['gi']],data['prediction'])


def fit(unit,family,policy):
    if ABORT.is_set():raise RuntimeError('Peer failed; queued fit not started')
    folder=OUT/'jobs';folder.mkdir(exist_ok=True);name=unit+'_'+family+'_'+policy
    try:
        with (folder/(name+'.stdout.log')).open('xb') as out,(folder/(name+'.stderr.log')).open('xb') as err:
            subprocess.run([sys.executable,str(C.HERE/'worker.py'),'--unit',unit,'--family',family,'--policy',policy],cwd=ROOT,stdout=out,stderr=err,check=True)
    except BaseException:ABORT.set();raise


def assemble():
    provenance=[]
    for unit in O.UNITS:
        for family in ('LSTM','TCN'):
            folder=OUT/'fits'/unit/family;arms={p:O.load(folder/(p+'_complete.json')) for p in O.POLICIES};history=[]
            for p,a in arms.items():
                assert a['all_pass'] and a['epochs']==16 and O.sha(folder/(p+'.pt'))==a['file_sha256']
                provenance.append({'unit':unit,'family':family,'policy':p,'reused_original':a.get('reused_original'),'component_complete_sha256':O.sha(folder/(p+'_complete.json'))})
            for j in range(16):
                a=arms['ZERO']['history'][j];b=arms['PRIOR_LOOP']['history'][j];assert a['epoch']==b['epoch']==j+1 and a['count']==b['count'] and a['updates']==b['updates'] and a['learning_rate']==b['learning_rate']
                history.append({'epoch':j+1,'learning_rate':a['learning_rate'],'counts':{'ZERO':a['count'],'PRIOR_LOOP':b['count']},'updates':{'ZERO':a['updates'],'PRIOR_LOOP':b['updates']},'normalized_sse':{'ZERO':a['sse'],'PRIOR_LOOP':b['sse']},'seconds':max(a['seconds'],b['seconds'])})
            O.save(folder/'complete.json',{'epochs':16,'history':history,'files':{p+'.pt':O.sha(folder/(p+'.pt')) for p in O.POLICIES},'history_semantics':'Two separately executed/reused components; seconds are maximum component cumulative time, not paired walltime','component_receipts':{p:O.sha(folder/(p+'_complete.json')) for p in O.POLICIES}})
    O.save(OUT/'components.json',provenance)


def main():
    assert os.name=='posix' and ROOT==Path('/home/elicer/extra_jobs/kstar_ces/repo')
    OUT.mkdir(exist_ok=True);lock=(OUT/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (OUT/'started.json').exists(),'No blind repair retry'
    receipt=C.sources();O.save(OUT/'started.json',{'sources':receipt,'started':time.time(),'recipe':'Original B137, explicit actual OOF target, component reuse'})
    assert O.load(ROOT/'data/.b136/publication.json')['complete']
    checks=O.load(ROOT/'docs/paper/b136_checks.json');assert checks['all_pass'] and checks['report_sha256']==O.sha(ROOT/'docs/paper/b136_enhance.json')
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS);O.torch.set_num_threads(1)
    ctx=O.D.Context();contexts={};jobs=[('V4a','TCN','ZERO')];lineage=[]
    for unit in O.UNITS:
        status('input_audit',unit=unit);ctx.unit(unit);contexts[unit]=copy.copy(ctx);verify_oof(ctx,unit)
        for family in ('LSTM','TCN'):
            if (unit,family)!=('V4a','TCN'):lineage.append(old_component(unit,family,'ZERO'))
            if (unit,family)==('V3_q3','LSTM'):lineage.append(old_component(unit,family,'PRIOR_LOOP'))
            else:jobs.append((unit,family,'PRIOR_LOOP'))
    O.save(OUT/'plan.json',{'jobs':jobs,'retained':lineage,'max_workers':2})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(fit,*job):job for job in jobs}
        while not all(f.done() for f in futures):
            for f in futures:
                if f.done():f.result()
            status('training',completed=sum(f.done() for f in futures),total=len(futures),jobs={'|'.join(v):'complete' if f.done() else 'active' if f.running() else 'queued' for f,v in futures.items()});time.sleep(5)
        for f in futures:f.result()
    assemble();O.OUT=OUT;O.WORK=OUT/'workflow';H.OUT=OUT;H.BATCH='B137';H.RECEIPT=receipt;records=[];new=[]
    for unit in O.UNITS:
        status('evaluation_and_audit',unit=unit);ctx=contexts[unit];models={}
        for family in ('LSTM','TCN'):
            job,_=C.packet(unit,family);models[family]={}
            for p in O.POLICIES:
                m=C.model(job,'cpu');m.load_state_dict(O.torch.load(OUT/'fits'/unit/family/(p+'.pt'),map_location='cpu',weights_only=True));models[family][p]=m.eval()
        fast,td=H.verify_fast(unit);records.extend(H.references(unit));before=len(new);H.evaluate(ctx,unit,models,fast,new);records.extend(new[before:])
        job,_=C.packet(unit,'LSTM');H.audit_training(ctx,unit,fast,job['offset'],models)
    assert C.sources()==receipt
    O.save(OUT/'complete.json',{'all_pass':True,'sources':receipt,'files':records,'new_files':new,'component_provenance_sha256':O.sha(OUT/'components.json')})
    H.BATCH='B143';code=inspect.getsource(H.report);assert code.count("if BATCH=='B137':")==1
    code=code.replace("if BATCH=='B137':","if BATCH in ('B137','B143'):")
    marker="result={'batch':BATCH";assert code.count(marker)==1;code=code.replace(marker,"result={'component_provenance':load(OUT/'components.json'),'batch':BATCH")
    exec(compile(code,'<registered repaired component provenance readout>','exec'),vars(H));H.report(records,new)
    paths=['docs/paper/b143_enhance.json','docs/paper/b143_enhance.md','docs/paper/b143_checks.json'];assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run([sys.executable,'ces_prediction/check_records.py'],cwd=ROOT,check=True);subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Persist audited repaired residual comparison with retained components'],cwd=ROOT,check=True)
    O.save(OUT/'publication.json',{'complete':True,'scope':'Audited B143 server artifact commit; GitHub sync deferred; B137 remains invalid and held'});status('verified_complete')


if __name__=='__main__':
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):main()
    except BaseException as e:
        OUT.mkdir(exist_ok=True);status('failed',error=str(e),traceback=traceback.format_exc());raise
