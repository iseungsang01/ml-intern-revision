"""Work-conserving two-worker queue over fixed independent validation fits."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import copy
import fcntl
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import threading
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('cached_controller_base',HERE.parent/'elice_cache/suite.py')
B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
C=B.C;G=B.G;O=B.O;QUEUE=ROOT/'data/.elice_throughput';LOCK=threading.RLock()
sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
NATIVE_SOURCES=None
ABORT=threading.Event()


def native_sources():
    for rel,h in NATIVE_SOURCES.items():assert O.sha(ROOT/rel)==h,rel
    return dict(NATIVE_SOURCES)


def report_sources():
    result=native_sources()
    fused=[p for p in (HERE.parent/'elice_fuse').glob('*.py') if p.name in ('ops.py','probe.py') or G.BATCH=='B137']
    for p in [*HERE.glob('*.py'),*fused,*[HERE.parent/n for n in ('PREREGISTRATION_B135_ADDENDUM15.md','PREREGISTRATION_B136_ADDENDUM9.md','PREREGISTRATION_B137_ADDENDUM9.md')]]:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def status(state,**kw):O.save(QUEUE/'status.json',{'state':state,'batch':G.BATCH,'updated':time.time(),'pid':os.getpid(),**kw})


def existing(ctx,unit,family,initial,dispatch):
    remote=Path(dispatch['remote'])
    assert dispatch['sources']==native_sources()
    while True:
        state=O.load(remote/'remote_status.json')
        with LOCK:O.progress('attached_'+state['state'],unit=unit,family=family,remote=str(remote))
        if state['state']=='complete':break
        assert state['state']!='failed','Existing native job failed; do not retry'
        time.sleep(5)
    manifest=O.load(remote/'result_manifest.json');assert manifest['packet_sha256']==dispatch['packet_sha256'] and manifest['sources']==native_sources()
    prefix='data/.'+G.BATCH.lower()+'/fits/'+unit+'/'+family+'/'
    for rel,h in manifest['files'].items():assert rel.startswith(prefix) and O.sha(ROOT/rel)==h
    folder=O.OUT/'fits'/unit/family;info=O.load(folder/'complete.json');result={}
    for policy in O.POLICIES:
        p=folder/(policy+'.pt');assert O.sha(p)==info['files'][p.name]
        model=copy.deepcopy(initial).cpu();model.load_state_dict(O.torch.load(p,map_location='cpu',weights_only=True));result[policy]=model.eval()
    return result


def fit(ctx,unit,family,initial,offset):
    if ABORT.is_set():raise RuntimeError('Peer failed; queued scientific fit not started')
    try:
        legacy=O.OUT/'workflow/cache1/elice_jobs'/f'{unit}_{family}'/'dispatch.json'
        if legacy.exists():return existing(ctx,unit,family,initial,O.load(legacy))
        return C.E.native_remote(G,ctx,unit,family,initial,G.gpu_source(H.trainer_source(G.BATCH)[1]),offset)
    except BaseException:
        ABORT.set();raise


def run_batch(batch):
    global NATIVE_SOURCES
    B.configure();G.BATCH=batch;O.OUT=ROOT/'data'/('.'+batch.lower());O.WORK=O.OUT/'workflow';H.BATCH=batch;H.OUT=O.OUT
    H.prerequisite(batch);G.WORK=O.WORK/'throughput1';assert not G.WORK.exists();G.WORK.mkdir(parents=True)
    if (O.OUT/'started.json').exists():
        assert batch=='B136','Unexpected prior B137 attempt'
        NATIVE_SOURCES=O.load(O.OUT/'started.json')['sources']
        assert NATIVE_SOURCES==B.sources(),'Native implementation differs from attached jobs'
    else:
        NATIVE_SOURCES=B.sources()
        O.OUT.mkdir(exist_ok=True)
        O.save(O.OUT/'started.json',{'sources':NATIVE_SOURCES,'recipe':batch,'started':time.time()})
    G.sources=native_sources;O.sources=native_sources
    receipt=report_sources();H.RECEIPT=receipt
    O.save(G.WORK/'orchestration.json',{'native_sources':NATIVE_SOURCES,'orchestration_sources':receipt,'started':time.time(),'max_native_workers':2})
    G.GPU_CFG=O.load(ROOT/'data/.b135/workflow/gpu1/qualification.json')['selected']
    O.PINS={**O.PINS,'CES_ENHANCE_SCOPE':batch}
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS)
    C.E.transport=lambda:{'base':str(ROOT.parent),'repo':str(ROOT),'python':sys.executable}
    C.E.ssh=C.local_command;C.E.copy_file=C.local_copy
    old_progress=O.progress
    def progress(*args,**kwargs):
        with LOCK:return old_progress(*args,**kwargs)
    O.progress=progress
    O.torch.set_num_threads(1);O.torch.backends.cudnn.enabled=False
    O.torch.backends.cuda.matmul.allow_tf32=False;O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
    contexts={};fast_models={};offsets={};futures={};records=[];new=[];ctx=O.D.Context()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for unit in O.UNITS:
            if ABORT.is_set():raise RuntimeError('Peer native failure; later units cancelled')
            progress('prepare_work_conserving',unit=unit,batch=batch)
            ctx.unit(unit);frozen=copy.copy(ctx);contexts[unit]=frozen
            folder=O.OUT/'fits'/unit;folder.mkdir(parents=True,exist_ok=True)
            fast,data=H.verify_fast(unit);fast_models[unit]=fast
            offset=H.oof(frozen,unit,data) if batch=='B137' else None;offsets[unit]=offset
            records.extend(H.references(unit))
            for family in ('LSTM','TCN'):
                initial=H.parent_model(frozen,unit,family)
                if batch=='B137':
                    H.reset_head(initial,family);ss=frozen.prepared['train']['D10'];first=next(s for s in ss if len(s['gi'])>=8)
                    prefix={**first,'gi':first['gi'][:8],'x':first['x'][:8]}
                    assert O.np.allclose(O.replay_nn(frozen,[prefix],initial,'ZERO')[0],frozen.stats['ti_mu'],atol=1e-6)
                    anchored=H.predict(frozen,[prefix],initial,'ZERO',fast)[0]
                    assert O.np.allclose(anchored,fast.predict(frozen.f8[prefix['gi']]),atol=1e-6,rtol=1e-10)
                    O.save(folder/(family+'_initial_reset.json'),{'all_pass':True,'initial_direct_equals_TRAIN_mean':True,'initial_residual_equals_fast_baseline':True})
                futures[unit,family]=pool.submit(fit,frozen,unit,family,initial,offset)
        while not all(f.done() for f in futures.values()):
            for f in futures.values():
                if f.done():f.result()
            status('training',completed=sum(f.done() for f in futures.values()),total=len(futures),jobs={u+'|'+fam:('complete' if f.done() else 'active' if f.running() else 'queued') for (u,fam),f in futures.items()})
            time.sleep(5)
        trained={key:f.result() for key,f in futures.items()}
    # No validation mutation or readout until ALL packets/fits are complete:
    # validation files in one design can belong to TRAIN in another design.
    for unit in O.UNITS:
        context=contexts[unit];models={f:trained[unit,f] for f in ('LSTM','TCN')};before=len(new)
        H.evaluate(context,unit,models,fast_models[unit],new);records.extend(new[before:])
        H.audit_training(context,unit,fast_models[unit],offsets[unit],models);O.save(O.OUT/'files_partial.json',records)
    assert report_sources()==receipt
    O.save(O.OUT/'complete.json',{'sources':receipt,'native_sources':NATIVE_SOURCES,'files':records,'new_files':new,'device':{'chosen':'cuda','workers':2},'all_pass':True})
    H.report(records,new)
    paths=['docs/paper/'+batch.lower()+suffix for suffix in ('_enhance.json','_enhance.md','_checks.json')]
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run(['py','ces_prediction/check_records.py'],cwd=ROOT,check=True);subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Persist audited '+batch+' work-conserving fixed-budget results'],cwd=ROOT,check=True)
    O.save(O.OUT/'publication.json',{'complete':True,'published':time.time(),'scope':'Audited server artifact commit; GitHub sync deferred'})
    status('verified_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',choices=('B136','B137'));a=p.parse_args();QUEUE.mkdir(exist_ok=True)
    lock=(QUEUE/('lock_'+(a.batch or 'suite'))).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from threadpoolctl import threadpool_limits
    try:
        with threadpool_limits(limits=1):
            if a.batch:run_batch(a.batch)
            else:
                for batch in ('B136','B137'):
                    with (QUEUE/(batch+'.stdout.log')).open('xb') as out,(QUEUE/(batch+'.stderr.log')).open('xb') as err:
                        child=subprocess.Popen([sys.executable,str(Path(__file__)),'--batch',batch],cwd=ROOT,stdout=out,stderr=err)
                        assert child.wait()==0,'Batch failed; next stage not started'
                status('verified_complete')
    except BaseException as exc:
        import traceback
        status('failed',error=str(exc),traceback=traceback.format_exc());raise
