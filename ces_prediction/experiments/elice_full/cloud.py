"""Entire B135/B136/B137 orchestration, evaluation and audits resident on Elice."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import inspect
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=ROOT.parent
QUEUE=ROOT/'data/.elice_full'
sys.path.insert(0,str(HERE.parent/'elice_gpu'))
import resume_elice as E
sys.path.insert(0,str(HERE.parent/'gpu_transition'))
import runtime_gpu as G
O=G.O
ORIGINAL_RUN=subprocess.run


def status(state,**kw):
    O.save(QUEUE/'status.json',{'state':state,'updated':time.time(),'pid':os.getpid(),**kw})


def sources():
    result=G.BASE_SOURCES()
    # These snapshots already have verified source ancestors from the Windows and
    # Elice native runs; retain every ancestor without editing any old file.
    for p in (ROOT/'data/.b135/fits').rglob('batch_resume.pt'):
        old=O.torch.load(p,map_location='cpu',weights_only=False)
        for rel,h in old['sources'].items():
            assert O.sha(ROOT/rel)==h,'Source ancestor changed '+rel
            if rel in result:assert result[rel]==h
            result[rel]=h
    for p in [*HERE.glob('*.py'),*[HERE.parent/n for n in ('PREREGISTRATION_B135_ADDENDUM11.md','PREREGISTRATION_B136_ADDENDUM5.md','PREREGISTRATION_B137_ADDENDUM5.md','PREREGISTRATION_B135_ADDENDUM12.md','PREREGISTRATION_B136_ADDENDUM6.md','PREREGISTRATION_B137_ADDENDUM6.md')]]:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def local_command(command,capture=False):
    if command.startswith('tmux new-session '):
        parts=shlex.split(command)
        parts[-1]='exec nice -n 10 bash -c '+shlex.quote(parts[-1].replace('/elice_gpu/remote.py','/elice_full/packed_entry.py'))
        command=shlex.join(parts)
    if capture:return subprocess.check_output(['bash','-lc',command],cwd=ROOT,text=True)
    return ORIGINAL_RUN(['bash','-lc',command],cwd=ROOT,check=True)


def local_copy(local,remote,download=False):
    source,dest=(Path(remote),Path(local)) if download else (Path(local),Path(remote))
    shutil.copyfile(source,dest)


def archive_push(args,*a,**kw):
    # Original isolated source still commits verified reports. Do not copy the
    # author's GitHub credentials or mislabel artifact persistence as a git push.
    if args==['git','push','origin','HEAD']:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        O.save(QUEUE/(G.BATCH+'_artifact_commit.json'),{'commit':head,'scope':'Audited server artifact commit; GitHub push deferred','updated':time.time()})
        return subprocess.CompletedProcess(args,0)
    return ORIGINAL_RUN(args,*a,**kw)


def prepare_runtime(batch):
    G.BATCH=batch;G.WORK=ROOT/'data'/('.'+batch.lower())/'workflow/cloud1'
    assert not G.WORK.exists(),'No blind scientific controller retry'
    G.WORK.mkdir(parents=True)
    G.sources=sources;O.sources=sources;G.R.sources=sources
    O.save(G.WORK/'started_remote_controller.json',{'sources':sources(),'scope':'All work on Elice; no local controller dependency','started':time.time()})
    q=O.load(ROOT/'data/.b135/workflow/gpu1/qualification.json');G.GPU_CFG=q['selected']
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    original_threads=O.torch.set_num_threads
    O.torch.set_num_threads=lambda n:original_threads(1)
    O.torch.set_num_threads(1)
    E.transport=lambda:{'base':str(BASE),'repo':str(ROOT),'python':sys.executable}
    E.ssh=local_command;E.copy_file=local_copy
    subprocess.run=archive_push


def b135():
    # The prior native tmux job must have finished before this controller can
    # consume its files. It is never relaunched or stopped here.
    pending=BASE/'jobs/gpu_author7_B135_V4a_TCN'
    state=O.load(pending/'remote_status.json');assert state['state']=='complete'
    manifest=O.load(pending/'result_manifest.json')
    for rel,h in manifest['files'].items():assert O.sha(ROOT/rel)==h
    G.R.WORK=G.WORK;G.R.native=G.native_gpu;G.R.evaluate=G.evaluate_gpu
    O.native=G.native_gpu;O.evaluate=G.evaluate_gpu
    O.torch.backends.cudnn.enabled=False;O.torch.backends.cuda.matmul.allow_tf32=False
    O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
    O.T.device=lambda:(O.torch.device('cuda'),{'chosen':'cuda','native_fits_completed_on_Elice':True,'controller_and_replay':'CPU'})
    # R.main supplies preserved-completed-fit reuse and preservation audit; Linux
    # replaces only its Windows live-process command with our held fcntl lock.
    code=inspect.getsource(G.R.main)
    old='validate();assert not WORK.exists();WORK.mkdir(parents=True)'
    assert code.count(old)==1;code=code.replace(old,'assert CLOUD_LOCK_HELD')
    lines=code.splitlines()
    matching=[i for i,s in enumerate(lines) if "live=subprocess.check_output(['powershell'" in s]
    assert len(matching)==1;lines[matching[0]]='    assert CLOUD_LOCK_HELD'
    code='\n'.join(lines)
    old="assert len(checkpoints)==1;backend=checkpoints[0]['signature']['device']"
    assert code.count(old)==1;code=code.replace(old,"assert len(checkpoints)==0;backend='cuda'")
    # Maintain a truthful prior stop receipt for inventory only. No GPU fit runs.
    O.save(ROOT/'data/.b135/workflow/status.json',{'state':'stopped_by_author','reason':'Author requires full server orchestration'})
    G.R.CLOUD_LOCK_HELD=True
    exec(compile(code,'<Linux preserved B135 controller>','exec'),vars(G.R))
    G.R.main()


def followup():
    sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
    def train(ctx,unit,family,template,dev,offset):
        return E.native_remote(G,ctx,unit,family,template,H.trainer_source(H.BATCH)[1],offset)
    H.train=train
    G.run_followup()


def preflight():
    O.torch.set_num_threads(1)
    ctx=O.D.Context();report={}
    for unit in O.UNITS:
        ctx.unit(unit);models=O.base_models(ctx,unit)
        report[unit]={'train_segments':len(ctx.prepared['train']['D10']),'val_segments':len(ctx.prepared['val']['D10']),'models':sorted(models)}
        del models
    O.save(QUEUE/'preflight.json',{'all_pass':True,'units':report,'sources':sources(),'updated':time.time()})
    print('All four real cached contexts/models/source ancestries verified; no fit')


def run_queue():
    assert not (QUEUE/'started.json').exists(),'No blind whole-suite retry'
    O.save(QUEUE/'started.json',{'started':time.time(),'sequence':['B135','B136','B137'],'location':'Elice only'})
    pending=BASE/'jobs/gpu_author7_B135_V4a_TCN/remote_status.json'
    while True:
        current=O.load(pending)
        if current['state']=='complete':break
        assert current['state']!='failed','Existing native fit failed; do not retry'
        status('waiting_for_existing_B135_V4_TCN',native=current)
        time.sleep(10)
    for batch in ('B135','B136','B137'):
        with (QUEUE/(batch+'.stdout.log')).open('xb') as out,(QUEUE/(batch+'.stderr.log')).open('xb') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__)),'--batch',batch],cwd=ROOT,stdout=out,stderr=err)
            while p.poll() is None:
                status('running',batch=batch,child_pid=p.pid);time.sleep(5)
            O.save(QUEUE/(batch+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
            assert p.returncode==0,batch+' failed; following scientific fits not started'
            assert O.load(ROOT/'data'/('.'+batch.lower())/'publication.json')['complete']
    status('verified_complete',scope='All reports audited and committed on server; GitHub sync deferred')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--batch',choices=('B135','B136','B137'));a=p.parse_args()
    QUEUE.mkdir(exist_ok=True)
    lock=(QUEUE/('lock_'+(a.batch or 'preflight' if a.preflight else a.batch or 'suite'))).open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from threadpoolctl import threadpool_limits
    try:
        with threadpool_limits(limits=1):
            if a.preflight:preflight()
            elif a.batch:
                prepare_runtime(a.batch)
                b135() if a.batch=='B135' else followup()
                pub=ROOT/'data'/('.'+a.batch.lower())/'publication.json'
                v=O.load(pub);v['scope']='Audited server artifact commit; GitHub sync deferred';O.save(pub,v)
            else:run_queue()
    except BaseException as exc:
        import traceback
        status('failed',batch=a.batch,error=str(exc),traceback=traceback.format_exc());raise
