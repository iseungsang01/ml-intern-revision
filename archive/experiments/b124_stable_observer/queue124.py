"""Hidden single-start GPU queue; full audit/publication and session notification."""
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import common124 as C
W=C.OUT/'workflow';PY=Path(sys.executable).with_name('python.exe')

def status(state,**extra):
    C.save(W/'status.json',{'state':state,'updated':time.time(),**extra})
    (C.ROOT/'docs/paper/b124_status.md').write_text('# B124 causal physics informed NN status\n\n'+state+'\n\n'+__import__('json').dumps(extra,indent=2)+'\n',encoding='utf8')

def notify(message):
    if os.environ.get('CVMUX')!='1' or not os.environ.get('CVMUX_SESSION_ID'):return
    app=Path(os.environ['LOCALAPPDATA'])/'Programs/cvmux'
    env={**os.environ,'ELECTRON_RUN_AS_NODE':'1'}
    r=subprocess.run([str(app/'cvmux.exe'),str(app/'resources/cli/cvmux.mjs'),'--json','notify',message,
        '--title','인과 물리 신경망 실험','--session',os.environ['CVMUX_SESSION_ID']],env=env,capture_output=True,encoding='utf8',timeout=30)
    C.save(W/'notification.json',{'returncode':r.returncode,'sent':time.time(),'response':r.stdout,'error':r.stderr})

def idle(deadline):
    import psutil
    stable=0
    ancestors={p.pid for p in psutil.Process().parents()}|{os.getpid()}
    while time.time()<deadline:
        owners=[]
        for p in psutil.process_iter(['pid','cmdline']):
            try:
                if p.pid not in ancestors and any('ces_prediction' in a and 'experiments' in a and a.endswith('.py') for a in (p.info['cmdline'] or [])):owners.append(p.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        usage=[[int(x.strip()) for x in line.split(',')] for line in raw.strip().splitlines()];assert usage
        stable=stable+1 if not owners and all(m<1024 and u<10 for m,u in usage) else 0
        status('waiting_for_gpu',owners=owners,gpus=usage,idle_checks=stable)
        if stable>=3:return
        time.sleep(20)
    raise RuntimeError('GPU wait safety limit; no other process stopped')

def stage(label,script,args,deadline):
    env={k:v for k,v in os.environ.items() if not k.startswith('CES_')};env.update(C.ENV)
    env['CES_B124_UNIT']=args[args.index('--unit')+1] if '--unit' in args else 'ALL_UNITS'
    env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with (W/(label+'.stdout.log')).open('xb') as out,(W/(label+'.stderr.log')).open('xb') as err:
        child=subprocess.Popen([str(PY),'-u',str(C.HERE/script),*args],cwd=C.ROOT,env=env,stdout=out,stderr=err)
        while child.poll() is None:
            status('running',phase=label,child_pid=child.pid)
            if time.time()>=deadline:
                child.kill();child.wait();raise RuntimeError('Owned child exceeded registered safety boundary')
            time.sleep(10)
    C.save(W/(label+'_exit.json'),{'returncode':child.returncode,'completed':time.time()})
    assert child.returncode==0,label+' failed; no automatic retry'

def main():
    W.mkdir(parents=True,exist_ok=True);sources=C.sources();now=time.time()
    with (W/'started.json').open('x',encoding='utf8') as f:__import__('json').dump({'started':now,'pid':os.getpid(),'sources':sources,
        'GPU_end':now+40*3600,'CPU_end':now+48*3600,'production_fits':12},f)
    stage('stored_diagnosis','diagnose124.py',[],min(now+48*3600,time.time()+1800))
    idle(now+2*3600)
    stage('qualification','train124.py',['--unit',C.UNITS[0],'--qualify'],min(now+40*3600,time.time()+1800))
    for unit in C.UNITS:
        for kind in C.KINDS:
            stage(unit+'_'+kind,'train124.py',['--unit',unit,'--kind',kind],min(now+40*3600,time.time()+9000))
    stage('audit','audit124.py',[],now+48*3600)
    assert C.read(C.OUT/'audit.json')['all_pass'] and C.sources()==sources
    status('publishing',all_pass=True,TEST_constructed_or_scored=False)
    record='B124 COMPLETE / independently audited:12 registered full-prefix GPU fits, all selected VAL outputs independently replayed with NumPy, raw-time NBI convolution checks and shared/specialized GP paired intervals published in docs/paper/b124_observer.json/md. Stable positive scalar state and forward exposure-readout hypotheses; no calibrated thermal PDE claim. Stored-fit diagnosis in b124_diagnostics.json/md and b124_training_diagnosis.png. No TEST constructed/scored. Older PREPARED/RUNNING entries are historical.\n\n'
    for rel in ('README.md','HANDOVER.md','ces_prediction/experiments/README.md'):
        p=C.ROOT/rel;text=p.read_text(encoding='utf8');first,rest=text.split('\n',1);p.write_text(first+'\n\n'+record+rest.lstrip('\n'),encoding='utf8')
    log=C.ROOT/'THESIS_RESULTS.md'
    with log.open('a',encoding='utf8') as f:
        f.write('\n\n## B124 stable observer and exposure readout\n\n'+record+'Source: docs/paper/b124_observer.json. All four designs, matched direct positive NN, stable instantaneous state and forward-exposure-average state outputs. Descriptive aggregate points and within-design conditional intervals must be read together; no physical coefficient identification.\n\n')
        for kind,v in C.read(C.OUT/'audit.json')['aggregate_descriptive'].items():f.write(kind+': '+__import__('json').dumps(v,sort_keys=True)+'\n\n')
    # Publication formatting only; never repeat the prior EOF-blank-line failure.
    log.write_text(log.read_text(encoding='utf8').rstrip()+'\n',encoding='utf8')
    files=['docs/paper/b124_status.md','docs/paper/b124_observer.md','docs/paper/b124_observer.json',
        'docs/paper/b124_diagnostics.md','docs/paper/b124_diagnostics.json','docs/paper/b124_training_diagnosis.png',
        'README.md','HANDOVER.md','ces_prediction/experiments/README.md','THESIS_RESULTS.md']
    status('complete',all_pass=True,TEST_constructed_or_scored=False,publication='checks and push pending; final closeout follows')
    for cmd in ([str(PY),'-m','pytest','-q'],[str(PY),'ces_prediction/check_records.py'],
        ['git','diff','--check','--',*files],['git','add','--',*files],
                ['git','commit','--only','-m','Publish independently audited stable observer and exposure ablations','--',*files],['git','push','origin','HEAD']):
        with (W/'publication_checks.log').open('ab') as log_output:
            done=subprocess.run(cmd,cwd=C.ROOT,stdout=log_output,stderr=subprocess.STDOUT)
        C.save(W/'last_publication_check.json',{'command':cmd,'returncode':done.returncode,'completed':time.time()})
        assert done.returncode==0,'Publication check failed; see captured log'
    C.save(W/'closeout.json',{'all_pass':True,'completed':time.time()})
    notify('인과 물리 신경망 비교 완료: 12개 학습과 독립 검산, 결과 커밋·푸시를 마쳤습니다. docs/paper/b124_observer.md')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        W.mkdir(parents=True,exist_ok=True)
        if not (W/'started.json').exists() or C.read(W/'started.json')['pid']==os.getpid():
            status('failed',error=repr(e),traceback=traceback.format_exc(),no_retry=True)
            try:notify('인과 물리 신경망 실험이 멈췄습니다. 상태와 체크포인트는 data/.b124/workflow에 보존했습니다. '+str(e))
            except Exception:pass
        raise
