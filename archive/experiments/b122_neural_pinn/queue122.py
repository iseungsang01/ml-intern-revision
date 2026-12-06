"""Single-start hidden process-aware GPU queue, then CPU audit/publication."""
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
_base=subprocess.Popen
class HiddenPopen(_base):
    def __init__(self,*args,**kw):
        kw['creationflags']=kw.get('creationflags',0)|getattr(subprocess,'CREATE_NO_WINDOW',0)
        super().__init__(*args,**kw)
subprocess.Popen=HiddenPopen
import common122 as C
W=C.OUT/'workflow';PY=Path(sys.executable).with_name('python.exe')


def status(state,**extra):
    C.save(W/'status.json',{'state':state,'updated':time.time(),**extra})
    (C.ROOT/'docs/paper/b122_status.md').write_text('# B122 neural PINN status\n\n'+state+'\n\n'+__import__('json').dumps(extra,indent=2)+'\n',encoding='utf8')


def idle(deadline):
    import psutil
    stable=0
    while time.time()<deadline:
        owners=[]
        for p in psutil.process_iter(['pid','cmdline']):
            try:
                if p.pid!=os.getpid() and any('ces_prediction' in a and 'experiments' in a and a.endswith('.py') for a in (p.info['cmdline'] or [])):owners.append(p.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        usage=[[int(x.strip()) for x in line.split(',')] for line in raw.strip().splitlines()];assert usage
        stable=stable+1 if not owners and all(m<1024 and u<10 for m,u in usage) else 0
        status('waiting_for_gpu',owners=owners,gpus=usage,idle_checks=stable)
        if stable>=3:return
        time.sleep(20)
    raise RuntimeError('GPU idle wait limit reached; no other process stopped')


def stage(label,script,args,deadline):
    env={k:v for k,v in os.environ.items() if not k.startswith('CES_')};env.update(C.ENV)
    env['CES_B122_UNIT']=args[args.index('--unit')+1] if '--unit' in args else 'ALL_UNITS'
    env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with (W/(label+'.stdout.log')).open('xb') as out,(W/(label+'.stderr.log')).open('xb') as err:
        child=subprocess.Popen([str(PY),'-u',str(C.HERE/script),*args],cwd=C.ROOT,env=env,stdout=out,stderr=err)
        while child.poll() is None:
            status('running',phase=label,child_pid=child.pid)
            if time.time()>=deadline:
                child.kill();child.wait();raise RuntimeError('Owned child exceeded registered safety deadline')
            time.sleep(10)
    C.save(W/(label+'_exit.json'),{'returncode':child.returncode,'completed':time.time()})
    assert child.returncode==0,label+' failed; no automatic retry'


def main():
    W.mkdir(parents=True,exist_ok=True);sources=C.sources();now=time.time()
    with (W/'started.json').open('x',encoding='utf8') as f:__import__('json').dump({'started':now,'pid':os.getpid(),'sources':sources,'GPU_end':now+26*3600,'CPU_end':now+28*3600,'production_fits':24},f)
    idle(now+2*3600)
    stage('qualification','train122.py',['--unit',C.UNITS[0],'--kind','combined','--qualify'],min(now+26*3600,time.time()+1200))
    for unit in C.UNITS:
        for kind in C.KINDS:
            stage(unit+'_'+kind,'train122.py',['--unit',unit,'--kind',kind],min(now+26*3600,time.time()+4800))
    stage('audit','audit122.py',[],now+28*3600)
    assert C.read(C.OUT/'audit.json')['all_pass'] and C.sources()==sources
    status('complete',all_pass=True,TEST_accessed=False)
    files=['docs/paper/b122_status.md','docs/paper/b122_pinn.md','docs/paper/b122_pinn.json','docs/paper/b122_constraints.png']
    for cmd in ([str(PY),'-m','pytest','-q'],[str(PY),'ces_prediction/check_records.py'],
                ['git','diff','--check','--',*files],['git','add','--',*files],
                ['git','commit','--only','-m','Publish audited neural PINN TRAIN VAL constraint pilot','--',*files],['git','push','origin','HEAD']):
        subprocess.run(cmd,cwd=C.ROOT,check=True)
    C.save(W/'closeout.json',{'all_pass':True,'completed':time.time()})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        W.mkdir(parents=True,exist_ok=True)
        if not (W/'started.json').exists() or C.read(W/'started.json')['pid']==os.getpid():status('failed',error=repr(e),traceback=traceback.format_exc(),no_retry=True)
        raise
