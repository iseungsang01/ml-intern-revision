"""Detached Elice-only two-worker scheduler, immutable scientific attempt."""
import os,sys,time,subprocess,traceback,threading,concurrent.futures,fcntl
from pathlib import Path
import common147 as C
O=C.O;ABORT=threading.Event()


def status(state,**kw):O.save(C.OUT/'status.json',{'state':state,'updated':time.time(),'pid':os.getpid(),**kw})


def worker(unit):
    if ABORT.is_set():return {'unit':unit,'state':'NOT RUN'}
    assert not (C.OUT/'STOP').exists(),'Author STOP'
    with (C.OUT/(unit+'.stdout.log')).open('xb') as out,(C.OUT/(unit+'.stderr.log')).open('xb') as err:
        child=subprocess.Popen([sys.executable,str(C.HERE/'train147.py'),'--unit',unit],cwd=C.ROOT,stdout=out,stderr=err,env=os.environ.copy())
        O.save(C.OUT/(unit+'_child.json'),{'pid':child.pid,'started':time.time(),'unit':unit})
        try:code=child.wait(timeout=21600)
        except subprocess.TimeoutExpired:
            child.kill();child.wait();ABORT.set();raise RuntimeError('Owned B147 worker exceeded registered6h bound: '+unit)
        if code:ABORT.set();raise RuntimeError(unit+' failed; inspect preserved stderr/progress')
    return {'unit':unit,'state':'fits_complete'}


def main():
    assert os.name=='posix' and C.ROOT==Path('/home/elicer/extra_jobs/kstar_ces/repo'),'Elice only'
    C.OUT.mkdir(exist_ok=True);lock=(C.OUT/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (C.OUT/'started.json').exists(),'No blind retry'
    C.pins();C.prerequisite();sources=C.sources()
    O.save(C.OUT/'started.json',{'sources':sources,'env':C.PINS,'started':time.time(),'pid':os.getpid(),'scope':'RTCAKENN-style scalar adaptation, not original reproduction'})
    status('training',completed_units=0,total_units=4)
    done=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(worker,u) for u in C.UNITS]
        for future in concurrent.futures.as_completed(futures):
            done.append(future.result());status('training',units=done,completed_units=len(done),total_units=4)
    assert all(v['state']=='fits_complete' for v in done)
    status('prediction_and_independent_audit')
    with (C.OUT/'verify.stdout.log').open('xb') as out,(C.OUT/'verify.stderr.log').open('xb') as err:
        subprocess.run([sys.executable,str(C.HERE/'verify147.py')],cwd=C.ROOT,env=os.environ.copy(),stdout=out,stderr=err,check=True,timeout=7200)
    assert O.load(C.OUT/'complete.json')['all_pass'];assert C.sources()==sources
    subprocess.run([sys.executable,'ces_prediction/check_records.py'],cwd=C.ROOT,check=True)
    paths=['docs/paper/b147_rtstyle.json','docs/paper/b147_rtstyle.md','docs/paper/b147_checks.json']
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=C.ROOT).strip()
    subprocess.run(['git','add','--',*paths],cwd=C.ROOT,check=True)
    assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=C.ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Persist audited zero-CES RTCAKENN-style scalar comparison'],cwd=C.ROOT,check=True)
    O.save(C.OUT/'publication.json',{'complete':True,'scope':'Private server artifact commit; GitHub sync deferred'})
    status('verified_complete')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        ABORT.set();C.OUT.mkdir(exist_ok=True);status('failed',error=str(exc),traceback=traceback.format_exc(),remaining_designs='NOT RUN; inspect preserved partial records');raise
