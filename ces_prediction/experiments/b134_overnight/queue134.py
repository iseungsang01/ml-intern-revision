"""Overnight dependency queue; keep system awake, no scientific auto-retries."""
import os,sys,time,subprocess,traceback,ctypes
from pathlib import Path
for key in list(os.environ):
    if key.startswith('CES_'):del os.environ[key]
import common134 as C
os.environ.update(C.PINS);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
FOLDER=C.OUT/'workflow'
def state(phase,**kw):C.save(FOLDER/'status.json',{'phase':phase,'pid':os.getpid(),'updated':time.time(),**kw})
def child(name):
    state(name,state='running')
    with (FOLDER/(name+'.stdout.log')).open('xb') as out,(FOLDER/(name+'.stderr.log')).open('xb') as err:
        p=subprocess.Popen([sys.executable,str(C.HERE/name)],cwd=C.ROOT,env=os.environ.copy(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        C.save(FOLDER/'child.json',{'phase':name,'pid':p.pid,'started':time.time()})
        while p.poll() is None:
            C.save(FOLDER/'heartbeat.json',{'phase':name,'parent_pid':os.getpid(),'child_pid':p.pid,'updated':time.time()});time.sleep(5)
        C.save(FOLDER/(name+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
        if p.returncode:raise RuntimeError(name+' failed; original attempt preserved, no retry')
def main():
    FOLDER.mkdir(parents=True);assert not (FOLDER/'started.json').exists(),'No blind overnight restart'
    C.save(FOLDER/'started.json',{'started':time.time(),'sources':C.sources(),'env':C.PINS,'planned_production_fits':24,'planned_neural_pairs':8,'planned_GP_fits':8,'neural_pair_soft_seconds':1200,'max_epochs':8})
    awake=None
    try:
        if os.name=='nt':awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        state('preflight134.py',state='running',sleep_prevention_active=bool(awake));child('preflight134.py')
        while True:
            original=C.load(C.B.OUT/'workflow/status.json');reference=C.load(C.B.OUT/'reference/status.json') if (C.B.OUT/'reference/status.json').exists() else {}
            if original.get('state')=='failed' or reference.get('state')=='failed':raise RuntimeError('B133 prerequisite failed; no B134 production fit')
            if (C.B.OUT/'publication.json').exists() and reference.get('state')=='verified_complete':break
            state('waiting_for_B133_audit_and_direct_reference',state='queued',sleep_prevention_active=bool(awake));time.sleep(10)
        assert C.load(C.OUT/'preflight.json')['all_pass'] and C.load(C.B.OUT/'audit.json')['all_pass']
        C.save(FOLDER/'publication_bases.json',C.capture_publication_bases())
        for name in ('run134.py','report134.py','audit134.py','publish134.py'):child(name)
        state('complete',state='verified_complete')
    except BaseException as exc:
        state('failed',state='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':main()
