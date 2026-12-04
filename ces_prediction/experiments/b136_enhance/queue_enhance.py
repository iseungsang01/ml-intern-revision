"""One-shot lightweight sequential queue; author stops cancel pending followups."""
from pathlib import Path
import os,json,time,subprocess,sys,ctypes,traceback,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b136_b137_queue'
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(v,indent=2),encoding='utf8')
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:
                if p.name!='status.json':raise
                with (OUT/'status_journal.jsonl').open('a',encoding='utf8') as journal:journal.write(json.dumps(v)+'\n')
                return
            time.sleep(.05)
def load(p):return json.loads(p.read_text(encoding='utf8'))
def status(state,**kw):save(OUT/'status.json',{'state':state,'pid':os.getpid(),'updated':time.time(),**kw})
def main():
    assert not (OUT/'started.json').exists(),'Existing queue attempt: inspect rather than restart'
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B136.md',HERE.parent/'PREREGISTRATION_B137.md']:
        old=subprocess.check_output(['git','show','HEAD:'+p.relative_to(ROOT).as_posix()],cwd=ROOT);assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n')
    save(OUT/'started.json',{'started':time.time(),'pid':os.getpid(),'sequence':['B135','B136','B137']})
    while True:
        prior=ROOT/'data/.b135';state=load(prior/'workflow/status.json')
        if state['state'] in ('stopped_by_author','failed'):
            status('cancelled_prerequisite_stop',prior_state=state);return
        if (prior/'publication.json').exists() and load(prior/'publication.json')['complete']:
            audit=load(ROOT/'docs/paper/b135_checks.json');assert audit['all_pass'];assert audit['report_sha256']==hashlib.sha256((ROOT/'docs/paper/b135_zero_ces.json').read_bytes()).hexdigest();break
        status('waiting_for_B135_verified_publication');time.sleep(15)
    for batch in ('B136','B137'):
        with (OUT/(batch+'.stdout.log')).open('xb') as out,(OUT/(batch+'.stderr.log')).open('xb') as err:
            p=subprocess.Popen([sys.executable,str(HERE/'run_enhance.py'),'--batch',batch],cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while p.poll() is None:status('running',batch=batch,child_pid=p.pid);time.sleep(5)
            save(OUT/(batch+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
            if p.returncode:raise RuntimeError(batch+' failed; queue stops, no retry')
            assert load(ROOT/'data'/('.'+batch.lower())/'publication.json')['complete']
    status('verified_complete')
if __name__=='__main__':
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:main()
    except BaseException as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
