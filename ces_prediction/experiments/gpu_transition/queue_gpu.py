"""Exclusive GPU sequence; qualification failure leaves existing CPU production intact."""
from pathlib import Path
import os,sys,json,time,subprocess,traceback,ctypes
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.gpu_research_queue'
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(v,indent=2),encoding='utf8')
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)
def status(state,**kw):save(OUT/'status.json',{'state':state,'pid':os.getpid(),'updated':time.time(),**kw})
def main():
    assert not (OUT/'started.json').exists();save(OUT/'started.json',{'started':time.time(),'sequence':['B135','B136','B137']})
    for batch in ('B135','B136','B137'):
        with (OUT/(batch+'.stdout.log')).open('xb') as out,(OUT/(batch+'.stderr.log')).open('xb') as err:
            p=subprocess.Popen([sys.executable,str(HERE/'runtime_gpu.py'),'--batch',batch],cwd=ROOT,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while p.poll() is None:status('running_or_qualifying',batch=batch,child_pid=p.pid);time.sleep(5)
            save(OUT/(batch+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
            if p.returncode:raise RuntimeError(batch+' GPU worker failed; no automatic retry or following batch')
            publication=ROOT/'data'/('.'+batch.lower())/'publication.json';assert json.loads(publication.read_text())['complete']
    status('verified_complete')
if __name__=='__main__':
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:main()
    except BaseException as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
