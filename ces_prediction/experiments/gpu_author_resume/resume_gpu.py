"""Explicit author resume of GPU science and its registered sequential followups."""
from pathlib import Path
import os,sys,json,time,subprocess,argparse,traceback,ctypes
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];ATTEMPT=None;QUEUE=None
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(v,indent=2),encoding='utf8')
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)
def load(p):return json.loads(p.read_text(encoding='utf8'))
def status(state,**kw):
    v={'state':state,'pid':os.getpid(),'attempt':'author_resume'+ATTEMPT,'updated':time.time(),**kw};save(QUEUE/'status.json',v);save(QUEUE.parent/'status.json',v)
def worker(batch):
    sys.path.insert(0,str(HERE.parent/'gpu_transition'));import runtime_gpu as G
    base=G.sources
    def sources():
        r=base()
        for p in (HERE.parent/'gpu_transition_recovery/recover_gpu.py',HERE.parent/'PREREGISTRATION_B135_ADDENDUM4.md',Path(__file__),HERE.parent/'PREREGISTRATION_B135_ADDENDUM6.md'):
            rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT);assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');r[rel]=G.O.sha(p)
        return r
    G.sources=sources;G.BATCH=batch
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(G.O.PINS)
    G.WORK=ROOT/'data'/('.'+batch.lower())/('workflow/gpu_author'+ATTEMPT)
    if batch!='B135':G.main();return
    assert not G.WORK.exists();G.WORK.mkdir(parents=True)
    stop=load(ROOT/'data/.b135/workflow/status.json');assert stop['state']=='stopped_by_author';receipt=load(ROOT/stop['stop_receipt'])
    for r in receipt['saved_checkpoints']:assert G.O.sha(ROOT/r['path'])==r['sha256']
    live=subprocess.check_output(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.ProcessId -ne "+str(os.getpid())+" -and ($_.CommandLine -match '(b135_resume|b135_zero_ces)[\\\\/]' -or $_.CommandLine -match '(gpu_transition_recovery|gpu_transition|gpu_author_resume)[\\\\/].*--batch') } | Select-Object -ExpandProperty ProcessId"],text=True);assert not live.strip(),'Previous research producer still running'
    prior=ROOT/'data/.b135/workflow/gpu_recovery1';q=load(prior/'qualification.json');assert q['all_pass'];current=sources()
    old=load(prior/'started.json')['sources'];assert all(current.get(k)==v for k,v in old.items())
    (G.WORK/'qualification.json').write_bytes((prior/'qualification.json').read_bytes());assert G.O.sha(G.WORK/'qualification.json')==G.O.sha(prior/'qualification.json')
    save(G.WORK/'continuation_proof.json',{'sources':current,'stop_receipt':stop['stop_receipt'],'GPU_qualification_sha256':G.O.sha(prior/'qualification.json'),'last_progress':receipt['last_progress'],'no_repeated_fit_or_qualification':True})
    G.GPU_CFG=q['selected'];G.pause_cpu=lambda:None;G.wait_gpu();G.run_b135();save(G.WORK/'status.json',{'state':'verified_complete','updated':time.time()})
def queue():
    assert not (QUEUE/'started.json').exists();assert load(ROOT/'data/.b135/workflow/status.json')['state']=='stopped_by_author'
    save(QUEUE/'started.json',{'started':time.time(),'prior_queue_status':load(QUEUE.parent/'status.json'),'sequence':['B135','B136','B137']})
    for batch in ('B135','B136','B137'):
        with (QUEUE/(batch+'.stdout.log')).open('xb') as out,(QUEUE/(batch+'.stderr.log')).open('xb') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__)),'--attempt',ATTEMPT,'--batch',batch],cwd=ROOT,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            while p.poll() is None:status('running',batch=batch,child_pid=p.pid);time.sleep(5)
            save(QUEUE/(batch+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
            if p.returncode:raise RuntimeError(batch+' failed; no automatic retry or following jobs')
            assert load(ROOT/'data'/('.'+batch.lower())/'publication.json')['complete']
    status('verified_complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',required=True);p.add_argument('--batch',choices=('B135','B136','B137'));a=p.parse_args();assert a.attempt.isdigit();ATTEMPT=a.attempt;QUEUE=ROOT/'data/.gpu_research_queue'/('author_resume'+ATTEMPT)
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:worker(a.batch) if a.batch else queue()
    except BaseException as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
