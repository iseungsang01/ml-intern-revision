"""Preserve failed workflows; start unfitted production and independent readout concurrently."""
import os,sys,time,subprocess,traceback,ctypes,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b134_overnight'));sys.path.insert(0,str(HERE.parent/'b133_reference'))
import common134 as C
from atomic134 import store
WORK=C.OUT/'workflow/recovery1';REFERENCE=C.B.OUT/'reference_recovery1'
BASE_SAVE=C.save;BASE_LOAD=C.load;BASE_SOURCES=C.B.sources

def save(path,value):return store(path,value,BASE_SAVE)
def sources():
    result=BASE_SOURCES()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B133_ADDENDUM3.md',HERE.parent/'PREREGISTRATION_B134_ADDENDUM1.md']:
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');result[rel]=C.sha(p)
    return result
def load(path):
    path=Path(path)
    if path.resolve()==(C.OUT/'workflow/publication_bases.json').resolve():return BASE_LOAD(WORK/'publication_bases.json')
    return BASE_LOAD(path)
C.save=save;C.B.save=save;C.B.sources=sources;C.load=load

def status(phase,**kwargs):
    value={'phase':phase,'attempt':'recovery1','updated':time.time(),'pid':os.getpid(),**kwargs}
    save(WORK/'status.json',value);save(C.OUT/'workflow/status.json',value)
def spawn(mode):
    out=(WORK/(mode+'.stdout.log')).open('xb');err=(WORK/(mode+'.stderr.log')).open('xb')
    p=subprocess.Popen([sys.executable,str(Path(__file__)),mode],cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    out.close();err.close();save(WORK/(mode+'.child.json'),{'pid':p.pid,'started':time.time()});return p
def wait(p,mode,reference=None):
    while p.poll() is None:
        save(WORK/'heartbeat.json',{'updated':time.time(),'parent_pid':os.getpid(),'child_pid':p.pid,'phase':mode,'reference_pid':None if reference is None else reference.pid})
        time.sleep(5)
    save(WORK/(mode+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
    if p.returncode:raise RuntimeError(mode+' failed; scientific outputs preserved, no automatic fit retry')

def queue():
    assert not (C.OUT/'started.json').exists() and not (C.OUT/'fits').exists(),'Production already exists: inspect rather than restart'
    assert BASE_LOAD(C.OUT/'workflow/status.json')['state']=='failed'
    assert BASE_LOAD(C.B.OUT/'reference/status.json')['state']=='failed'
    assert BASE_LOAD(C.B.OUT/'publication.json')['complete'] and BASE_LOAD(C.B.OUT/'audit.json')['all_pass']
    pre=BASE_LOAD(C.OUT/'preflight.json');assert pre['all_pass'] and pre['production_fits']==0
    current=C.sources();assert all(current.get(k)==v for k,v in pre['sources'].items()),'Previously qualified numerical source drift'
    WORK.mkdir(parents=True);assert not (WORK/'started.json').exists()
    save(WORK/'original_failures.json',{'B133_reference':BASE_LOAD(C.B.OUT/'reference/status.json'),'B134_queue':BASE_LOAD(C.OUT/'workflow/status.json')})
    save(C.B.OUT/'reference/status.json',{'state':'running_recovery','live_status':str(REFERENCE/'status.json'),'failure_preserved':str(WORK/'original_failures.json'),'updated':time.time()})
    save(WORK/'started.json',{'started':time.time(),'sources':current,'preflight_sha256':C.sha(C.OUT/'preflight.json'),'production_fits_before':0,
        'original_replays_repeated':False,'scientific_recipes_unchanged':True})
    save(WORK/'publication_bases.json',C.capture_publication_bases())
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    reference=None
    try:
        # Pure readout is no causal prerequisite for already locked TRAIN-only learning.
        reference=spawn('reference');production=spawn('run134.py')
        status('run134.py',state='running',child_pid=production.pid,reference_pid=reference.pid,sleep_prevention_active=bool(awake))
        wait(production,'run134.py',reference)
        for mode in ('report134.py','audit134.py'):
            p=spawn(mode);status(mode,state='running',child_pid=p.pid);wait(p,mode,reference)
        status('waiting_for_reference_before_publication',state='running');wait(reference,'reference')
        assert BASE_LOAD(ROOT/'docs/paper/b133_reference_checks.json')['all_pass']
        p=spawn('publish134.py');status('publish134.py',state='running',child_pid=p.pid);wait(p,'publish134.py')
        status('complete',state='verified_complete')
    except BaseException as exc:
        status('failed',state='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    mode=sys.argv[1] if len(sys.argv)>1 else None
    if mode=='reference':
        import compare133
        compare133.OUT=REFERENCE
        try:
            compare133.run()
            save(C.B.OUT/'reference/status.json',{**BASE_LOAD(REFERENCE/'status.json'),'live_status':str(REFERENCE/'status.json')})
        except BaseException:
            failure={'state':'failed','updated':time.time(),'traceback':traceback.format_exc(),'live_status':str(REFERENCE/'status.json')}
            save(REFERENCE/'status.json',failure);save(C.B.OUT/'reference/status.json',failure);raise
    else:
        os.environ.update(C.PINS)
        if mode is None:queue()
        else:
            assert mode in ('run134.py','report134.py','audit134.py','publish134.py')
            if mode=='run134.py':
                import run134
                original_gp_fit=run134.gp_fit
                def fit_and_receipt(ctx,unit,*args,**kwargs):
                    original_gp_fit(ctx,unit,*args,**kwargs)
                    return C.load(C.OUT/'fits'/unit/'GPfast/complete.json')
                run134.gp_fit=fit_and_receipt
                run134.main()
            else:runpy.run_path(str(C.HERE/mode),run_name='__main__')
