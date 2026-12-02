"""Resume after machine reboot, without claiming unsaved epoch progress survived."""
import os,sys,time,subprocess,traceback,ctypes,inspect,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b134_continue'));sys.path.insert(0,str(HERE.parent/'b134_recovery'))
import continue134 as PRE
import common134 as C
BASE_SAVE=C.save;BASE_LOAD=C.load;BASE_SOURCES=C.B.sources
WORK=C.OUT/'workflow/stream1'
def sources():
    result=BASE_SOURCES()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B134_ADDENDUM3.md']:
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');result[rel]=C.sha(p)
    return result
def load(path):
    path=Path(path)
    if path.resolve()==(C.OUT/'workflow/publication_bases.json').resolve():return BASE_LOAD(WORK/'publication_bases.json')
    return BASE_LOAD(path)
C.B.sources=sources;C.load=load
def status(phase,**kw):
    value={'phase':phase,'attempt':'stream1','updated':time.time(),'pid':os.getpid(),**kw}
    C.save(WORK/'status.json',value);C.save(C.OUT/'workflow/status.json',value)
def install_backend():
    import data133 as D
    import fast134
    qualified=load(WORK/'qualification.json');assert qualified['all_pass']
    if qualified['adopt_TCN_linear']:
        original=D.Context.models
        def models(ctx,unit):
            out=original(ctx,unit);fast134.install(out['TCN']);return out
        D.Context.models=models
    return qualified['adopt_TCN_linear']
def production():
    import train134 as T
    import run134 as R
    from pair134 import pair
    PRE.validate_resume_sources();adopt=install_backend();proof=load(WORK/'reboot_proof.json')
    qualified_device=load(WORK/'qualification.json')['device']['chosen'];original_device=T.device
    def pinned_device():
        import torch
        while True:
            dev,info=original_device()
            if qualified_device=='cpu':return torch.device('cpu'),{**info,'chosen':'cpu','pinned_to_qualification':True}
            if dev.type=='cuda':return dev,{**info,'pinned_to_qualification':True}
            C.progress('waiting_for_qualified_GPU_without_stopping_other_processes');time.sleep(10)
    T.device=pinned_device
    def fit_pair(ctx,unit,family,base,segments,dev):
        prior=proof['lost_TCN_active_seconds_total'] if unit==C.UNITS[0] and family=='TCN' else 0.
        return pair(ctx,unit,family,base,segments,dev,prior,PRE.completed_pair,adopt)
    T.pair=fit_pair;original_gp=R.gp_fit
    def gp(ctx,unit,*args,**kw):original_gp(ctx,unit,*args,**kw);return load(C.OUT/'fits'/unit/'GPfast/complete.json')
    original=inspect.getsource(R.main);derived=original
    replacements={"assert not (C.OUT/'started.json').exists(),'No blind fit restart'":"validate_resume_sources()",
        "C.save(C.OUT/'started.json',":"C.save(WORK/'production_started.json',",
        "folder=C.OUT/'fits'/unit;folder.mkdir(parents=True)":"folder=C.OUT/'fits'/unit;folder.mkdir(parents=True,exist_ok=True)"}
    for a,b in replacements.items():assert derived.count(a)==1;derived=derived.replace(a,b)
    namespace=dict(vars(R));namespace.update(WORK=WORK,validate_resume_sources=PRE.validate_resume_sources,gp_fit=gp)
    exec(compile(derived,'<B134 machine-reboot batch-checkpoint driver>','exec'),namespace)
    C.save(WORK/'derivation.json',{'original_sha256':C.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':C.hashlib.sha256(derived.encode()).hexdigest(),'replacements':replacements})
    namespace['main']()
def child(mode):
    with (WORK/(mode+'.stdout.log')).open('xb') as out,(WORK/(mode+'.stderr.log')).open('xb') as err:
        p=subprocess.Popen([sys.executable,str(Path(__file__)),mode],cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        C.save(WORK/'child.json',{'phase':mode,'pid':p.pid,'started':time.time()});status(mode,state='running',child_pid=p.pid)
        while p.poll() is None:
            C.save(WORK/'heartbeat.json',{'phase':mode,'parent_pid':os.getpid(),'child_pid':p.pid,'updated':time.time()});time.sleep(5)
        C.save(WORK/(mode+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
        if p.returncode:raise RuntimeError(mode+' failed; no automatic scientific retry')
def queue():
    PRE.validate_resume_sources();assert not WORK.exists();WORK.mkdir(parents=True)
    old=C.OUT/'workflow/continue1';started=load(old/'production_started.json');beat=load(old/'heartbeat.json');previous=load(old/'continuation_proof.json')
    tcndir=C.OUT/'fits'/C.UNITS[0]/'TCN';assert tcndir.is_dir() and not list(tcndir.iterdir()),'Unexpected TCN state; inspect before restart'
    # OS reboot externally verified before this registration; do not trust stale running status as liveness.
    live=subprocess.check_output(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.CommandLine -match 'b134_continue[\\\\/]continue134.py' } | Select-Object -ExpandProperty ProcessId"],text=True)
    assert not live.strip(),'Previous scientific process still running'
    proof={'sources':C.sources(),'original_heartbeat':beat,'old_production_sha256':C.sha(old/'production_started.json'),'last_progress':load(C.OUT/'progress.json'),
        'lost_TCN_active_seconds_total':previous['interrupted_TCN_active_seconds']+max(0.,beat['updated']-started['started']),
        'reason':'Machine reboot confirmed by Win32_OperatingSystem.LastBootUpTime; no Python processes or TCN checkpoint remained.',
        'reused_completed_fits':2,'remaining_fits':22,'unsaved_45_batches_recovered':False}
    C.save(WORK/'reboot_proof.json',proof);C.save(WORK/'started.json',{'started':time.time(),'sources':C.sources()})
    C.save(WORK/'publication_bases.json',C.capture_publication_bases())
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:
        for mode in ('qualify134.py','run134.py','report134.py','audit134.py','publish134.py'):child(mode)
        status('complete',state='verified_complete')
    except BaseException as exc:status('failed',state='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(C.PINS);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    mode=sys.argv[1] if len(sys.argv)>1 else None
    if mode is None:queue()
    elif mode=='qualify134.py':runpy.run_path(str(HERE/mode),run_name='__main__')
    elif mode=='run134.py':production()
    else:
        assert mode in ('report134.py','audit134.py','publish134.py');install_backend();runpy.run_path(str(C.HERE/mode),run_name='__main__')
