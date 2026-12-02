"""Author-requested continuation of frozen B134 with completed-unit preservation."""
import os,sys,time,subprocess,traceback,ctypes,inspect,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b134_stream'))
import stream134 as S
C=S.C;BASE_SOURCES=C.B.sources
WORK=None

def sources():
    result=BASE_SOURCES()
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B134_ADDENDUM4.md'):
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes()
        old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n')
        result[rel]=C.sha(p)
    return result
C.B.sources=sources

def gp_complete(unit):
    folder=C.OUT/'fits'/unit/'GPfast';info=C.load(folder/'complete.json')
    for policy in C.TRAIN_POLICIES:
        assert C.sha(folder/(policy+'.joblib'))==info[policy]['model_sha256']
        assert C.sha(folder/(policy+'_TRAIN.npz'))==info[policy]['data_sha256']
    return info

def reuse_unit(ctx,unit,files,fits,choices,qualification):
    folder=C.OUT/'fits'/unit;inventory=C.load(WORK/'preserved.json');records=inventory['partial_files']
    expected={(scenario,ep,family+'_trained_'+tp) for scenario in C.SCENARIOS for tp in C.TRAIN_POLICIES
              for ep in (('observed',) if scenario=='normal' else C.TRAIN_POLICIES) for family in C.FAMILIES}
    expected|={(s,'observed' if s=='normal' else 'aware','TRAIN_mixture') for s in C.SCENARIOS}
    rows=[r for r in records if r['unit']==unit]
    if {(r['scenario'],r['policy'],r['variant']) for r in rows}!=expected:return False
    assert len(rows)==len(expected)
    for family in ('LSTM','TCN'):
        fits[unit+'|'+family]=S.PRE.completed_pair(unit,family)
        qualification[unit+'|'+family]={'reused_completed_pair':True,'prior_device_gate_passed_on_original_production_path':True,'prior_gate_numeric_metrics_not_persisted':True}
    fits[unit+'|GPfast']=gp_complete(unit);choices[unit]=C.load(folder/'mixture.json')
    assert choices[unit]['alpha_LSTM']==C.ALPHAS[int(C.np.argmin(choices[unit]['TRAIN_macro_MSE']))]
    for r in rows:
        assert C.sha(ROOT/r['path'])==r['sha256'] and C.sha(ROOT/r['trace'])==r['trace_sha256']
    files.extend(rows);C.progress('reused_completed_unit',unit=unit,files=len(rows),new_optimizer_steps=0)
    return True

def production():
    import train134 as T,run134 as R
    from pair134 import pair
    S.PRE.validate_resume_sources();adopt=S.install_backend();proof=C.load(S.WORK/'reboot_proof.json')
    backend=C.load(S.WORK/'qualification.json')['device']['chosen'];original_device=T.device
    def device():
        import torch
        while True:
            dev,info=original_device()
            if backend=='cpu':return torch.device('cpu'),{**info,'chosen':'cpu','pinned_to_qualification':True}
            if dev.type=='cuda':return dev,{**info,'pinned_to_qualification':True}
            C.progress('waiting_for_qualified_GPU_without_stopping_other_processes');time.sleep(10)
    T.device=device
    T.pair=lambda ctx,u,f,b,ss,d:pair(ctx,u,f,b,ss,d,proof['lost_TCN_active_seconds_total'] if u==C.UNITS[0] and f=='TCN' else 0.,S.PRE.completed_pair,adopt)
    original_gp=R.gp_fit;original_alpha=R.select_alpha
    def gp(ctx,unit,*args):
        folder=C.OUT/'fits'/unit/'GPfast'
        if (folder/'complete.json').exists():return gp_complete(unit)
        assert not folder.exists(),'Incomplete GP artifacts: inspect rather than refit'
        original_gp(ctx,unit,*args);return gp_complete(unit)
    def alpha(ctx,unit,*args):
        p=C.OUT/'fits'/unit/'mixture.json'
        return C.load(p) if p.exists() else original_alpha(ctx,unit,*args)
    original=inspect.getsource(R.main);derived=original
    replacements={"assert not (C.OUT/'started.json').exists(),'No blind fit restart'":"validate_resume_sources()",
        "C.save(C.OUT/'started.json',":"C.save(WORK/'production_started.json',",
        "folder=C.OUT/'fits'/unit;folder.mkdir(parents=True)":"folder=C.OUT/'fits'/unit;folder.mkdir(parents=True,exist_ok=True)",
        "C.fit_files=fit_files":"C.fit_files=fit_files\n        if reuse_unit(ctx,unit,files,fits,choices,qualification):continue"}
    for a,b in replacements.items():assert derived.count(a)==1;derived=derived.replace(a,b)
    namespace=dict(vars(R));namespace.update(WORK=WORK,validate_resume_sources=S.PRE.validate_resume_sources,gp_fit=gp,select_alpha=alpha,reuse_unit=reuse_unit)
    C.save(WORK/'derivation.json',{'original_sha256':C.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':C.hashlib.sha256(derived.encode()).hexdigest(),'replacements':replacements})
    exec(compile(derived,'<B134 completed-unit preserving continuation>','exec'),namespace);namespace['main']()
    preserved=C.load(WORK/'preserved.json')['files'];changed=[]
    for rel,h in preserved.items():
        if C.sha(ROOT/rel)!=h and Path(rel).name!='batch_restore_proof.json':changed.append(rel)
    # Only the previously incomplete pair may advance; its starting hashes stay in preserved.json.
    allowed=C.load(WORK/'preserved.json')['incomplete_pair_prefixes']
    bad=[r for r in changed if not any(r.startswith(prefix) for prefix in allowed)]
    assert not bad,('Preserved completed artifacts changed',bad)
    C.save(WORK/'preservation_checks.json',{'all_pass':True,'changed_incomplete_pair_files':changed,'completed_scientific_files_preserved':True})

def status(phase,**kw):
    value={'phase':phase,'attempt':WORK.name,'updated':time.time(),'pid':os.getpid(),**kw}
    C.save(WORK/'status.json',value);C.save(C.OUT/'workflow/status.json',value)

def queue():
    prior=C.load(C.OUT/'workflow/status.json');assert prior['state']=='stopped_by_author'
    live=subprocess.check_output(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.ProcessId -ne "+str(os.getpid())+" -and $_.CommandLine -match 'b134_(stream|stream_resume|continue|overnight)[\\\\/]' } | Select-Object -ExpandProperty ProcessId"],text=True)
    assert not live.strip(),'Another B134 process is already running'
    S.PRE.validate_resume_sources();assert not WORK.exists();WORK.mkdir(parents=True)
    for rel,h in C.load(S.WORK/'publication_bases.json').items():assert C.sha(ROOT/rel)==h
    files={p.relative_to(ROOT).as_posix():C.sha(p) for p in (C.OUT/'fits').rglob('*') if p.is_file()}
    incomplete=[p.parent.relative_to(ROOT).as_posix()+'/' for p in (C.OUT/'fits').rglob('batch_resume.pt') if not (p.parent/'complete.json').exists()]
    C.save(WORK/'preserved.json',{'prior_status':prior,'files':files,'incomplete_pair_prefixes':incomplete,'partial_files':C.load(C.OUT/'files_partial.json')})
    C.save(WORK/'started.json',{'sources':C.sources(),'started':time.time(),'author_requested_resume':True})
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:
        for mode in ('run134.py','report134.py','audit134.py','publish134.py'):
            with (WORK/(mode+'.stdout.log')).open('xb') as out,(WORK/(mode+'.stderr.log')).open('xb') as err:
                p=subprocess.Popen([sys.executable,str(Path(__file__)),'--attempt',WORK.name,'--mode',mode],cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                status(mode,state='running',child_pid=p.pid)
                while p.poll() is None:
                    C.save(WORK/'heartbeat.json',{'phase':mode,'parent_pid':os.getpid(),'child_pid':p.pid,'updated':time.time()});time.sleep(5)
                C.save(WORK/(mode+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
                if p.returncode:raise RuntimeError(mode+' failed; no automatic retry')
        status('complete',state='verified_complete')
    except BaseException as exc:status('failed',state='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--attempt',required=True);parser.add_argument('--mode',default=None);args=parser.parse_args()
    assert args.attempt.startswith('stream_resume') and args.attempt[len('stream_resume'):].isdigit()
    WORK=C.OUT/'workflow'/args.attempt
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(C.PINS);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if args.mode is None:queue()
    elif args.mode=='run134.py':production()
    else:
        assert args.mode in ('report134.py','audit134.py','publish134.py');S.install_backend();S.runpy.run_path(str(C.HERE/args.mode),run_name='__main__')
