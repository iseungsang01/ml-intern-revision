"""Author-requested continuation; reuse complete pair, restart only unsaved interrupted pair."""
import os,sys,time,subprocess,traceback,ctypes,inspect,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b134_recovery'));sys.path.insert(0,str(HERE.parent/'b134_overnight'))
import resume134 as OLD
import common134 as C
BASE_SAVE=C.save;BASE_LOAD=C.load;BASE_SOURCES=C.B.sources
WORK=C.OUT/'workflow/continue1';STOP=C.OUT/'workflow/recovery1/author_stop.json'

def sources():
    result=BASE_SOURCES()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B134_ADDENDUM2.md']:
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');result[rel]=C.sha(p)
    return result
def save(path,value):
    path=Path(path)
    if path.name=='partition.json' and path.exists():
        assert BASE_LOAD(path)==value,'Existing TRAIN partition drift';return True
    return BASE_SAVE(path,value)
def load(path):
    path=Path(path)
    if path.resolve()==(C.OUT/'workflow/publication_bases.json').resolve():return BASE_LOAD(WORK/'publication_bases.json')
    return BASE_LOAD(path)
C.save=save;C.load=load;C.B.sources=sources

def completed_pair(unit,family):
    folder=C.OUT/'fits'/unit/family;info=load(folder/'complete.json');history=load(folder/'history.json')
    assert len(history)==info['epochs'] and 1<=len(history)<=C.MAX_EPOCHS
    assert info['updates']==history[-1]['updates']
    for e in history:assert e['counts']['observed']==e['counts']['aware'] and e['updates']['observed']==e['updates']['aware']
    for rel,h in info['files'].items():assert C.sha(folder/rel)==h,'Completed checkpoint drift'
    if unit==C.UNITS[0] and family=='LSTM':
        assert info==load(STOP)['completed_fit_receipts']['data/.b134/fits/V1_r2_k0/LSTM/complete.json']
    return info

def validate_resume_sources():
    stop=load(STOP);assert stop['state']=='stopped_by_author'
    previous=load(C.OUT/'started.json');current=C.sources()
    assert all(current.get(k)==v for k,v in previous['sources'].items()),'Original numerical/provenance source drift'
    assert load(C.B.OUT/'audit.json')['all_pass'] and load(ROOT/'docs/paper/b133_reference_checks.json')['all_pass']
    completed_pair(C.UNITS[0],'LSTM')

def save_full(folder,models,opts,history,updates,started,dev):
    import torch
    value={'epoch':history[-1]['epoch'],'history':history,'updates':updates.copy(),
        'models':{p:{k:v.detach().cpu() for k,v in m.state_dict().items()} for p,m in models.items()},
        'optimizers':{p:o.state_dict() for p,o in opts.items()},'cpu_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if dev.type=='cuda' else None,
        'active_seconds_this_attempt':time.monotonic()-started,'soft_pair_seconds_this_attempt':C.PAIR_SECONDS,
        'production_receipt_sha256':C.sha(WORK/'production_started.json')}
    path=folder/'resume_full.pt';tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()));torch.save(value,tmp)
    for i in range(20):
        try:os.replace(tmp,path);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)

def production():
    import train134 as T
    import run134 as R
    validate_resume_sources();proof=load(WORK/'continuation_proof.json')
    pair_source=inspect.getsource(T.pair)
    guard="folder.mkdir(parents=True);assert not list(folder.glob('*.pt'))"
    assert pair_source.count(guard)==1
    pair_derived=pair_source.replace(guard,"folder.mkdir(parents=True,exist_ok=True);assert not list(folder.glob('*.pt'))")
    marker="C.save(folder/'history.json',history)";assert pair_derived.count(marker)==1
    pair_derived=pair_derived.replace(marker,marker+'\n        save_full(folder,models,opts,history,updates,started,dev)')
    namespace=dict(vars(T));namespace['save_full']=save_full
    exec(compile(pair_derived,'<B134 epoch checkpoints and guarded empty-dir restart>','exec'),namespace);fresh_pair=namespace['pair']
    def pair(ctx,unit,family,base,segments,dev):
        folder=C.OUT/'fits'/unit/family
        if (folder/'complete.json').exists():
            info=completed_pair(unit,family);save(WORK/f'reused_{unit}_{family}.json',{'checkpoint_sha256':info['files'],'new_optimizer_steps':0})
            C.progress('reused_completed_pair',unit=unit,family=family,epochs=info['epochs']);return info
        assert not folder.exists() or not list(folder.iterdir()),'Unexpected incomplete checkpoint; inspect instead of overwrite'
        old_budget=C.PAIR_SECONDS;prior=proof['interrupted_TCN_active_seconds'] if unit==C.UNITS[0] and family=='TCN' else 0.
        C.PAIR_SECONDS=max(0.,old_budget-prior)
        try:info=fresh_pair(ctx,unit,family,base,segments,dev)
        finally:C.PAIR_SECONDS=old_budget
        info={**info,'previous_interrupted_active_seconds':prior,'aggregate_active_seconds':info['seconds']+prior,
            'exact_mid_epoch_continuation':False if prior else None,
            'files':{**info['files'],'resume_full.pt':C.sha(folder/'resume_full.pt')}}
        save(folder/'complete.json',info);return info
    T.pair=pair
    original_gp_fit=R.gp_fit
    def gp_fit(ctx,unit,*args,**kwargs):
        original_gp_fit(ctx,unit,*args,**kwargs);return load(C.OUT/'fits'/unit/'GPfast/complete.json')
    main_source=inspect.getsource(R.main)
    replacements={"assert not (C.OUT/'started.json').exists(),'No blind fit restart'":"validate_resume_sources()",
        "C.save(C.OUT/'started.json',":"C.save(WORK/'production_started.json',",
        "folder=C.OUT/'fits'/unit;folder.mkdir(parents=True)":"folder=C.OUT/'fits'/unit;folder.mkdir(parents=True,exist_ok=True)"}
    main_derived=main_source
    for old,new in replacements.items():assert main_derived.count(old)==1;main_derived=main_derived.replace(old,new)
    ns=dict(vars(R));ns.update(WORK=WORK,validate_resume_sources=validate_resume_sources,gp_fit=gp_fit)
    exec(compile(main_derived,'<B134 reuse completed fit and preserve original start receipt>','exec'),ns)
    save(WORK/'derivation.json',{'main_original_sha256':C.hashlib.sha256(main_source.encode()).hexdigest(),'main_derived_sha256':C.hashlib.sha256(main_derived.encode()).hexdigest(),
        'pair_original_sha256':C.hashlib.sha256(pair_source.encode()).hexdigest(),'pair_derived_sha256':C.hashlib.sha256(pair_derived.encode()).hexdigest(),'replacements':replacements,
        'extra_checkpoint':'Full paired model/optimizer/RNG/history state after each complete epoch; no change to gradient/forward equations.'})
    ns['main']()

def status(phase,**kw):
    v={'phase':phase,'attempt':'continue1','updated':time.time(),'pid':os.getpid(),**kw}
    save(WORK/'status.json',v);save(C.OUT/'workflow/status.json',v)
def child(mode):
    with (WORK/(mode+'.stdout.log')).open('xb') as out,(WORK/(mode+'.stderr.log')).open('xb') as err:
        p=subprocess.Popen([sys.executable,str(Path(__file__)),mode],cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        save(WORK/'child.json',{'phase':mode,'pid':p.pid,'started':time.time()});status(mode,state='running',child_pid=p.pid)
        while p.poll() is None:
            save(WORK/'heartbeat.json',{'phase':mode,'parent_pid':os.getpid(),'child_pid':p.pid,'updated':time.time()});time.sleep(5)
        save(WORK/(mode+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
        if p.returncode:raise RuntimeError(mode+' failed; no automatic scientific retry')

def queue():
    assert load(C.OUT/'workflow/status.json')['state']=='stopped_by_author'
    assert not (C.OUT/'complete.json').exists() and not (C.OUT/'files_partial.json').exists()
    validate_resume_sources();tcndir=C.OUT/'fits'/C.UNITS[0]/'TCN';assert tcndir.is_dir() and not list(tcndir.iterdir())
    receipts=sorted((C.OUT/'fits').glob('*/*/complete.json'));assert receipts==[C.OUT/'fits'/C.UNITS[0]/'LSTM/complete.json']
    stop=load(STOP);prior=max(0.,float(stop['stopped'])-tcndir.stat().st_ctime)
    WORK.mkdir(parents=True);assert not (WORK/'started.json').exists()
    proof={'author_resume':time.time(),'sources':C.sources(),'stop_receipt_sha256':C.sha(STOP),'old_production_receipt_sha256':C.sha(C.OUT/'started.json'),
        'completed_LSTM':completed_pair(C.UNITS[0],'LSTM'),'interrupted_TCN_active_seconds':prior,'interrupted_TCN_restart':'original B105 initialization and original seed; no saved model/optimizer/RNG from partial epoch',
        'TCN_budget_remaining_soft_seconds':max(0.,C.PAIR_SECONDS-prior),'planned_total_fits':24,'reused_completed_fits':2,'remaining_fits':22,'automatic_scientific_retry':False}
    save(WORK/'continuation_proof.json',proof);save(WORK/'started.json',{'started':time.time(),'sources':C.sources()})
    save(WORK/'publication_bases.json',C.capture_publication_bases())
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:
        for mode in ('run134.py','report134.py','audit134.py','publish134.py'):child(mode)
        status('complete',state='verified_complete')
    except BaseException as exc:
        status('failed',state='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(C.PINS);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    mode=sys.argv[1] if len(sys.argv)>1 else None
    if mode is None:queue()
    elif mode=='run134.py':production()
    else:
        assert mode in ('report134.py','audit134.py','publish134.py');runpy.run_path(str(C.HERE/mode),run_name='__main__')
