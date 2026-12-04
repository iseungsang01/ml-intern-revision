"""Exact author-requested B135 paired-batch continuation; old source is immutable."""
from pathlib import Path
import os,sys,inspect,subprocess,argparse,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b135_zero_ces'))
import run135 as O
BASE_SOURCES=O.sources;BASE_NATIVE=O.native;BASE_FAST=O.train_fast;BASE_EVALUATE=O.evaluate;BASE_QUALIFY=O.qualification;BASE_READOUT=O.readout_and_audit
WORK=None

def sources():
    r=BASE_SOURCES()
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B135_ADDENDUM2.md'):
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');r[rel]=O.sha(p)
    return r
O.sources=sources

def equal(a,b):
    if isinstance(a,O.torch.Tensor):return isinstance(b,O.torch.Tensor) and O.torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def restore(folder,ctx,unit,family,dev,models,opts):
    p=folder/'batch_resume.pt'
    if not p.exists():
        assert not list(folder.iterdir()),'Unclassified partial native directory'
        return [],{v:0 for v in O.POLICIES},0,0,None,0.
    old=O.torch.load(p,map_location='cpu',weights_only=False)
    assert old['signature']=={'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256'],'device':str(dev)}
    current=sources();assert all(current.get(k)==v for k,v in old['sources'].items())
    for policy in O.POLICIES:
        models[policy].load_state_dict(old['models'][policy]);opts[policy].load_state_dict(old['optimizers'][policy])
        assert equal(models[policy].state_dict(),old['models'][policy]) and equal(opts[policy].state_dict(),old['optimizers'][policy])
    O.torch.set_rng_state(old['cpu_rng']);assert O.torch.equal(O.torch.get_rng_state(),old['cpu_rng'])
    if dev.type=='cuda':
        O.torch.cuda.set_rng_state_all(old['cuda_rng']);assert equal(O.torch.cuda.get_rng_state_all(),old['cuda_rng'])
    O.save(WORK/'batch_restore.json',{'checkpoint_sha256':O.sha(p),'unit':unit,'family':family,'epoch':old['epoch']+1,'next_batch':old['next_start']//16+1,'updates':old['updates'],'exact_parameter_optimizer_rng_equality':True})
    return old['history'],old['updates'],old['epoch'],old['next_start'],old,old['active_seconds']

def native(ctx,unit,family,initial,dev):
    folder=O.OUT/'fits'/unit/family
    if (folder/'complete.json').exists():
        info=O.load(folder/'complete.json');assert info['epochs']==8
        for h in info['history']:assert h['counts']['ZERO']==h['counts']['PRIOR_LOOP'] and h['updates']['ZERO']==h['updates']['PRIOR_LOOP']
        result={}
        for p in O.POLICIES:
            path=folder/(p+'.pt');assert O.sha(path)==info['files'][p+'.pt'];m=O.copy.deepcopy(initial).cpu();m.load_state_dict(O.torch.load(path,map_location='cpu',weights_only=True));result[p]=m.eval()
        O.progress('reused_completed_pair',unit=unit,family=family,new_optimizer_steps=0);return result
    original=inspect.getsource(BASE_NATIVE);derived=original
    replacements={
        'folder.mkdir(parents=True);models=':'folder.mkdir(parents=True,exist_ok=True);models=',
        "source_receipt=load(OUT/'started.json')['sources']":"source_receipt=sources();history,updates,epoch0,offset0,carried,elapsed0=restore(folder,ctx,unit,family,dev,models,opts)",
        'for epoch in range(8):':'for epoch in range(epoch0,8):',
        'for start in range(0,len(order),16):':"if carried is not None and epoch==epoch0:counts=carried['counts'];losses=carried['losses']\n        for start in range(offset0 if epoch==epoch0 else 0,len(order),16):"}
    for a,b in replacements.items():assert derived.count(a)==1;derived=derived.replace(a,b)
    derived=derived.replace('time.monotonic()-started','elapsed0+time.monotonic()-started')
    namespace=dict(vars(O));namespace.update(restore=restore)
    O.save(WORK/(unit+'_'+family+'_derivation.json'),{'original_sha256':O.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':O.hashlib.sha256(derived.encode()).hexdigest(),'replacements':replacements,'all_elapsed_time_expressions_add_saved_active_seconds':True})
    exec(compile(derived,'<B135 source-qualified paired batch restoration>','exec'),namespace)
    return namespace['native'](ctx,unit,family,initial,dev)

def fast(ctx,unit):
    folder=O.OUT/'fits'/unit;p=folder/'fast_complete.json'
    if not p.exists():return BASE_FAST(ctx,unit)
    info=O.load(p);assert O.sha(folder/'fast.joblib')==info['model_sha256'] and O.sha(folder/'fast_TRAIN.npz')==info['data_sha256']
    O.progress('reused_completed_fast',unit=unit,new_fits=0);return O.joblib.load(folder/'fast.joblib')

def evaluate(ctx,unit,models,fast_model,records,native_models=None):
    saved=O.load(WORK/'preserved.json')['prediction_receipts'];rows=[v for v in saved if v['unit']==unit]
    if native_models is None:
        expected={(mode,n) for mode in O.MODES for n in ('fast_HGB','TRAIN_mean','LSTM_original','TCN_original','LSTM_B134','TCN_B134')}
        expected|={(mode,n) for mode in O.MODES[2:] for n in ('shared_GP_direct','shared_GP_loop')}
        if {(v['mode'],v['model']) for v in rows}==expected:
            assert len(rows)==len(expected)
            for r in rows:assert O.sha(ROOT/r['path'])==r['sha256']
            records.extend(rows);O.progress('reused_completed_predictions',unit=unit,files=len(rows));return
    return BASE_EVALUATE(ctx,unit,models,fast_model,records,native_models)

def qualify(ctx,models):
    p=O.OUT/'qualification.json'
    if p.exists():assert O.load(p)['all_pass'];return
    BASE_QUALIFY(ctx,models)

def validate():
    prior=O.load(O.OUT/'workflow/status.json');assert prior['state']=='stopped_by_author'
    stop=O.load(ROOT/prior['stop_receipt'])
    for r in stop['saved_checkpoints']:assert O.sha(ROOT/r['path'])==r['sha256']
    current=sources();old=O.load(O.OUT/'started.json');assert all(current.get(k)==v for k,v in old['sources'].items())

def audit():
    before=O.load(WORK/'preserved.json');allowed=before['incomplete_pair_prefixes']
    for rel,h in before['files'].items():
        if any(rel.startswith(prefix) for prefix in allowed):continue
        assert O.sha(ROOT/rel)==h,'Preserved completed artifact changed: '+rel
    O.save(WORK/'preservation_checks.json',{'all_pass':True,'completed_models_and_predictions_unchanged':True})
    BASE_READOUT()

def main():
    validate();assert not WORK.exists();WORK.mkdir(parents=True)
    live=subprocess.check_output(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.ProcessId -ne "+str(os.getpid())+" -and $_.CommandLine -match 'b135_(zero_ces|resume)[\\\\/]' } | Select-Object -ExpandProperty ProcessId"],text=True);assert not live.strip(),'Another B135 process is running'
    paths=[p for p in (O.OUT/'fits').rglob('*') if p.is_file()]+[ROOT/r['path'] for r in O.load(O.OUT/'files_partial.json')]
    O.save(WORK/'preserved.json',{'files':{p.relative_to(ROOT).as_posix():O.sha(p) for p in paths},'prediction_receipts':O.load(O.OUT/'files_partial.json'),'incomplete_pair_prefixes':[p.parent.relative_to(ROOT).as_posix()+'/' for p in (O.OUT/'fits').rglob('batch_resume.pt') if not (p.parent/'complete.json').exists()]})
    initial=O.load(O.OUT/'workflow/status.json');O.save(WORK/'prior_stop.json',initial)
    checkpoints=[O.torch.load(p,map_location='cpu',weights_only=False) for p in (O.OUT/'fits').rglob('batch_resume.pt') if not (p.parent/'complete.json').exists()];assert len(checkpoints)==1;backend=checkpoints[0]['signature']['device']
    O.torch.backends.cudnn.enabled=False;O.torch.backends.cuda.matmul.allow_tf32=False;O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
    O.T.device=lambda:(O.torch.device(backend),{'chosen':backend,'pinned_to_saved_checkpoint':True})
    O.native=native;O.train_fast=fast;O.evaluate=evaluate;O.qualification=qualify;O.readout_and_audit=audit
    original=inspect.getsource(O.main);derived=original
    a="assert not (OUT/'started.json').exists(),'Prior scientific attempt exists; inspect, never blind retry'";assert derived.count(a)==1;derived=derived.replace(a,'validate_resume()')
    a="save(OUT/'started.json',";assert derived.count(a)==1;derived=derived.replace(a,"save(RESUME_WORK/'started.json',")
    namespace=dict(vars(O));namespace.update(validate_resume=lambda:None,RESUME_WORK=WORK)
    O.save(WORK/'main_derivation.json',{'original_sha256':O.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':O.hashlib.sha256(derived.encode()).hexdigest()})
    exec(compile(derived,'<B135 preserved completed work continuation>','exec'),namespace);namespace['main']()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',required=True);args=p.parse_args();assert args.attempt.startswith('resume') and args.attempt[6:].isdigit();WORK=O.OUT/'workflow'/args.attempt
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS);awake=O.ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:main()
    except BaseException as e:O.save(O.WORK/'status.json',{'state':'failed','attempt':args.attempt,'error':str(e),'traceback':O.traceback.format_exc(),'updated':time.time()});raise
    finally:
        if os.name=='nt' and awake:O.ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
