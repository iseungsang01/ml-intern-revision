"""Author-requested qualified GPU execution; frozen CPU producers stay immutable."""
from pathlib import Path
import os,sys,subprocess,inspect,time,argparse,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b135_resume'))
import resume135 as R
O=R.O;BASE_SOURCES=R.sources;BASE_R_EVAL=R.evaluate;BASE_R_NATIVE=R.native
import qualify_gpu as Q
WORK=None;GPU_CFG=None;BATCH=None

def sources():
    result=BASE_SOURCES()
    files=[*HERE.glob('*.py'),* (HERE.parent/'b136_enhance').glob('*.py')]
    files += [HERE.parent/name for name in ('PREREGISTRATION_B135_ADDENDUM3.md','PREREGISTRATION_B136.md','PREREGISTRATION_B137.md','PREREGISTRATION_B136_ADDENDUM1.md','PREREGISTRATION_B137_ADDENDUM1.md')]
    for p in files:
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result

def wait_gpu():
    while True:
        p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
        assert p.returncode==0,'Cannot inventory GPU resource ownership'
        others=[int(v.strip()) for v in p.stdout.splitlines() if v.strip().isdigit() and int(v.strip())!=os.getpid()]
        if not others:return
        O.save(WORK/'status.json',{'state':'waiting_for_free_GPU','other_compute_process_count':len(others),'updated':time.time(),'pid':os.getpid()});time.sleep(10)

def install_models(models,family):
    O.torch.backends.cudnn.enabled=GPU_CFG[family]['cudnn']
    if GPU_CFG[family]['linear']:
        for m in models.values():Q.FAST.install(m)

def uninstall(models):
    for m in models.values():
        if hasattr(m,'blocks'):
            for block in m.blocks:
                if 'step' in block.__dict__:delattr(block,'step')
    O.torch.backends.cudnn.enabled=False
    return models

def gpu_source(code):
    marker='    opts={p:torch.optim.AdamW';assert code.count(marker)==1
    code=code.replace(marker,'    install_models(models,family)\n'+marker)
    marker="'device':str(dev)}";assert code.count(marker)==1
    return code.replace(marker,"'device':str(dev),'gpu_kernel':GPU_CFG[family]}")

def restore_gpu(folder,ctx,unit,family,dev,models,opts):
    p=folder/'batch_resume.pt'
    if not p.exists():
        assert not list(folder.iterdir());return [],{v:0 for v in O.POLICIES},0,0,None,0.
    old=O.torch.load(p,map_location='cpu',weights_only=False);sig=old['signature']
    assert all(sig[k]==v for k,v in {'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256']}.items())
    if sig['device'].startswith('cuda'):assert sig.get('gpu_kernel')==GPU_CFG[family],'GPU checkpoint kernel identity differs'
    current=sources();assert all(current.get(k)==v for k,v in old['sources'].items())
    for policy in O.POLICIES:
        models[policy].load_state_dict(old['models'][policy]);opts[policy].load_state_dict(old['optimizers'][policy])
        assert R.equal(models[policy].state_dict(),old['models'][policy]) and R.equal(opts[policy].state_dict(),old['optimizers'][policy])
    O.torch.set_rng_state(old['cpu_rng']);assert O.torch.equal(O.torch.get_rng_state(),old['cpu_rng'])
    if old['cuda_rng'] is not None:O.torch.cuda.set_rng_state_all(old['cuda_rng']);assert R.equal(O.torch.cuda.get_rng_state_all(),old['cuda_rng'])
    else:O.torch.cuda.manual_seed_all(135)
    O.save(WORK/'batch_restore.json',{'checkpoint_sha256':O.sha(p),'unit':unit,'family':family,'source_device':sig['device'],'target_device':'cuda','epoch':old['epoch']+1,'next_batch':old['next_start']//16+1,'updates':old['updates'],'exact_parameter_optimizer_CPU_values':True,'new_CUDA_seed_if_no_prior_CUDA_state':135,'future_bitwise_CPU_identity_claimed':False,'gpu_kernel':GPU_CFG[family]})
    return old['history'],old['updates'],old['epoch'],old['next_start'],old,old['active_seconds']

def native_gpu(ctx,unit,family,initial,dev):
    if (O.OUT/'fits'/unit/family/'complete.json').exists():return BASE_R_NATIVE(ctx,unit,family,initial,dev)
    O.torch.backends.cudnn.enabled=GPU_CFG[family]['cudnn'];original,derived,substitutions=native_source()
    namespace=dict(vars(O));namespace.update(restore_gpu=restore_gpu,install_models=install_models,GPU_CFG=GPU_CFG)
    O.save(WORK/(unit+'_'+family+'_derivation.json'),{'original_sha256':O.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':O.hashlib.sha256(derived.encode()).hexdigest(),'substitutions':substitutions,'GPU_kernel':GPU_CFG[family]})
    exec(compile(derived,'<B135 qualified GPU migration>','exec'),namespace);return uninstall(namespace['native'](ctx,unit,family,initial,dev))

def native_source():
    original=inspect.getsource(R.BASE_NATIVE);derived=original
    substitutions={'folder.mkdir(parents=True);models=':'folder.mkdir(parents=True,exist_ok=True);models=',
        "source_receipt=load(OUT/'started.json')['sources']":"source_receipt=sources();history,updates,epoch0,offset0,carried,elapsed0=restore_gpu(folder,ctx,unit,family,dev,models,opts)",
        'for epoch in range(8):':'for epoch in range(epoch0,8):',
        'for start in range(0,len(order),16):':"if carried is not None and epoch==epoch0:counts=carried['counts'];losses=carried['losses']\n        for start in range(offset0 if epoch==epoch0 else 0,len(order),16):"}
    for a,b in substitutions.items():assert derived.count(a)==1;derived=derived.replace(a,b)
    derived=derived.replace('time.monotonic()-started','elapsed0+time.monotonic()-started');derived=gpu_source(derived)
    return original,derived,substitutions

def evaluate_gpu(ctx,unit,models,fast,records,native_models=None):
    saved=O.load(R.WORK/'preserved.json')['prediction_receipts']
    if native_models is None:
        rows=[v for v in saved if v['unit']==unit and '_trained' not in v['model']]
        expected={(mode,n) for mode in O.MODES for n in ('fast_HGB','TRAIN_mean','LSTM_original','TCN_original','LSTM_B134','TCN_B134')}
        expected|={(mode,n) for mode in O.MODES[2:] for n in ('shared_GP_direct','shared_GP_loop')}
        if {(v['mode'],v['model']) for v in rows}==expected:
            for r in rows:assert O.sha(ROOT/r['path'])==r['sha256']
            records.extend(rows);O.progress('reused_completed_predictions',unit=unit,files=len(rows));return
        return BASE_R_EVAL(ctx,unit,models,fast,records,None)
    ss=ctx.prepared['val']['D10'];cache={(r['mode'],r['model']):r for r in saved if r['unit']==unit}
    for family,arms in native_models.items():
        jobs=[(family+'_zero_trained','ZERO',arms['ZERO'])]+[(family+'_loop_trained',mode,arms['PRIOR_LOOP']) for mode in O.MODES[1:]]
        for name,mode,m in jobs:
            if (mode,name) in cache:
                r=cache[mode,name];assert O.sha(ROOT/r['path'])==r['sha256'];records.append(r);continue
            pred=[]
            for start in range(0,len(ss),32):pred+=O.replay_nn(ctx,ss[start:start+32],m,mode);O.progress('VAL_replay',unit=unit,model=name,mode=mode,batch=start//32+1)
            O.store_prediction(ctx,unit,ss,pred,name,mode,records)

def pause_cpu():
    prior=O.load(O.OUT/'workflow/status.json');assert prior['state']=='running','Author stop/failure or completed state changed during qualification'
    pid=int(prior['pid']);cmd="$p=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"'; if ($p -and $p.CommandLine -notmatch 'b135_(resume|zero_ces)[\\\\/]') { throw 'CPU process identity mismatch' }; if ($p) { Stop-Process -Id "+str(pid)+" -ErrorAction Stop; Wait-Process -Id "+str(pid)+" -Timeout 15 -ErrorAction SilentlyContinue }; if (Get-Process -Id "+str(pid)+" -ErrorAction SilentlyContinue) { throw 'CPU termination unconfirmed' }"
    subprocess.run(['powershell','-NoProfile','-Command',cmd],check=True,capture_output=True)
    progress=O.load(O.OUT/'progress.json');checks=[{'path':p.relative_to(ROOT).as_posix(),'sha256':O.sha(p)} for p in (O.OUT/'fits').rglob('batch_resume.pt')]
    receipt={'state':'stopped_by_author','reason':'Author requested GPU migration after successful TRAIN qualification','previous_status':prior,'last_progress':progress,'saved_checkpoints':checks,'automatic_restart':False,'updated':time.time()}
    p=WORK/'cpu_migration_stop.json';O.save(p,receipt);O.save(O.OUT/'workflow/status.json',{'state':'stopped_by_author','stop_receipt':p.relative_to(ROOT).as_posix(),'reason':'qualified_GPU_migration','last_progress':progress})

def run_b135():
    pause_cpu();R.WORK=WORK;R.sources=sources;R.native=native_gpu;R.evaluate=evaluate_gpu;O.sources=sources
    original=inspect.getsource(R.main);derived=original
    a='validate();assert not WORK.exists();WORK.mkdir(parents=True)';assert derived.count(a)==1;derived=derived.replace(a,"validate();assert O.load(WORK/'qualification.json')['all_pass']")
    a="assert len(checkpoints)==1;backend=checkpoints[0]['signature']['device']";assert derived.count(a)==1;derived=derived.replace(a,"assert len(checkpoints)<=1;backend='cuda'")
    O.save(WORK/'driver_derivation.json',{'original_sha256':O.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':O.hashlib.sha256(derived.encode()).hexdigest()})
    exec(compile(derived,'<author-requested GPU B135 driver>','exec'),vars(R));R.main()

def run_followup():
    sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
    H.BATCH=BATCH;H.OUT=ROOT/'data'/('.'+BATCH.lower());H.O.OUT=H.OUT;H.O.WORK=H.OUT/'workflow';H.sources=sources
    H.O.PINS={**O.PINS,'CES_ENHANCE_SCOPE':BATCH}
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(H.O.PINS)
    old_source=H.trainer_source;old_train=H.train
    def trainer(batch):
        original,derived,replacements,accumulated=old_source(batch);return original,gpu_source(derived),replacements,accumulated
    def train(*args):
        family=args[2];O.torch.backends.cudnn.enabled=GPU_CFG[family]['cudnn'];return uninstall(old_train(*args))
    H.trainer_source=trainer;H.train=train;H.install_models=install_models;H.GPU_CFG=GPU_CFG;H.O.install_models=install_models;H.O.GPU_CFG=GPU_CFG
    original=inspect.getsource(H.bridge);derived=original
    a="assert old['signature']=={'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256'],'device':str(dev)}";assert derived.count(a)==1
    derived=derived.replace(a,"assert all(old['signature'][k]==v for k,v in {'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256']}.items())")
    a="if dev.type=='cuda':torch.cuda.set_rng_state_all(old['cuda_rng']);assert equal(torch.cuda.get_rng_state_all(),old['cuda_rng'])";assert derived.count(a)==1
    derived=derived.replace(a,"if old['cuda_rng'] is not None:torch.cuda.set_rng_state_all(old['cuda_rng']);assert equal(torch.cuda.get_rng_state_all(),old['cuda_rng'])\n    else:torch.cuda.manual_seed_all(135)")
    exec(compile(derived,'<GPU optimizer bridge>','exec'),vars(H))
    original=inspect.getsource(H.main);derived=original
    a="if BATCH=='B136':dev=torch.device('cpu');device={'chosen':'cpu','continuation_backend_pinned':True}";assert derived.count(a)==1
    derived=derived.replace(a,"if BATCH=='B136':dev=torch.device('cuda');device={'chosen':'cuda','qualified_GPU_migration':True}")
    H.O.T.device=lambda:(O.torch.device('cuda'),{'chosen':'cuda','qualified_GPU':True})
    O.save(WORK/'followup_derivation.json',{'driver_original_sha256':O.hashlib.sha256(original.encode()).hexdigest(),'driver_derived_sha256':O.hashlib.sha256(derived.encode()).hexdigest()})
    exec(compile(derived,'<GPU followup driver>','exec'),vars(H));H.main()

def main():
    global GPU_CFG
    assert not WORK.exists(),'Prior GPU attempt exists; no blind retry';WORK.mkdir(parents=True);O.save(WORK/'gpu_started.json',{'sources':sources(),'started':time.time(),'batch':BATCH})
    if BATCH!='B135':
        sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H;H.prerequisite(BATCH)
    wait_gpu();ctx=O.D.Context();ctx.unit(O.UNITS[0]);models=O.base_models(ctx,O.UNITS[0]);qualified=Q.run(ctx,models,WORK/'qualification.json');GPU_CFG=qualified['selected']
    del ctx,models;O.torch.cuda.empty_cache()
    if BATCH=='B135':run_b135()
    else:run_followup()
    O.save(WORK/'status.json',{'state':'verified_complete','updated':time.time()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',choices=('B135','B136','B137'),required=True);p.add_argument('--validate-code',action='store_true');args=p.parse_args()
    if args.validate_code:
        _,code,_=native_source();compile(code,'<GPU B135 static check>','exec')
        sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
        for batch in ('B136','B137'):
            _,code,_,_=H.trainer_source(batch);compile(gpu_source(code),'<GPU '+batch+' static check>','exec')
        print('GPU B135/B136/B137 derived trainers PASS; no data/probe/fit executed');sys.exit(0)
    BATCH=args.batch;WORK=ROOT/'data'/('.'+BATCH.lower())/'workflow/gpu1'
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS);awake=O.ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:main()
    except BaseException as e:O.save(WORK/'status.json',{'state':'failed','error':str(e),'traceback':traceback.format_exc(),'updated':time.time()});raise
    finally:
        if os.name=='nt' and awake:O.ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
