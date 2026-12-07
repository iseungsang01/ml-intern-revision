"""Pinned distributed execution; numerical experiment sources are unchanged."""
import argparse,hashlib,importlib,json,os,platform,signal,subprocess,sys,tarfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
REMOTE='/home/elicer/extra_jobs/kstar_ces/repo';BASE='/home/elicer/extra_jobs/kstar_ces';PY=BASE+'/venv/bin/python'
UNITS=('V1_r2_k0','V2_s1_k0','V3_q3','V4a')
LOCAL={151:UNITS,152:UNITS,153:UNITS[:2]}
FOLDERS={151:'b151_fusion',152:'b152_uncertainty',153:'b153_sensor_feedback'}
JOBS=ROOT/'data/.distributed_a2'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(tmp,p)
def sources():
    result={}
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B151_B153_A2_DISTRIBUTED.md'):
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_DISTRIBUTED_COMMIT']+':'+rel],cwd=ROOT)
        assert raw==p.read_bytes(),rel;result[rel]=sha(p)
    return result
def modules(n):
    sys.path.insert(0,str(HERE.parent/FOLDERS[n]));c=importlib.import_module('common'+str(n));r=importlib.import_module('run'+str(n));return c,r
def out(n):return ROOT/f'data/.b{n}'
def state(n,phase,**kw):save(out(n)/'status.json',dict(phase=phase,updated=time.time(),**kw))
def fail_parent(n):
    for b in range(149,n):
        p=out(b)/'status.json'
        if p.exists():assert load(p)['phase']!='failed','Parent failed B'+str(b)
def validate(n,unit):
    c,_=modules(n);folder=out(n)/unit;d=load(folder/'fits_complete.json');assert d['all_pass'] and d['sources']==c.sources()
    if n==151:
        assert sha(folder/'gate.pt')==d['gate_sha256'] and sha(folder/'TRAIN_gate.npz')==d['TRAIN_gate_sha256']
        for rel,h in d['expert_hashes'].items():assert sha(ROOT/rel)==h
    else:
        fields={'input':'input.json','history':'history.json','identity':'TRAIN_identity.npz'}
        if n==152:fields['calibration']='calibration.npz'
        for key,file in fields.items():assert sha(folder/file)==d[key+'_sha256']
        for key,h in d['models' if n==152 else 'checkpoints'].items():assert sha(folder/(key+'.pt'))==h
    return d

def available():
    result={'149_verified':(out(149)/'complete.json').exists(),'failed':[],'150_units':{}}
    for n in range(149,154):
        p=out(n)/'status.json'
        if p.exists() and load(p)['phase']=='failed':result['failed'].append(n)
    for u in UNITS:result['150_units'][u]=(out(150)/u/'fits_complete.json').exists()
    return result

def export(n,unit):
    assert ROOT.as_posix()==REMOTE and load(out(149)/'complete.json')['all_pass'];fail_parent(n)
    done=load(out(149)/unit/'fits_complete.json');files={};paths=[out(149)/'complete.json',out(149)/unit/'fits_complete.json']
    names=['neural_continue_e64']+(['neural_continue','lstm_continue'] if n==151 else [])
    for name in names:
        p=out(149)/unit/(name+'.pt');expected=done['checkpoints'][name] if '_e64' in name else done['models'][name];assert sha(p)==expected;paths.append(p)
    if n==151:
        d=load(out(150)/unit/'fits_complete.json');p=out(150)/unit/'Mixer_e128.pt';assert d['all_pass'] and sha(p)==d['checkpoints']['Mixer_e128'];paths.extend((p,out(150)/unit/'fits_complete.json'))
    # Per-unit TRAIN-only raw source identity; no TEST observations opened.
    import numpy as np
    manifest=load(ROOT/'data/.b94/confirm'/(unit+'__1701__TX')/'manifest.json')
    with np.load(ROOT/'data/.b73/grid.npz') as grid:names=grid['names'].copy()
    raw={str(ROOT/'data'/str(names[i])):sha(ROOT/'data'/str(names[i])) for i in manifest['train']}
    for p in paths:files[p.relative_to(ROOT).as_posix()]=sha(p)
    meta={'batch':n,'unit':unit,'files':files,'raw_TRAIN':{Path(k).name:v for k,v in raw.items()}}
    folder=ROOT/'data/.distributed_a2/parents';folder.mkdir(parents=True,exist_ok=True);m=folder/f'{n}_{unit}.json';save(m,meta);target=folder/f'{n}_{unit}.tar.gz'
    with tarfile.open(target,'w:gz') as tar:
        for p in paths:tar.add(p,arcname=p.relative_to(ROOT).as_posix())
        tar.add(m,arcname='_parent_meta.json')
    return {'path':target.as_posix(),'sha256':sha(target)}

def transport(config,tool,*args):return [tool,'-F','NUL','-i',config['key'],'-P' if tool=='scp' else '-p',str(config['port']),'-o','BatchMode=yes','-o','ConnectTimeout=15',*args]
def remote(config,*args):
    command=PY+' '+REMOTE+'/ces_prediction/experiments/compute_dispatch/dispatch.py '+' '.join(args)
    return subprocess.check_output(transport(config,'ssh',config['destination'],command),timeout=180).decode().strip()
def unpack_parent(archive):
    with tarfile.open(archive) as tar:
        meta=json.load(tar.extractfile('_parent_meta.json'))
        for member in tar.getmembers():
            if member.name=='_parent_meta.json':continue
            rel=Path(member.name);assert not rel.is_absolute() and '..' not in rel.parts and member.isfile() and member.name in meta['files']
            raw=tar.extractfile(member).read();assert hashlib.sha256(raw).hexdigest()==meta['files'][member.name];p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():assert sha(p)==meta['files'][member.name],'Existing input mismatch '+member.name
            else:p.write_bytes(raw)
    for name,h in meta['raw_TRAIN'].items():assert sha(ROOT/'data'/name)==h,'Raw TRAIN identity mismatch '+name
    return meta
def acquire(config,n,unit):
    meta=json.loads(remote(config,'--export',str(n),'--unit',unit));folder=JOBS/'parents';folder.mkdir(parents=True,exist_ok=True);p=folder/f'{n}_{unit}.tar.gz'
    subprocess.run(transport(config,'scp',config['destination']+':'+meta['path'],str(p)),check=True,timeout=600);assert sha(p)==meta['sha256'];unpack_parent(p)
def accept(n,unit,h):
    assert ROOT.as_posix()==REMOTE;p=out(n)/'incoming'/f'{unit}.upload.tar.gz';assert sha(p)==h;ready=p.with_name(f'{unit}.ready.tar.gz');assert not ready.exists();os.replace(p,ready)
def upload(config,n,unit):
    validate(n,unit);folder=JOBS/'exports';folder.mkdir(parents=True,exist_ok=True);p=folder/f'{n}_{unit}.tar.gz'
    with tarfile.open(p,'w:gz') as tar:tar.add(out(n)/unit,arcname=unit)
    subprocess.run(transport(config,'scp',str(p),config['destination']+f':{REMOTE}/data/.b{n}/incoming/{unit}.upload.tar.gz'),check=True,timeout=600)
    remote(config,'--accept',str(n),'--unit',unit,'--sha256',sha(p));save(JOBS/f'uploaded_{n}_{unit}.json',{'all_pass':True,'sha256':sha(p),'time':time.time()})

def worker(n,unit,config):
    assert os.name=='nt' and unit in LOCAL[n];dispatch=sources();c,r=modules(n);c.pins();receipt=c.sources();assert c.torch.cuda.is_available()
    if not (out(n)/'started.json').exists():save(out(n)/'started.json',{'sources':receipt,'distributed_sources':dispatch,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}})
    else:assert load(out(n)/'started.json')['sources']==receipt
    assert not (out(n)/unit).exists(),'Existing unit must not be retrained'
    if n==151:r.prepare_unit(unit)
    else:r.fit(unit)
    if n==151:
        # Only receipt path syntax changes across Windows/POSIX; retain the
        # original receipt and every numerical artifact byte unchanged.
        p=out(n)/unit/'fits_complete.json';original=p.read_bytes();d=load(p);(p.parent/'fits_complete.local_original.json').write_bytes(original)
        d['expert_hashes']={key.replace('\\','/'):h for key,h in d['expert_hashes'].items()};d['local_original_receipt_sha256']=hashlib.sha256(original).hexdigest();save(p,d)
    validate(n,unit);save(out(n)/unit/'execution_a2.json',{'unit':unit,'batch':n,'distributed_sources':dispatch,'numerical_implementation':'unchanged original run'+str(n),'platform':platform.system(),'python':platform.python_version(),'torch':c.torch.__version__,'CUDA_build':c.torch.version.cuda,'device':c.torch.cuda.get_device_name(0),'time':time.time()});upload(config,n,unit)

def receive(n,unit):
    p=out(n)/'incoming'/f'{unit}.ready.tar.gz'
    if not p.exists():return False
    stage=out(n)/'incoming'/f'{unit}_a2_stage';stage.mkdir(exist_ok=False)
    with tarfile.open(p) as tar:
        for member in tar.getmembers():
            rel=Path(member.name);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[0]==unit;t=stage/rel
            if member.isdir():t.mkdir(parents=True,exist_ok=True);continue
            assert member.isfile() and not member.issym() and not member.islnk();t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes(tar.extractfile(member).read())
    e=load(stage/unit/'execution_a2.json');assert e['distributed_sources']==sources() and e['batch']==n and e['unit']==unit
    assert not (out(n)/unit).exists();os.replace(stage/unit,out(n)/unit);validate(n,unit);save(out(n)/f'import_{unit}.json',{'all_pass':True,'archive_sha256':sha(p),'execution_sha256':sha(out(n)/unit/'execution_a2.json')});return True

def handoff():
    assert ROOT.as_posix()==REMOTE;receipt=sources()
    patterns={151:('b151_fusion/run151.py',()),152:('b152_dispatch/dispatch152.py',('--server',)),153:('b153_sensor_feedback/run153.py',())}
    for n,(suffix,extra) in patterns.items():
        old=load(out(n)/'status.json');assert old['phase'].startswith('waiting_for_');assert not any((out(n)/u).exists() for u in UNITS)
        pids=[]
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:a=[s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
            except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeDecodeError):continue
            if len(a)==2+len(extra) and a[1].endswith(suffix) and tuple(a[2:])==extra:pids.append(int(proc.name))
        assert len(pids)==1,(n,pids);save(out(n)/'handoff_a2.json',{'previous_status':old,'owned_waiting_parent_pid':pids[0],'dispatch_sources':receipt,'time':time.time()});os.kill(pids[0],signal.SIGTERM);(out(n)/'incoming').mkdir(exist_ok=True);state(n,'waiting_for_distributed_fits')
    # Reuse the already completed original local V1 artifact without refitting.
    sys.path.insert(0,str(HERE.parent/'b152_dispatch'));import dispatch152
    dispatch152.C.pins();assert dispatch152.receive()

def server(n):
    import concurrent.futures
    assert ROOT.as_posix()==REMOTE;c,r=modules(n);c.pins();receipt=c.sources();dispatch=sources();save(out(n)/'started.json',{'sources':receipt,'distributed_sources':dispatch,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}})
    while not (out(n-1)/'complete.json').exists():
        fail_parent(n)
        for u in LOCAL[n]:
            if not (out(n)/u).exists():receive(n,u)
        time.sleep(10)
    assert load(out(n-1)/'complete.json')['all_pass'];fail_parent(n)
    if n==153:
        state(n,'server_training_distributed',server_units=list(UNITS[2:]),local_units=list(LOCAL[n]))
        def fit(u):
            logs=out(n)/'logs';logs.mkdir(exist_ok=True)
            with (logs/(u+'.log')).open('wb') as log:p=subprocess.run([sys.executable,str(c.HERE/f'run{n}.py'),'--unit',u],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=36*3600)
            assert p.returncode==0,'Server worker failed '+u
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(fit,u) for u in UNITS[2:]]
            for job in jobs:job.result()
    state(n,'waiting_for_local_fits',local_units=list(LOCAL[n]))
    while not all((out(n)/u/'fits_complete.json').exists() for u in LOCAL[n]):
        fail_parent(n)
        for u in LOCAL[n]:
            if not (out(n)/u).exists():receive(n,u)
        time.sleep(10)
    for u in UNITS:validate(n,u)
    assert c.sources()==receipt;r.evaluate();report=load(out(n)/'report.json');report['distributed_execution']={'sources':dispatch,'local_units':list(LOCAL[n]),'server_units':[u for u in UNITS if u not in LOCAL[n]],'executions':{u:load(out(n)/u/('execution_a2.json' if (out(n)/u/'execution_a2.json').exists() else 'execution_local.json')) for u in LOCAL[n]},'floating_point_device_variation':True};save(out(n)/'report.json',report);state(n,'independent_verification');subprocess.run([sys.executable,str(c.HERE/f'verify{n}.py')],cwd=ROOT,check=True,timeout=8*3600);state(n,'verified_complete')

def queue(config):
    assert os.name=='nt';dispatch=sources();JOBS.mkdir(exist_ok=True);pending=[(n,u) for n in (151,152,153) for u in LOCAL[n] if not (n==152 and u==UNITS[0])];running={};done=[];logs=JOBS/'logs';logs.mkdir(exist_ok=True)
    while pending or running:
        availability=json.loads(remote(config,'--availability'));assert not availability['failed'],availability
        for key,(p,log,begun) in list(running.items()):
            if p.poll() is None:
                assert time.time()-begun<(36 if key[0]==153 else 8)*3600,'Worker exceeded registered bound';continue
            log.close();assert p.returncode==0,'Local worker failed '+str(key);done.append(key);del running[key]
        for key in list(pending):
            if len(running)>=2:break
            n,u=key
            if not availability['149_verified'] or (n==151 and not availability['150_units'][u]):continue
            # Reserve a slot for short fusion fits while a long sensor job runs.
            if n==153 and any(k[0]==151 for k in pending) and any(k[0]==153 for k in running):continue
            acquire(config,n,u);log=(logs/f'{n}_{u}.log').open('wb');p=subprocess.Popen([sys.executable,str(__file__),'--worker',str(n),'--unit',u,'--config',os.environ['KSTAR_DISTRIBUTED_CONFIG']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);running[key]=(p,log,time.time());pending.remove(key)
        save(JOBS/'local_queue.json',{'sources':dispatch,'updated':time.time(),'phase':'running' if pending or running else 'complete','running':[{'batch':k[0],'unit':k[1],'pid':v[0].pid} for k,v in running.items()],'pending':pending,'completed':done});time.sleep(10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--availability',action='store_true');p.add_argument('--export',type=int);p.add_argument('--accept',type=int);p.add_argument('--sha256');p.add_argument('--handoff',action='store_true');p.add_argument('--server',type=int);p.add_argument('--worker',type=int);p.add_argument('--local-queue',action='store_true');p.add_argument('--unit',choices=UNITS);p.add_argument('--config');a=p.parse_args()
    try:
        if a.availability:print(json.dumps(available()),flush=True)
        elif a.export:print(json.dumps(export(a.export,a.unit)),flush=True)
        elif a.accept:accept(a.accept,a.unit,a.sha256);print('ARCHIVE_ACCEPTED',flush=True)
        elif a.handoff:handoff();print('WAITING_PARENTS_HANDED_OFF',flush=True)
        elif a.server:
            modules(a.server)
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):server(a.server)
        elif a.worker:
            modules(a.worker)
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):worker(a.worker,a.unit,load(a.config))
        elif a.local_queue:os.environ['KSTAR_DISTRIBUTED_CONFIG']=str(Path(a.config).resolve());queue(load(a.config))
        else:p.error('Choose an operation')
    except BaseException as e:
        if a.server:state(a.server,'failed',error=str(e))
        elif a.worker or a.local_queue:save(JOBS/'failure.json',{'error':str(e),'time':time.time(),'batch':a.worker,'unit':a.unit})
        raise
