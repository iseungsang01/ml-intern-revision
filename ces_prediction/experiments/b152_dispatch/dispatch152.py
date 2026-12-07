"""B152 A1: unchanged V1 fit on author-authorized local GPU, rest on Elice."""
import argparse,os,sys,json,time,subprocess,hashlib,tarfile,signal,platform,threading
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b152_uncertainty'))
import common152 as C
import run152 as R
O=C.O;UNIT=C.UNITS[0];BASE=Path('/home/elicer/extra_jobs/kstar_ces');REMOTE=BASE/'repo'

def sources():
    result={}
    for path in (Path(__file__),HERE.parent/'PREREGISTRATION_B152_A1_LOCAL.md'):
        rel=path.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B152_DISPATCH_COMMIT']+':'+rel],cwd=ROOT)
        assert raw==path.read_bytes(),rel;result[rel]=hashlib.sha256(raw).hexdigest()
    return result

def validate(folder):
    done=O.load(folder/'fits_complete.json');assert done['all_pass'] and done['sources']==C.sources()
    for name,file in [('input','input.json'),('history','history.json'),('identity','TRAIN_identity.npz'),('calibration','calibration.npz')]:assert O.sha(folder/file)==done[name+'_sha256']
    for name,h in done['models'].items():assert O.sha(folder/(name+'.pt'))==h
    return done

def parent_failed():
    for n in (149,150,151):
        path=ROOT/f'data/.b{n}/status.json'
        if path.exists():assert O.load(path)['phase']!='failed','Parent B'+str(n)+' failed'

def export_parent():
    assert ROOT==REMOTE;parent_failed();folder=C.N.OUT/UNIT;done=O.load(folder/'fits_complete.json');path=folder/'neural_continue_e64.pt';assert done['all_pass'] and O.sha(path)==done['checkpoints']['neural_continue_e64']
    target=BASE/'b152_local_V1_parent.tar.gz'
    with tarfile.open(target,'w:gz') as tar:
        for path in (path,folder/'fits_complete.json'):tar.add(path,arcname=path.relative_to(ROOT).as_posix())
    print(json.dumps({'path':str(target),'sha256':O.sha(target),'checkpoint_sha256':done['checkpoints']['neural_continue_e64']}),flush=True)

def handoff():
    assert ROOT==REMOTE;receipt=sources();state=O.load(C.OUT/'status.json');assert state['phase']=='waiting_for_B151';assert not any((C.OUT/u).exists() for u in C.UNITS)
    found=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if len(args)==3 and args[1].endswith(b'ces_prediction/experiments/b152_uncertainty/run152.py') and args[2]==b'':found.append(int(proc.name))
    assert len(found)==1,found
    O.save(C.OUT/'pending_handoff.json',{'sources':receipt,'prior_status':state,'stopped_owned_waiting_parent_pid':found[0],'time':time.time(),'reason':'Author explicitly requested short local-GPU sharing; no GPU worker stopped'})
    os.kill(found[0],signal.SIGTERM)
    C.status('waiting_for_B151_local_V1',local_unit=UNIT)
    (C.OUT/'incoming').mkdir(exist_ok=True);print('OWN_PENDING_PARENT_HANDED_OFF',flush=True)

def accept(expected):
    assert ROOT==REMOTE;path=C.OUT/'incoming'/('V1.upload.tar.gz');assert O.sha(path)==expected
    target=C.OUT/'incoming'/('V1.ready.tar.gz');assert not target.exists();os.replace(path,target);print('LOCAL_ARCHIVE_READY',flush=True)

def receive():
    path=C.OUT/'incoming/V1.ready.tar.gz'
    if not path.exists():return False
    stage=C.OUT/'incoming/V1_stage';stage.mkdir(exist_ok=False)
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            rel=Path(member.name);assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[0]==UNIT
            target=stage/rel
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            assert member.isfile() and not member.issym() and not member.islnk();target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src:target.write_bytes(src.read())
    validate(stage/UNIT);execution=O.load(stage/UNIT/'execution_local.json');assert execution['dispatch_sources']==sources() and execution['unit']==UNIT
    assert not (C.OUT/UNIT).exists();os.replace(stage/UNIT,C.OUT/UNIT);O.save(C.OUT/'local_import.json',{'all_pass':True,'archive_sha256':O.sha(path),'execution_sha256':O.sha(C.OUT/UNIT/'execution_local.json'),'time':time.time()});return True

def server():
    import concurrent.futures
    assert ROOT==REMOTE;C.pins();receipt=C.sources();dispatch=sources()
    O.save(C.OUT/'started.json',{'sources':receipt,'dispatch_sources':dispatch,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')},'local_unit':UNIT})
    while not (C.P.OUT/'complete.json').exists():parent_failed();time.sleep(10)
    assert O.load(C.P.OUT/'complete.json')['all_pass'];parent_failed();C.status('server_fits_local_V1',workers=2)
    def child(unit):
        folder=C.OUT/'logs';folder.mkdir(exist_ok=True)
        with (folder/(unit+'.log')).open('wb') as log:r=subprocess.run([sys.executable,str(C.HERE/'run152.py'),'--unit',unit],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=8*3600)
        if r.returncode:raise RuntimeError('B152 server worker failed '+unit)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        units=C.UNITS[1:]
        for i in range(0,len(units),2):
            jobs=[pool.submit(child,u) for u in units[i:i+2]]
            for job in jobs:job.result()
    C.status('waiting_for_local_V1')
    while not (C.OUT/UNIT).exists():
        parent_failed()
        if receive():break
        time.sleep(10)
    validate(C.OUT/UNIT);assert C.sources()==receipt and sources()==dispatch
    R.evaluate();report=O.load(C.OUT/'report.json');report['execution_dispatch']={'sources':dispatch,'local_unit':UNIT,'local_execution':O.load(C.OUT/UNIT/'execution_local.json'),'local_import':O.load(C.OUT/'local_import.json'),'server_units':list(C.UNITS[1:]),'device_change_is_not_bitwise_equivalence':True};O.save(C.OUT/'report.json',report)
    C.status('independent_verification');subprocess.run([sys.executable,str(C.HERE/'verify152.py')],cwd=ROOT,check=True,timeout=8*3600);C.status('verified_complete')

def transport(config,kind,*args):
    mode='-P' if kind=='scp' else '-p'
    return [kind,'-F','NUL','-i',config['key'],mode,str(config['port']),'-o','BatchMode=yes','-o','ConnectTimeout=15',*args]

def upload(config):
    validate(C.OUT/UNIT);archive=C.OUT/'V1_local.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:tar.add(C.OUT/UNIT,arcname=UNIT)
    destination=config['destination'];subprocess.run(transport(config,'scp',str(archive),destination+':'+str(REMOTE/'data/.b152/incoming/V1.upload.tar.gz')),check=True,timeout=600)
    command=' '.join((str(BASE/'venv/bin/python'),str(REMOTE/'ces_prediction/experiments/b152_dispatch/dispatch152.py'),'--accept',O.sha(archive)))
    # accept() needs source/module paths but not scientific commit pins.
    subprocess.run(transport(config,'ssh',destination,command),check=True,timeout=60)
    O.save(C.OUT/'uploaded.json',{'all_pass':True,'archive_sha256':O.sha(archive),'time':time.time()});print('LOCAL_V1_UPLOADED',flush=True)

def local(config,upload_only=False):
    assert os.name=='nt' and ROOT!=REMOTE;C.pins();dispatch=sources()
    if upload_only:upload(config);return
    assert C.torch.cuda.is_available();C.OUT.mkdir(exist_ok=False);receipt=C.sources()
    expected=O.load(Path(config['expected_raw_receipt']))['Mirnov_files']
    for item in expected.values():assert O.sha(ROOT/item['path'])==item['sha256'],'Raw source mismatch'
    O.save(C.OUT/'started.json',{'sources':receipt,'dispatch_sources':dispatch,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}})
    def timeout():
        C.status('failed',UNIT,error='Prospective local 90-minute job cap reached; no automatic changed-code retry');os._exit(124)
    timer=threading.Timer(90*60,timeout);timer.daemon=True;timer.start()
    try:R.fit(UNIT)
    finally:timer.cancel()
    validate(C.OUT/UNIT);O.save(C.OUT/UNIT/'execution_local.json',{'unit':UNIT,'dispatch_sources':dispatch,'fit_implementation':'unchanged run152.fit from dc73309','platform':platform.system(),'python':platform.python_version(),'torch':C.torch.__version__,'CUDA_build':C.torch.version.cuda,'device':C.torch.cuda.get_device_name(0),'actual_CES_inputs':0,'parent_checkpoint':O.load(C.OUT/UNIT/'input.json')['backbone'],'time':time.time(),'scope':'One short frozen-backbone feature/head job; no local backbone/end-to-end training'})
    upload(config)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export-parent',action='store_true');p.add_argument('--handoff',action='store_true');p.add_argument('--server',action='store_true');p.add_argument('--accept');p.add_argument('--local-config');p.add_argument('--upload-only',action='store_true');args=p.parse_args()
    try:
        if args.export_parent:export_parent()
        elif args.handoff:handoff()
        elif args.accept:accept(args.accept)
        elif args.server:server()
        elif args.local_config:local(O.load(args.local_config),args.upload_only)
        else:p.error('Select a dispatch operation')
    except BaseException as e:
        if args.server or args.local_config:
            C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',error=str(e))
        raise
