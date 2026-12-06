"""Resume pre-inference B144 with stdlib-first imports; no scientific changes."""
from pathlib import Path
import sys,os,queue,subprocess,hashlib,json,time,traceback,importlib.util,fcntl
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=ROOT.parent;OUT=ROOT/'data/.b144';WORK=OUT/'workflow/import1'
assert hasattr(queue,'Queue') and 'b144_epicl' not in str(queue.__file__)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));os.replace(tmp,p)
def status(state,**kw):
    x={'state':state,'updated':time.time(),'pid':os.getpid(),'attempt':'import1',**kw};save(WORK/'status.json',x);save(OUT/'queue.json',x)


def sources():
    result={}
    for p in [Path(__file__),HERE.parent/'PREREGISTRATION_B144_ADDENDUM1.md']:
        rel=p.relative_to(ROOT).as_posix();head=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert p.read_bytes().replace(b'\r\n',b'\n')==head.replace(b'\r\n',b'\n');result[rel]=sha(p)
    return result


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def child(stage,args):
    # stdlib queue is already cached before original verify inserts its own directory.
    E=module('export',HERE.parent/'b144_epicl/export.py');original=E.sources
    def extended():return {**original(),**sources()}
    E.sources=extended;E.E.sources=extended
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(E.O.PINS);E.O.torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if stage=='export':E.E.main()
        elif stage=='worker':
            assert len(args)==2;W=module('epicl_worker_repaired_import',HERE.parent/'b144_epicl/worker.py');W.W.main(*args)
        elif stage=='verify':
            V=module('epicl_verify_repaired_import',HERE.parent/'b144_epicl/verify.py');V.V.main()
        else:raise ValueError(stage)


def run(stage,args=(),python=None,timeout=1200):
    assert not (OUT/'STOP').exists(),'Author STOP';key=stage+('_'+args[0] if stage=='worker' else '')
    command=[str(python or Path(sys.executable)),'-P',str(Path(__file__)),stage,*map(str,args)]
    with (WORK/(key+'.stdout.log')).open('xb') as out,(WORK/(key+'.stderr.log')).open('xb') as err:
        p=subprocess.Popen(command,cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err)
        save(WORK/(key+'_child.json'),{'pid':p.pid,'command':command,'started':time.time(),'sources':sources()})
        try:code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:p.kill();p.wait();raise RuntimeError('Owned child exceeded original cap: '+stage)
        save(WORK/(key+'_exit.json'),{'returncode':code,'ended':time.time()});assert code==0,key+' failed; preserved stderr'


def main():
    assert os.name=='posix' and ROOT==Path('/home/elicer/extra_jobs/kstar_ces/repo')
    WORK.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (WORK/'started.json').exists(),'No blind runtime retry'
    failure=load(OUT/'queue.json');assert failure['state']=='failed' and 'export.py' in failure['error']
    assert not (OUT/'started.json').exists() and not (OUT/'export.json').exists() and not list(OUT.glob('V*/inference_started.json'))
    assert 'cannot import name' in (OUT/'export.stderr.log').read_text() and 'Queue' in (OUT/'export.stderr.log').read_text()
    prior={str(p.relative_to(ROOT)):sha(p) for p in OUT.rglob('*') if p.is_file() and WORK not in p.parents and p.name!='queue.lock'}
    save(WORK/'original_failure.json',failure);receipt=sources()
    env=load(OUT/'environment.json');vendor=BASE/'epicl_vendor'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=vendor,text=True).strip()==env['upstream_commit']
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=vendor,text=True).strip()
    weights=BASE/'epicl_hf/hub/models--PotoSacho--epicl/snapshots'/env['weights_revision']
    for rel,h in env['weights_sha256'].items():assert sha(weights/rel)==h
    py=BASE/'epicl_venv/bin/python';assert py.is_file()
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HOME=str(BASE/'epicl_hf'))
    save(WORK/'started.json',{'started':time.time(),'pid':os.getpid(),'original_files_sha256':prior,'sources':receipt,'queue_stdlib':str(queue.__file__)})
    status('exporting_real_data');run('export')
    for unit in ('V1_r2_k0','V2_s1_k0','V3_q3','V4a'):
        status('EpICL_inference',unit=unit);run('worker',(unit,str(weights)),python=py,timeout=7200)
    status('independent_audit');run('verify')
    subprocess.run([sys.executable,str(ROOT/'ces_prediction/check_records.py')],cwd=ROOT,check=True)
    assert sources()==receipt
    paths=['docs/paper/b144_epicl.json','docs/paper/b144_epicl.md','docs/paper/b144_checks.json']
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Persist EpICL comparison after pre-inference import isolation'],cwd=ROOT,check=True)
    save(OUT/'publication.json',{'complete':True,'scope':'Private audited artifact commit; GitHub sync deferred','attempt':'import1'});status('verified_complete')


if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1] in ('export','worker','verify');child(sys.argv[1],sys.argv[2:])
    else:
        try:main()
        except BaseException as exc:status('failed',error=str(exc),traceback=traceback.format_exc(),remaining_designs='NOT RUN; partial preserved');raise
