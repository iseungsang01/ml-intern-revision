"""Narrow, prospective params schema alias; original scientific sources unchanged."""
import os,sys,subprocess,time,traceback,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];ORIGINAL=HERE.parent/'b133_recursive'
sys.path.insert(0,str(ORIGINAL))
import common133 as C
WORK=C.OUT/'workflow/schema1'
BASE_LOAD=C.load;BASE_SOURCES=C.sources

def load(path):
    path=Path(path)
    if path.resolve()==(C.OUT/'workflow/started.json').resolve() and (WORK/'started.json').exists():return BASE_LOAD(WORK/'started.json')
    value=BASE_LOAD(path)
    if path.name=='params.json' and path.parent.name in ('U0_lstm_s1701','U0_anchor_lstm_s1701'):
        base=path.parent.parent.parent;done=BASE_LOAD(base/'fit_complete.json');rel=path.relative_to(base).as_posix()
        assert done['all_pass'] and done['converged'];assert C.sha(path)==done['files'][rel]
        digest=value['files']['best.npz'];assert digest==done['files'][path.with_name('best.npz').relative_to(base).as_posix()]
        assert C.sha(path.with_name('best.npz'))==digest
        assert 'best_sha256' not in value;value={**value,'best_sha256':digest}
    return value

def sources():
    result=BASE_SOURCES()
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B133_ADDENDUM1.md'):
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert p.read_bytes().replace(b'\r\n',b'\n')==blob.replace(b'\r\n',b'\n')
        result[rel]=C.sha(p)
    return result

C.load=load;C.sources=sources

def queue():
    assert BASE_LOAD(C.OUT/'workflow/status.json')['state']=='failed'
    assert not (C.OUT/'started.json').exists() and not (C.OUT/'qualification.json').exists()
    assert not list(C.OUT.glob('V*/*.npz'))
    WORK.mkdir(parents=True);assert not (WORK/'started.json').exists()
    C.save(WORK/'initial_failure.json',BASE_LOAD(C.OUT/'workflow/status.json'))
    records=('PROJECT_KNOWLEDGE.md','PAPER_DESIGN.md','THESIS_RESULTS.md','HANDOVER.md','ces_prediction/check_records.py')
    C.save(WORK/'started.json',{'pid':os.getpid(),'started':time.time(),'sources':sources(),'env':C.PINS,
        'publication_bases':{rel:C.sha(ROOT/rel) for rel in records},'prior_attempt':'data/.b133/workflow','schema_alias_only':True})
    try:
        for name in ('qualify133.py','run133.py','report133.py','audit133.py','publish133.py'):
            state={'phase':name,'state':'running','pid':os.getpid(),'updated':time.time(),'attempt':'schema1'}
            C.save(WORK/'status.json',state);C.save(C.OUT/'workflow/status.json',state)
            with (WORK/(name+'.stdout.log')).open('xb') as out,(WORK/(name+'.stderr.log')).open('xb') as err:
                child=subprocess.Popen([sys.executable,str(Path(__file__)),name],cwd=ROOT,env=os.environ.copy(),stdout=out,stderr=err,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                C.save(WORK/'child.json',{'phase':name,'pid':child.pid,'started':time.time()})
                while child.poll() is None:
                    beat={'updated':time.time(),'parent_pid':os.getpid(),'child_pid':child.pid,'phase':name,'attempt':'schema1'}
                    C.save(WORK/'heartbeat.json',beat);C.save(C.OUT/'workflow/heartbeat.json',beat);time.sleep(5)
                C.save(WORK/(name+'.exit.json'),{'returncode':child.returncode,'ended':time.time()})
                if child.returncode:raise RuntimeError(name+' failed; original artifacts preserved')
        state={'state':'verified_complete','updated':time.time(),'attempt':'schema1'}
        C.save(WORK/'status.json',state);C.save(C.OUT/'workflow/status.json',state)
    except BaseException as exc:
        state={'state':'failed','error':str(exc),'traceback':traceback.format_exc(),'updated':time.time(),'attempt':'schema1'}
        C.save(WORK/'status.json',state);C.save(C.OUT/'workflow/status.json',state);raise

if __name__=='__main__':
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(C.PINS);os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if len(sys.argv)==1:queue()
    else:
        name=sys.argv[1];assert name in ('qualify133.py','run133.py','report133.py','audit133.py','publish133.py')
        runpy.run_path(str(ORIGINAL/name),run_name='__main__')
