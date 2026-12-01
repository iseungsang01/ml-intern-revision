"""Hidden CPU supervisor. Never restarts scientific children after failure."""
import os,sys,subprocess,time,json,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
for k in list(os.environ):
    if k.startswith('CES_'):del os.environ[k]
import common133 as C
os.environ.update(C.PINS);os.environ['CUDA_VISIBLE_DEVICES']='-1'

def main():
    C.OUT.mkdir(exist_ok=True);folder=C.OUT/'workflow';folder.mkdir(exist_ok=True)
    assert not (folder/'started.json').exists(),'Inspect existing queue; no blind retry'
    records=('PROJECT_KNOWLEDGE.md','PAPER_DESIGN.md','THESIS_RESULTS.md','HANDOVER.md','ces_prediction/check_records.py')
    C.save(folder/'started.json',{'pid':os.getpid(),'started':time.time(),'sources':C.sources(),'env':C.PINS,
        'publication_bases':{rel:C.sha(C.ROOT/rel) for rel in records}})
    try:
        for name in ('qualify133.py','run133.py','report133.py','audit133.py','publish133.py'):
            C.save(folder/'status.json',{'phase':name,'state':'running','pid':os.getpid(),'updated':time.time()})
            with (folder/(name+'.stdout.log')).open('xb') as out,(folder/(name+'.stderr.log')).open('xb') as err:
                child=subprocess.Popen([sys.executable,str(HERE/name)],cwd=C.ROOT,env=os.environ.copy(),stdout=out,stderr=err,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                C.save(folder/'child.json',{'stage':name,'pid':child.pid,'started':time.time()})
                while child.poll() is None:
                    C.save(folder/'heartbeat.json',{'updated':time.time(),'parent_pid':os.getpid(),'child_pid':child.pid,'phase':name})
                    time.sleep(5)
                C.save(folder/(name+'.exit.json'),{'returncode':child.returncode,'ended':time.time()})
                if child.returncode:raise RuntimeError(name+' failed; see preserved stderr')
        C.save(folder/'status.json',{'state':'verified_complete','updated':time.time(),'pid':os.getpid()})
    except BaseException as exc:
        C.save(folder/'status.json',{'state':'failed','error':str(exc),'traceback':traceback.format_exc(),'updated':time.time(),'pid':os.getpid()})
        raise
if __name__=='__main__':main()
