"""Resume unstarted B136 after preflight repair; retain B135 and failed receipts."""
from pathlib import Path
import argparse
import functools
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
import fcntl

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_exclusive'))
import suite as X
C=X.C;G=X.G;O=X.O
BASE_SOURCES=X.sources


def sources():
    result=BASE_SOURCES()
    for p in [*HERE.glob('*.py'),*[HERE.parent/n for n in ('PREREGISTRATION_B135_ADDENDUM14.md','PREREGISTRATION_B136_ADDENDUM8.md','PREREGISTRATION_B137_ADDENDUM8.md')]]:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def prepared_cache():
    import data116
    base=data116.load_prepared.__wrapped__
    @functools.lru_cache(maxsize=4)
    def cached(unit,identity):return base(unit)
    def load(unit):
        item=O.load(ROOT/'data/.b105/provenance.json')['prepared'][unit];p=ROOT/item['path']
        st=p.stat();return cached(unit,(str(p),st.st_size,st.st_mtime_ns,item['sha256'],item['manifest_hash'],item['stats_hash']))
    data116.load_prepared=load


def configure():
    X.attach();C.QUEUE=ROOT/'data/.elice_cached';C.QUEUE.mkdir(exist_ok=True);C.sources=sources
    code=inspect.getsource(C.prepare_runtime)
    assert code.count('workflow/cloud1')==1
    code=code.replace('workflow/cloud1','workflow/cache1')
    exec(compile(code,'<fresh cached controller attempt>','exec'),vars(C))
    command=X.command
    C.local_command=lambda code,capture=False:command(code.replace('/elice_exclusive/native_entry.py','/elice_cache/entry.py').replace('/elice_gpu/remote.py','/elice_cache/entry.py'),capture)
    prepared_cache()


def preserve_failed():
    root=ROOT/'data/.b136';archive=root/'failed_exclusive1'
    assert not archive.exists(),'Failure inventory already preserved'
    files=list((root/'fits').rglob('*'))
    assert not any(p.is_file() for p in files),'Unexpected scientific fit artifact; do not restart'
    assert O.load(ROOT/'data/.b135/publication.json')['complete']
    archive.mkdir()
    for rel in ('started.json','progress.json','fits','workflow/status.json','workflow/heartbeat.json'):
        p=root/rel
        if p.exists():
            target=archive/rel;target.parent.mkdir(parents=True,exist_ok=True);p.rename(target)
    O.save(archive/'recovery_proof.json',{'no_B136_scientific_update_or_checkpoint':True,'cause':'Discarded engineering qualifier looked for unsaved ZERO.pt','B135_untouched':True,'updated':time.time()})


def queue():
    assert not (C.QUEUE/'started.json').exists()
    O.save(C.QUEUE/'started.json',{'sequence':['B136','B137'],'B135':'already independently audited; never rerun','started':time.time()})
    for batch in ('B136','B137'):
        with (C.QUEUE/(batch+'.stdout.log')).open('xb') as out,(C.QUEUE/(batch+'.stderr.log')).open('xb') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__)),'--batch',batch],cwd=ROOT,stdout=out,stderr=err)
            while p.poll() is None:C.status('running',batch=batch,child_pid=p.pid);time.sleep(5)
            O.save(C.QUEUE/(batch+'.exit.json'),{'returncode':p.returncode,'ended':time.time()})
            assert p.returncode==0,'Failed scientific stage; following jobs not started'
            assert O.load(ROOT/'data'/('.'+batch.lower())/'publication.json')['complete']
    C.status('verified_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',choices=('B136','B137'));p.add_argument('--preserve-failed',action='store_true');a=p.parse_args()
    configure()
    if a.preserve_failed:preserve_failed();raise SystemExit(0)
    lock=(C.QUEUE/('lock_'+(a.batch or 'suite'))).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from threadpoolctl import threadpool_limits
    try:
        with threadpool_limits(limits=1):
            if a.batch:
                C.prepare_runtime(a.batch);C.followup()
                pub=ROOT/'data'/('.'+a.batch.lower())/'publication.json';v=O.load(pub);v['scope']='Audited cached exclusive-server artifact; GitHub sync deferred';O.save(pub,v)
            else:queue()
    except BaseException as exc:
        import traceback
        C.status('failed',batch=a.batch,error=str(exc),traceback=traceback.format_exc());raise
