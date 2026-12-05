"""Exclusive server budget and two independent native families per unit."""
from pathlib import Path
import builtins
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import inspect
import os
import shlex
import subprocess
import sys
import threading
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_full'))
import cloud as C
G=C.G;O=C.O
ORIGINAL_SOURCES=C.sources
ORIGINAL_COMPILE=builtins.compile
LOCK=threading.RLock()
ORIGINAL_PROGRESS=O.progress


def sources():
    result=ORIGINAL_SOURCES()
    for p in [*HERE.glob('*.py'),*[HERE.parent/n for n in ('PREREGISTRATION_B135_ADDENDUM13.md','PREREGISTRATION_B136_ADDENDUM7.md','PREREGISTRATION_B137_ADDENDUM7.md')]]:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def progress(*args,**kwargs):
    with LOCK:return ORIGINAL_PROGRESS(*args,**kwargs)


def command(code,capture=False):
    if code.startswith('tmux new-session '):
        code=code.replace('/elice_gpu/remote.py','/elice_exclusive/native_entry.py')
    if capture:return subprocess.check_output(['bash','-lc',code],cwd=ROOT,text=True)
    return C.ORIGINAL_RUN(['bash','-lc',code],cwd=ROOT,check=True)


def compile_parallel(code,filename,mode,*args,**kwargs):
    if filename=='<GPU followup driver>':
        original=code
        marker=';models={}'
        assert code.count(marker)==1
        code=code.replace(marker,';models={};pending={};pool=ThreadPoolExecutor(max_workers=2)')
        marker='models[family]=train(ctx,unit,family,template,dev,offset)'
        assert code.count(marker)==1
        code=code.replace(marker,'pending[family]=pool.submit(train,ctx,unit,family,template,dev,offset)')
        marker='        before=len(new);'
        assert code.count(marker)==1
        code=code.replace(marker,"        try:models={f:future.result() for f,future in pending.items()}\n        finally:pool.shutdown(wait=True)\n"+marker)
        O.save(G.WORK/'parallel_driver_derivation.json',{
            'original_sha256':hashlib.sha256(original.encode()).hexdigest(),
            'derived_sha256':hashlib.sha256(code.encode()).hexdigest(),
            'workers':2,'family_order_and_per_model_training_unchanged':True,
            'same_unit_context_retained_until_both_families_finish':True})
    return ORIGINAL_COMPILE(code,filename,mode,*args,**kwargs)


def attach():
    C.QUEUE=ROOT/'data/.elice_exclusive'
    C.QUEUE.mkdir(exist_ok=True)
    C.sources=sources;C.local_command=command;O.progress=progress
    base_followup=C.followup
    def followup():
        sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
        H.ThreadPoolExecutor=ThreadPoolExecutor
        old=builtins.compile;builtins.compile=compile_parallel
        try:return base_followup()
        finally:builtins.compile=old
    C.followup=followup


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--batch',choices=('B135','B136','B137'));p.add_argument('--validate-code',action='store_true');a=p.parse_args()
    attach()
    if a.validate_code:
        # Compile the original main plus fixed GPU driver substitution, without
        # reading observations, launching workers, inference or optimizer steps.
        sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
        code=inspect.getsource(H.main)
        G.WORK=C.QUEUE
        compile_parallel(code,'<GPU followup driver>','exec')
        print('Exclusive paired-family driver derivation PASS; no fit')
        raise SystemExit(0)
    stop=Path('/home/elicer/2026_cvpr/experiments/40_matched_shuffle/STOP');assert stop.exists()
    lock=(C.QUEUE/('lock_'+(a.batch or 'suite'))).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from threadpoolctl import threadpool_limits
    try:
        with threadpool_limits(limits=1):
            if a.batch:
                C.prepare_runtime(a.batch)
                C.b135() if a.batch=='B135' else C.followup()
                pub=ROOT/'data'/('.'+a.batch.lower())/'publication.json';v=O.load(pub)
                v['scope']='Audited exclusive-server artifact commit; GitHub sync deferred';O.save(pub,v)
            else:
                # cloud.run_queue launches Path(cloud.__file__) for child stages.
                # Only that dispatch target changes; its sequence/audit gates do not.
                C.__file__=str(Path(__file__))
                C.run_queue()
    except BaseException as exc:
        import traceback
        C.status('failed',batch=a.batch,error=str(exc),traceback=traceback.format_exc());raise
