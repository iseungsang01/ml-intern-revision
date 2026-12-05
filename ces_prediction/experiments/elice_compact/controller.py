"""Attach existing workers; only future jobs get independently qualified blocks."""
from pathlib import Path
import os,sys,inspect,importlib.util,subprocess,time,fcntl,argparse,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];QUEUE=ROOT/'data/.elice_compact'
spec=importlib.util.spec_from_file_location('prior_throughput',HERE.parent/'elice_throughput/controller.py');T=importlib.util.module_from_spec(spec);spec.loader.exec_module(T)
# Import the runtime for pure source-map construction, without its __main__ hooks.
spec=importlib.util.spec_from_file_location('compact_runtime',HERE/'entry.py');A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)


def install():
    base=T.B.configure
    # Capture the original function before installing the wrapper.
    def setup():
        base();command=T.C.local_command
        T.C.local_command=lambda code,capture=False:command(code.replace('/elice_gpu/remote.py','/elice_compact/entry.py').replace('/elice_cache/entry.py','/elice_compact/entry.py'),capture)
    T.B.configure=setup
    old_report=T.report_sources
    T.report_sources=lambda:{**old_report(),**A.execution_sources()}
    old_fit=T.fit
    def fit(ctx,unit,family,initial,offset):
        if T.ABORT.is_set():raise RuntimeError('Peer failed; queued job not started')
        try:
            for attempt in ('cache1','throughput1'):
                p=T.O.OUT/'workflow'/attempt/'elice_jobs'/(unit+'_'+family)/'dispatch.json'
                if p.exists():return T.existing(ctx,unit,family,initial,T.O.load(p))
            return old_fit(ctx,unit,family,initial,offset)
        except BaseException:
            T.ABORT.set();raise
    T.fit=fit
    code=inspect.getsource(T.run_batch);assert code.count("O.WORK/'throughput1'")==1
    code=code.replace("O.WORK/'throughput1'","O.WORK/'compact1'")
    exec(compile(code,'<same two-slot controller with future qualified block workers>','exec'),vars(T))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',choices=('B136','B137'));a=p.parse_args();QUEUE.mkdir(exist_ok=True)
    lock=(QUEUE/('lock_'+(a.batch or 'suite'))).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        proof=T.O.load(ROOT/'data/.elice_block/probe1/result.json')
        assert any(v.get('all_pass') and v.get('use_packed') for v in proof['families'].values()),'No qualified block family'
        install()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if a.batch:T.run_batch(a.batch)
            else:
                for batch in ('B136','B137'):
                    with (QUEUE/(batch+'.stdout.log')).open('xb') as out,(QUEUE/(batch+'.stderr.log')).open('xb') as err:
                        child=subprocess.Popen([sys.executable,str(Path(__file__)),'--batch',batch],cwd=ROOT,stdout=out,stderr=err)
                        assert child.wait()==0,'Failed stage; following stage not started'
                T.status('verified_complete')
    except BaseException as exc:
        import traceback
        value={'error':str(exc),'traceback':traceback.format_exc(),'updated':time.time()}
        T.O.save(QUEUE/'failure.json',value);T.status('failed',**value);raise
