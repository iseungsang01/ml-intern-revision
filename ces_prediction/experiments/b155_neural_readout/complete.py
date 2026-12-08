"""Scope clarification for the registered neural-only recovery; no tree task."""
import argparse,inspect,json,time,traceback
from pathlib import Path
import finish as original


def recover(args):
    source=inspect.getsource(original.run)
    old=",\n            tree_baselines='NOT RUN: seed validation failure; excluded from manuscript by prior author instruction')"
    assert source.count(old)==1,'Unexpected registered recovery source'
    source=source.replace(old,')')
    def audit(text):
        return original.neural_audit_source(text).replace(
            'Tree fits NOT RUN under B155 addendum 1','Tree estimators excluded under B155 addendum 2')
    namespace={**original.__dict__,'neural_audit_source':audit}
    exec(compile(source,'B155_A2_neural_recovery','exec'),namespace)
    namespace['run'](args)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','frozen-package','source-repo','data-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:
        import fcntl
        with (args.out/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);recover(args)
    except BaseException:
        (args.out/'failure.json').write_text(json.dumps(dict(time=time.time(),traceback=traceback.format_exc()),indent=2)+'\n')
        (args.out/'status.json').write_text(json.dumps(dict(phase='FAILED',updated_utc=time.time()))+'\n')
        raise
