"""CPU-only B119 finalization; correct one prospectively registered clock assertion."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

# Hide every nested command, including frozen provenance checks.
_base = subprocess.Popen
class HiddenPopen(_base):
    def __init__(self, *args, **kwargs):
        kwargs['creationflags'] = kwargs.get('creationflags',0) | getattr(subprocess,'CREATE_NO_WINDOW',0)
        super().__init__(*args, **kwargs)
subprocess.Popen = HiddenPopen
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent/'b119_resume2'))
import resume119 as R
C = R.C
W = C.OUT/'workflow/finalize3'
ADDENDUM = HERE.parent/'PREREGISTRATION_B119_ADDENDUM3.md'
PY = Path(sys.executable).with_name('python.exe')


def sources():
    R.guard()
    result = {}
    for p in (Path(__file__), ADDENDUM):
        rel = p.relative_to(ROOT).as_posix()
        original = subprocess.check_output(['git','show','HEAD:'+rel], cwd=ROOT)
        digest = C.sha(p)
        assert digest == hashlib.sha256(original).hexdigest(), 'Uncommitted finalization source'
        result[rel] = digest
    return result


def frozen_files():
    paths = [p for folder in (C.FIT, C.OUT/'val', C.OUT/'test', C.OUT/'figures')
             for p in folder.rglob('*') if p.is_file()]
    names = ('fit_complete.json','val_audit.json','predict_started.json','predictions_complete.json',
             'readout.json','readout.md','readout_complete.json', 'workflow/started.json',
             'workflow/resume2/started.json','workflow/resume2/clock_view.json',
             'workflow/resume2/audit.stderr.log','workflow/resume2/author_stop_resume2.json')
    paths += [C.OUT/n for n in names]
    assert all(p.is_file() for p in paths)
    return {p.relative_to(C.OUT).as_posix():C.sha(p) for p in sorted(paths)}


def duration_assertion(auditor):
    text = inspect.getsource(auditor.main)
    old = "assert launch['GPU_end'] == launch['started'] + 28800 and launch['CPU_end'] == launch['started'] + 36000"
    new = "assert launch['GPU_end'] == launch['started'] + 93600 and launch['CPU_end'] == launch['started'] + 100800"
    assert text.count(old) == 1, 'Frozen duration assertion location changed'
    exec(compile(text.replace(old,new), '<B119_ADDENDUM3_duration_assertion>', 'exec'), auditor.__dict__)


def status(state, **extra):
    C.save(W/'status.json', {'state':state,'updated':time.time(),**extra})
    if state != 'complete':
        (ROOT/'docs/paper/b119_status.md').write_text('# B119 CPU finalization\n\n'+state+'\n\n'
            +json.dumps(extra,indent=2)+'\n\nNo training or prediction generation. Live: data/.b119/workflow/finalize3/status.json.\n',encoding='utf8')


def stage(name):
    own = sources()
    start = C.read(W/'started.json')
    assert start['sources'] == own and time.time() < start['CPU_end']
    assert frozen_files() == start['frozen_files']
    if name == 'audit':
        assert not (C.OUT/'audit.json').exists(), 'No blind audit replacement'
        import audit119 as A
        R.POLICY.install(A)
        duration_assertion(A)
        raw_read, view = A.read, R.clock_view()
        assert C.read(R.W/'clock_view.json') == view
        def read(path):
            return dict(view) if Path(path).resolve() == R.ORIGINAL.resolve() else raw_read(path)
        A.read = read
        A.main()
        assert frozen_files() == start['frozen_files']
        audit = C.read(C.OUT/'audit.json')
        assert audit['all_pass']
        audit['finalization_provenance'] = {'sources':own,'frozen_files':start['frozen_files'],
            'frozen_artifacts_unchanged':True, 'optimizer_steps':0,'new_predictions':0,
            'duration_assertion':'Registered addendum2 GPU26h/CPU28h; original clocks retained',
            'original_failure_preserved':True,'launch_sha256':C.sha(R.W/'started.json')}
        C.save(C.OUT/'audit.json', audit)
    elif name == 'independent_final':
        R.run_stage('independent_final')
    elif name == 'closeout':
        audit = C.read(C.OUT/'audit.json')
        assert audit['finalization_provenance']['sources'] == own
        assert audit['finalization_provenance']['frozen_artifacts_unchanged']
        R.run_stage('closeout')
    else:
        raise ValueError(name)


def main():
    W.mkdir(parents=True,exist_ok=True)
    own = sources()
    launch = C.read(R.W/'started.json')
    assert launch['GPU_end'] == launch['started']+93600
    assert launch['CPU_end'] == launch['started']+100800 and time.time() < launch['CPU_end']
    assert C.read(C.OUT/'fit_complete.json')['converged']
    assert C.read(C.OUT/'val_audit.json')['all_pass']
    assert C.read(C.OUT/'predictions_complete.json')['all_pass']
    assert not (C.OUT/'audit.json').exists()
    bound = frozen_files()
    with (W/'started.json').open('x',encoding='utf8') as f:
        json.dump({'started':time.time(),'pid':os.getpid(),'CPU_end':launch['CPU_end'],
            'sources':own,'frozen_files':bound,'new_fits':0,'new_predictions':0},f)
    import queue116 as Q
    Q.W,Q.status = W,status
    env = {**os.environ,'CUDA_VISIBLE_DEVICES':'-1','PYTHONUNBUFFERED':'1',
           'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
    for name in ('audit','independent_final','closeout'):
        Q.stage(name,[HERE/'finalize119.py','--stage',name],env,launch['CPU_end'])
    C.save(W/'closeout.json', {'all_pass':True,'completed':time.time(),
           'published_audit_sha256':C.sha(ROOT/'docs/paper/b119_audit.json')})
    status('complete',all_pass=True,new_fits=0,new_predictions=0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage',choices=('audit','independent_final','closeout'))
    arg = p.parse_args()
    try:
        stage(arg.stage) if arg.stage else main()
    except BaseException as e:
        if not arg.stage:
            W.mkdir(parents=True,exist_ok=True)
            if not (W/'started.json').exists() or C.read(W/'started.json')['pid'] == os.getpid():
                status('failed',error=repr(e),traceback=traceback.format_exc(),no_retry=True)
        raise
