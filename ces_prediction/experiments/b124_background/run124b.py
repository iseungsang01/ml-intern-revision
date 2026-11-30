"""Second manual zero-work adapter; scientific code and original clocks unchanged."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time as clock_time
import traceback
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'ces_prediction/experiments/b124_stable_observer'))
import common124 as C
import queue124 as Q
ORIGINAL=C.OUT/'workflow'
RECOVERY=C.OUT/'source_normalization2'

def make_clock(origin):
    class Clock:
        def __init__(self):self.first=True
        def time(self):
            if self.first:self.first=False;return origin
            return clock_time.time()
        sleep=staticmethod(clock_time.sleep)
    return Clock()

def main():
    RECOVERY.mkdir(parents=True,exist_ok=True)
    assert not (ORIGINAL/'started.json').exists() and not (ORIGINAL/'normalized1/started.json').exists()
    assert not (C.OUT/'qualification.json').exists() and not (C.OUT/'diagnostics.json').exists()
    assert not (C.OUT/'fits').exists(),'Scientific work exists; zero-work adapter forbidden'
    failed=C.read(ORIGINAL/'status.json');assert failed['state']=='failed' and "has no attribute 'sleep'" in failed['error']
    assert not (ORIGINAL/'normalized2').exists(),'No automatic adapter retry'
    operational={}
    for p in (Path(__file__),ROOT/'ces_prediction/experiments/PREREGISTRATION_B124_ADDENDUM2.md'):
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert blob==p.read_bytes(),'Uncommitted operational source'
        operational[rel]=hashlib.sha256(blob).hexdigest()
    frozen=C.sources();origin=(ORIGINAL/'parent.stdout.log').stat().st_birthtime
    assert origin<=failed['updated'] and origin>=failed['updated']-3600
    archive=RECOVERY/'original_workflow';archive.mkdir(exist_ok=False)
    for p in ORIGINAL.iterdir():
        if p.is_file():shutil.copy2(p,archive/p.name)
    C.save(RECOVERY/'provenance.json',{'operational_sources':operational,'scientific_sources':frozen,
        'original_launch':origin,'recovered':clock_time.time(),'prior_scientific_updates':0,'original_failure':failed})
    Q.W=ORIGINAL/'normalized2';original_status=Q.status
    def status(state,**extra):
        original_status(state,**extra);C.save(ORIGINAL/'status.json',C.read(Q.W/'status.json'))
    Q.status=status;Q.time=make_clock(origin)
    Q.main()
    assert C.sources()==frozen
    C.save(ORIGINAL/'closeout.json',{**C.read(Q.W/'closeout.json'),'operational_recovery':'source_normalization2'})

if __name__=='__main__':
    try:main()
    except BaseException as e:
        Q.W.mkdir(parents=True,exist_ok=True)
        Q.status('failed',error=repr(e),traceback=traceback.format_exc(),no_retry=True)
        try:Q.notify('B124 실행이 멈췄습니다. 기록과 체크포인트는 보존했습니다. '+str(e))
        except Exception:pass
        raise
