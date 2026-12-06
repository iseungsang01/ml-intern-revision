"""Manual zero-work recovery: restore source provenance without changing science."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'ces_prediction/experiments/b124_stable_observer'))
import common124 as C
import queue124 as Q
ORIGINAL=C.OUT/'workflow'
RECOVERY=C.OUT/'source_normalization'

def main():
    RECOVERY.mkdir(parents=True,exist_ok=True)
    assert not (ORIGINAL/'started.json').exists()
    assert not (C.OUT/'qualification.json').exists() and not (C.OUT/'diagnostics.json').exists()
    assert not (C.OUT/'fits').exists(),'Scientific work exists; prefit adapter forbidden'
    failed=C.read(ORIGINAL/'status.json');assert failed['state']=='failed' and 'Uncommitted source' in failed['error']
    assert not (ORIGINAL/'normalized1').exists(),'No automatic adapter retry'
    operational={}
    for p in (Path(__file__),ROOT/'ces_prediction/experiments/PREREGISTRATION_B124_ADDENDUM1.md'):
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert blob==p.read_bytes(),'Uncommitted operational source'
        operational[rel]=hashlib.sha256(blob).hexdigest()
    frozen=C.sources()
    origin=(ORIGINAL/'parent.stdout.log').stat().st_birthtime
    assert origin<=failed['updated'] and origin>=failed['updated']-3600,'Implausible original launch clock'
    archive=RECOVERY/'original_workflow';archive.mkdir(exist_ok=False)
    for p in ORIGINAL.iterdir():
        if p.is_file():shutil.copy2(p,archive/p.name)
    C.save(RECOVERY/'provenance.json',{'operational_sources':operational,'scientific_sources':frozen,
        'original_launch':origin,'recovered':time.time(),'prior_scientific_updates':0,'original_failure':failed})
    Q.W=ORIGINAL/'normalized1'
    original_status=Q.status
    def status(state,**extra):
        original_status(state,**extra)
        C.save(ORIGINAL/'status.json',C.read(Q.W/'status.json'))
    Q.status=status
    # Change only queue main's clock module view. Its first time.time() establishes
    # the original launch; subsequent operational/child checks use actual UTC.
    class Clock:
        def __init__(self):self.first=True
        def time(self):
            if self.first:self.first=False;return origin
            return time.time()
        sleep=staticmethod(time.sleep)
    # Q.main invokes source guards before the first queue-local clock call. No
    # shared global time monkeypatching; child optimization clocks are untouched.
    Q.time=Clock()
    Q.main()
    assert C.sources()==frozen
    C.save(ORIGINAL/'closeout.json',{**C.read(Q.W/'closeout.json'),'operational_recovery':'source_normalization1'})

if __name__=='__main__':
    try:main()
    except BaseException as e:
        Q.W.mkdir(parents=True,exist_ok=True)
        Q.status('failed',error=repr(e),traceback=traceback.format_exc(),no_retry=True)
        try:Q.notify('B124 운영 복구 또는 실행이 멈췄습니다. 기록을 보존했습니다. '+str(e))
        except Exception:pass
        raise
