"""Resume source-qualified normal evaluation after restoring missing inputs."""
from pathlib import Path
import importlib.util,subprocess,json,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('frozen_normal145',HERE.parent/'b145_normal/run.py');R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
BASE=R.sources


def sources():
    result=BASE()
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B145_ADDENDUM1.md'):
        rel=p.relative_to(ROOT).as_posix();head=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert head.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');result[rel]=R.O.sha(p)
    return result


if __name__=='__main__':
    assert not (R.OUT/'started.json').exists(),'An evaluation already started; do not retry'
    manifest=R.O.load(ROOT.parent/'b145_reference_inputs_manifest.json')
    for rel,h in manifest.items():assert R.O.sha(ROOT/rel)==h
    old=R.OUT/'status.json'
    if old.exists():shutil.copy2(old,R.OUT/'missing_reference_failure.json')
    R.O.save(R.OUT/'input_recovery.json',{'input_hashes':manifest,'scientific_replay_previously_started':False})
    R.sources=sources
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):R.main()
    except BaseException as e:
        import traceback
        R.status('failed',error=str(e),traceback=traceback.format_exc());raise
