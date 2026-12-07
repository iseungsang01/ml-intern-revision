"""A4 server queue; preserve existing workers and original numerical code."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'data/.b153'
A4 = OUT/'a4'
UNITS = ('V1_r2_k0', 'V2_s1_k0', 'V3_q3', 'V4a')


def load(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def save(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d, indent=2)+'\n', encoding='utf8')
    os.replace(tmp, p)


def main(parent_pid, commit, check=False):
    assert ROOT.as_posix() == '/home/elicer/extra_jobs/kstar_ces/repo'
    proc = Path('/proc')/str(parent_pid)
    argv = [x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
    assert len(argv) == 4 and argv[1].endswith('/compute_dispatch/dispatch.py') and argv[2:] == ['--server', '153'], argv
    environ = dict(x.split(b'=', 1) for x in (proc/'environ').read_bytes().split(b'\0') if x)
    for key, value in environ.items():
        name = key.decode()
        if name.startswith('CES_') or (name.startswith('KSTAR_') and name.endswith('_COMMIT')):
            os.environ[name] = value.decode()
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, str(ROOT/'ces_prediction/experiments/compute_dispatch'))
    import dispatch as D
    C, R = D.modules(153)
    C.pins()
    numerical = C.sources()
    assert numerical == load(OUT/'started.json')['sources']
    receipt = {}
    for rel in ('ces_prediction/experiments/b153_elice_migration/dispatch.py',
                'ces_prediction/experiments/PREREGISTRATION_B153_A4_ELICE.md'):
        raw = subprocess.check_output(['git', 'show', commit+':'+rel], cwd=ROOT)
        assert raw.replace(b'\r\n', b'\n') == (ROOT/rel).read_bytes().replace(b'\r\n', b'\n')
        receipt[rel] = hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
    assert not any((OUT/u).exists() for u in UNITS[:2]), 'Migrated destination already exists'
    assert load(ROOT/'data/.b152/complete.json')['all_pass']
    if check:
        print('A4 PREFLIGHT PASSED: original source and destinations verified', flush=True)
        return
    assert not (A4/'started.json').exists(), 'A4 already launched'
    save(A4/'started.json', {'time': time.time(), 'sources': receipt, 'source_commit': commit,
                            'original_dispatcher_pid': parent_pid, 'original_argv': argv,
                            'original_numerical_sources': numerical,
                            'local_units_interrupted_without_completed_epoch': list(UNITS[:2])})
    while not all((OUT/u/'fits_complete.json').exists() for u in UNITS[2:]):
        D.fail_parent(153)
        assert proc.exists(), 'Original dispatcher exited before handoff'
        save(A4/'status.json', {'phase': 'queued_behind_existing_V3_V4', 'updated': time.time(),
                              'queued_units': list(UNITS[:2])})
        time.sleep(15)
    for u in UNITS[2:]:
        D.validate(153, u)
    # Existing dispatcher must have collected its worker exits and be waiting.
    deadline = time.monotonic()+120
    while load(OUT/'status.json')['phase'] != 'waiting_for_local_fits':
        assert time.monotonic() < deadline, 'Dispatcher did not reach waiting handoff'
        time.sleep(2)
    now = [x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
    assert now == argv
    children = (proc/'task'/str(parent_pid)/'children').read_text().strip()
    assert not children, 'Original dispatcher still has active child workers'
    save(A4/'handoff.json', {'original_status': load(OUT/'status.json'),
                            'original_dispatcher_pid': parent_pid, 'time': time.time()})
    os.kill(parent_pid, signal.SIGTERM)

    def fit(unit):
        assert not (OUT/unit).exists()
        with (A4/(unit+'.log')).open('wb') as log:
            result = subprocess.run([sys.executable, str(C.HERE/'run153.py'), '--unit', unit],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=36*3600)
        assert result.returncode == 0, 'Migrated worker failed '+unit
        D.validate(153, unit)
        execution = {'venue': 'Elice', 'device': C.torch.cuda.get_device_name(0),
                     'torch': C.torch.__version__, 'migration_sources': receipt,
                     'restart_from_registered_parent': True, 'time': time.time()}
        save(OUT/unit/'execution_a4.json', execution)
        return execution

    save(A4/'status.json', {'phase': 'training_V1_V2_on_Elice', 'updated': time.time()})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(UNITS[:2], pool.map(fit, UNITS[:2])))
    for u in UNITS:
        D.validate(153, u)
    assert C.sources() == numerical
    C.status('outer_evaluation_A4')
    R.evaluate()
    report = load(OUT/'report.json')
    report['distributed_execution'] = {
        'server_units': list(UNITS), 'local_units': [], 'migration_sources': receipt,
        'migrated_execution': results, 'preserved_original_server_units': list(UNITS[2:]),
        'superseded_A2_placement': {'local_units': list(UNITS[:2]), 'server_units': list(UNITS[2:])},
        'floating_point_device_variation': True}
    save(OUT/'report.json', report)
    C.status('independent_verification_A4')
    subprocess.run([sys.executable, str(C.HERE/'verify153.py')], cwd=ROOT, check=True, timeout=8*3600)
    save(A4/'status.json', {'phase': 'verified_complete', 'updated': time.time()})
    C.status('verified_complete')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent-pid', type=int, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    try:
        main(args.parent_pid, args.commit, args.check)
    except Exception as exc:
        if not args.check:
            save(A4/'failure.json', {'error_type': type(exc).__name__, 'error': str(exc), 'time': time.time()})
        raise
