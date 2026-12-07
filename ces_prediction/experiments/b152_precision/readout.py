"""A3: float64 centered ensemble moments; no fitting or relaxed checks."""
import os,sys,subprocess,shutil,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b152_uncertainty'))
import common152 as C
import run152 as R
import verify152 as V
O=C.O;np=C.np
original=R.predict_heads

def centered(unit,feature,base,info,numpy=False):
    values=original(unit,feature,base,info,numpy=numpy)
    means=np.column_stack([values['joint_'+str(i)+'_raw'][0] for i in range(5)]).astype(np.float64)
    variances=np.column_stack([values['joint_'+str(i)+'_raw'][1] for i in range(5)]).astype(np.float64)
    mean=means.mean(1);variance=np.maximum((variances+(means-mean[:,None])**2).mean(1),1e-12)
    values['ensemble_raw']=(mean,variance);return values

def main():
    assert ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo';C.pins();sources={}
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B152_A3_PRECISION.md'):
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B152_PRECISION_COMMIT']+':'+rel],cwd=ROOT);assert raw==p.read_bytes();sources[rel]=O.sha(p)
    assert O.load(C.OUT/'status.json')['phase']=='failed' and not (C.OUT/'complete.json').exists()
    archive=C.OUT/'precision_failure_A2';archive.mkdir(exist_ok=False)
    old_report=O.load(C.OUT/'report.json');old_sha=O.sha(C.OUT/'report.json');fits={u:O.sha(C.OUT/u/'fits_complete.json') for u in C.UNITS}
    for name in ('report.json','status.json'):
        shutil.copy2(C.OUT/name,archive/name)
    for u in C.UNITS:
        folder=archive/u;folder.mkdir()
        for name in ('VAL_distributions.npz','VAL_support.npz','VAL_mean_comparison.npz','calibrated.json'):shutil.copy2(C.OUT/u/name,folder/name)
    failure_log=ROOT.parent/'distributed_152.log'
    if failure_log.exists():shutil.copy2(failure_log,archive/'verification_failure.log')
    R.predict_heads=centered;C.status('precision_readout');R.evaluate();report=O.load(C.OUT/'report.json')
    report['distributed_execution']=old_report['distributed_execution'];report['numerical_readout']={'sources':sources,'prior_failed_report_sha256':old_sha,'change':'Centered float64 ensemble moments; fitted heads, individual distributions and original audit tolerances unchanged'}
    for u in C.UNITS:
        assert O.sha(C.OUT/u/'fits_complete.json')==fits[u]
        before=dict(np.load(archive/u/'VAL_distributions.npz'));after=dict(np.load(C.OUT/u/'VAL_distributions.npz'));assert np.array_equal(before['names'],after['names'])
        for j,name in enumerate(before['names']):
            if str(name).startswith('ensemble_'):continue
            assert np.array_equal(before['mean'][:,j],after['mean'][:,j]) and np.array_equal(before['var'][:,j],after['var'][:,j])
    O.save(C.OUT/'report.json',report);C.status('independent_verification');V.main();C.status('verified_complete')
    # The dependent server process exited at its predecessor gate, before fits.
    dependent=ROOT/'data/.b153';assert O.load(dependent/'status.json')['phase']=='failed'
    assert not any((dependent/u).exists() for u in C.UNITS[2:]);O.save(dependent/'predecessor_failure_A2.json',O.load(dependent/'status.json'))
    subprocess.run(['tmux','new-session','-d','-s','kstar-distributed-153-resumed','bash '+str(ROOT.parent/'launch_distributed_153.sh')],check=True)
    print('B152_PRECISION_AUDITED_AND_DEPENDENT_RESUMED',flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
