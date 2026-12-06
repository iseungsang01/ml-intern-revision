"""Separate guarded operational provenance for frozen B125 continuation."""
from pathlib import Path
import sys,subprocess,hashlib,shutil,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b125_untried'))
import common125 as C
W=C.OUT/'workflow/hybrid_resume1'
UNIT,KIND='V3_q3','observer_discrete'
FIT=C.folder(UNIT,KIND)


def guard():
    scientific=C.sources();assert scientific==C.read(C.OUT/'workflow/started.json')['sources']
    previous=C.read(C.OUT/'workflow/resume1/resume_clock.json')['resume_sources']
    for rel,h in previous.items():assert C.sha(ROOT/rel)==h,'Earlier resume source drift: '+rel
    probe=C.read(ROOT/'docs/paper/b127_cuda_probe.json')
    exit_receipt=C.read(ROOT/'data/.b127/cuda2/process_exit.json')
    assert probe['all_pass'] and exit_receipt['returncode']==0
    assert len(probe['cases'])==3 and all(v['all_numerical_checks'] and v['speedup']>1 for v in probe['cases'].values())
    assert exit_receipt['audit_sha256']==C.sha(ROOT/'data/.b127/cuda2/audit.json')
    assert C.read(ROOT/'data/.b127/cuda2/audit.json')==probe,'Published qualification content mismatch'
    for rel,h in probe['sources'].items():assert C.sha(ROOT/rel)==h,'Qualification source drift: '+rel
    operational={}
    for p in [*sorted(HERE.glob('*.py')),HERE.parent/'PREREGISTRATION_B125_ADDENDUM3.md',ROOT/'docs/paper/b127_cuda_probe.json']:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==C.sha(p),rel
        operational[rel]=C.sha(p)
    return scientific,operational


def hashes(folder):return {p.relative_to(folder).as_posix():C.sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def preflight(archive=False):
    import torch
    import psutil,os
    allowed={os.getpid()}|{p.pid for p in psutil.Process().parents()}
    for proc in psutil.process_iter(['pid','cmdline']):
        try:
            assert proc.info['pid'] in allowed or not any(('/experiments/b125_untried/' in a.replace('\\','/') or '/experiments/b125_resume/' in a.replace('\\','/') or '/experiments/b125_resume2/' in a.replace('\\','/') or '/experiments/b125_hybrid_resume/' in a.replace('\\','/')) and a.endswith('.py') for a in (proc.info['cmdline'] or [])),'Another B125 owner is still running'
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    sources,ops=guard();stop=C.read(C.OUT/'workflow/resume1/author_stop_resume1.json')
    assert stop['state']=='stopped_by_author' and not stop['automatic_resume']
    for rel,v in stop['preserved_checkpoints'].items():assert C.sha(C.OUT/rel)==v['sha256']
    completed={}
    for unit in C.UNITS:
        for kind in C.KINDS:
            folder=C.folder(unit,kind)
            if (folder/'complete.json').exists():
                done=C.read(folder/'complete.json');assert done['all_pass'] and done['sources']==sources
                for name,h in done['files'].items():assert C.sha(folder/name)==h
                completed[folder.relative_to(C.OUT).as_posix()]=hashes(folder)
    assert len(completed)==16
    cp=torch.load(FIT/'latest.pt',map_location='cpu',weights_only=False)
    assert cp['validated'] and cp['next_epoch']==17 and len(cp['history'])==16
    assert C.read(FIT/'history.json')==cp['history'] and cp['sources']==sources
    assert all(k in cp for k in ('model','optimizer','scheduler','rng_cpu','rng_cuda','rng_numpy','rng_python','significant_best','last_significant_epoch','low_lr_streak'))
    q=C.read(C.OUT/'qualification.json');assert q['all_pass'] and q['sources']==sources
    start_log=C.OUT/'workflow/resume1/V3_q3_observer_discrete.stdout.log'
    charged=stop['stopped']-start_log.stat().st_birthtime
    assert cp['history'][-1]['elapsed_seconds']<=charged<7200
    report={'all_pass':True,'scientific_sources':sources,'resume_sources':ops,'completed_fits':completed,
        'partial_files':hashes(FIT),'pause_sha256':C.sha(C.OUT/'workflow/resume1/author_stop_resume1.json'),
        'qualification_sha256':C.sha(C.OUT/'qualification.json'),'prior_active_seconds':charged,'next_epoch':17,
        'prior_clock_basis':'Original per-fit stdout file creation precedes trainer launch; conservative charge through finalized stop receipt.',
        'prior_log_created':start_log.stat().st_birthtime,'prior_log_sha256':C.sha(start_log)}
    if archive:
        assert FIT.resolve().is_relative_to(C.OUT.resolve()) and (W/'archive').resolve().is_relative_to(W.resolve())
        assert not (W/'preflight.json').exists()
        shutil.copytree(FIT,W/'archive/partial_fit')
        assert hashes(W/'archive/partial_fit')==report['partial_files']
        shutil.copy2(C.OUT/'workflow/resume1/author_stop_resume1.json',W/'archive/author_stop.json')
        shutil.copy2(C.OUT/'progress.json',W/'archive/progress.json')
        shutil.copy2(C.OUT/'workflow/author_stop.json',W/'archive/first_author_stop.json')
        shutil.copy2(C.OUT/'workflow/resume1/archive/progress.json',W/'archive/first_pause_progress.json')
        C.save(W/'preflight.json',report)
    return report


def equal(a,b):
    import torch,numpy as np
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return isinstance(b,type(a)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
