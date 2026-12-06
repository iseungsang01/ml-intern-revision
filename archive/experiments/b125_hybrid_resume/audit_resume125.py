"""Frozen full numerical audit plus independent continuation preservation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import runpy
import common_resume125 as R
C=R.C


def main():
    R.guard();runpy.run_path(str(C.HERE/'audit125.py'),run_name='__main__')
    import torch
    pre=C.read(R.W/'preflight.json');restored=C.read(R.W/'live_restore.json')
    assert restored['all_pass'] and restored['model_optimizer_scheduler_all_rng_equal']
    assert restored['checkpoint_sha256']==pre['partial_files']['latest.pt']
    assert C.sha(C.OUT/'workflow/resume1/author_stop_resume1.json')==pre['pause_sha256']
    original_log=C.OUT/'workflow/resume1/V3_q3_observer_discrete.stdout.log'
    assert original_log.stat().st_birthtime==pre['prior_log_created'] and C.sha(original_log)==pre['prior_log_sha256']
    for rel,expected in pre['completed_fits'].items():assert R.hashes(C.OUT/rel)==expected
    old=C.read(R.W/'archive/partial_fit/history.json');new=C.read(R.FIT/'history.json')
    assert len(old)==16 and new[:16]==old and len(new)>16
    assert new[16]['epoch']==17 and new[16]['elapsed_seconds']>=pre['prior_active_seconds']
    latest=torch.load(R.FIT/'latest.pt',map_location='cpu',weights_only=False)
    assert latest['history']==new
    # Independently close out the earlier V1 continuation as well.
    p1=C.read(C.OUT/'workflow/resume1/preflight.json');r1=C.read(C.OUT/'workflow/resume1/live_restore.json')
    assert r1['all_pass'] and r1['model_optimizer_scheduler_all_rng_equal']
    assert r1['checkpoint_sha256']==p1['partial_files']['latest.pt']
    assert C.sha(C.OUT/'workflow/author_stop.json')==p1['pause_sha256']
    for rel,h in p1['completed_fits'].items():assert R.hashes(C.OUT/rel)==h
    h1=C.read(C.OUT/'workflow/resume1/archive/partial_fit/history.json')
    final1=C.read(C.folder(C.UNITS[0],'observer_continuous')/'history.json')
    assert len(h1)==113 and final1[:113]==h1
    assert final1[113]['epoch']==114 and final1[113]['elapsed_seconds']>=p1['prior_active_seconds']
    C.save(R.W/'earlier_continuation_audit.json',{'all_pass':True,'first_resumed_epoch':114,'preserved_prefix_epochs':113})
    expected={(u,k) for u in ('V3_q3','V4a') for k in ('observer_discrete','observer_continuous')}
    records=[C.read(p) for p in (R.W/'backend_fits').glob('*.json')]
    assert len(records)==4
    assert {(r['unit'],r['kind']) for r in records}==expected
    assert all(r['resumed']==((r['unit'],r['kind'])==('V3_q3','observer_discrete')) for r in records)
    operational=R.guard()[1]
    assert all(r['backend']=='hybrid127' and r['sources']==operational for r in records)
    report=C.read(C.OUT/'audit.json')
    report['runtime_provenance']={'backend':'Unchanged original CUDA for preserved fits/GRU; qualified GPU projections with CPU state recursion for remaining four observer fits.',
        'qualification':'docs/paper/b127_cuda_probe.json','qualification_sha256':C.sha(R.ROOT/'docs/paper/b127_cuda_probe.json'),
        'hybrid_fit_records':records,'limit':'Numerical equivalence within registered tolerances, not bitwise or long-training trajectory identity.'}
    C.save(C.OUT/'audit.json',report);C.save(R.ROOT/'docs/paper/b125_untried.json',report)
    with (R.ROOT/'docs/paper/b125_untried.md').open('a',encoding='utf8') as f:
        f.write('\nRuntime provenance: qualified hybrid GPU/CPU state recursion used for the four remaining V3/V4 observer fits; preserved fits and GRU retain original CUDA. Finite-tolerance numerical qualification does not guarantee identical long-training trajectories. See b127_cuda_probe.json and B125 ADDENDUM3.\n')
    C.save(R.W/'continuation_audit.json',{'all_pass':True,'original_history_preserved':16,'first_resumed_epoch':17,
        'completed_fits_preserved':16,'prior_active_seconds':pre['prior_active_seconds'],'scientific_audit_passed':C.read(C.OUT/'audit.json')['all_pass']})


if __name__=='__main__':main()
