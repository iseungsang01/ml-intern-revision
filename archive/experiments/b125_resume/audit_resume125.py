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
    assert C.sha(C.OUT/'workflow/author_stop.json')==pre['pause_sha256']
    for rel,expected in pre['completed_fits'].items():assert R.hashes(C.OUT/rel)==expected
    old=C.read(R.W/'archive/partial_fit/history.json');new=C.read(R.FIT/'history.json')
    assert len(old)==113 and new[:113]==old and len(new)>113
    assert new[113]['epoch']==114 and new[113]['elapsed_seconds']>=pre['prior_active_seconds']
    latest=torch.load(R.FIT/'latest.pt',map_location='cpu',weights_only=False)
    assert latest['history']==new
    C.save(R.W/'continuation_audit.json',{'all_pass':True,'original_history_preserved':113,'first_resumed_epoch':114,
        'completed_fits_preserved':5,'prior_active_seconds':pre['prior_active_seconds'],'scientific_audit_passed':C.read(C.OUT/'audit.json')['all_pass']})


if __name__=='__main__':main()
