"""Recover completed remote artifacts; reconnect transport without refitting."""
from pathlib import Path
import argparse
import ctypes
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_gpu'))
import resume_elice as E
BASE_SSH=E.ssh;BASE_COPY=E.copy_file


def read_ssh(command,capture=False):
    if not capture:return BASE_SSH(command,capture)
    failures=0
    while True:
        try:return BASE_SSH(command,True)
        except subprocess.CalledProcessError as exc:
            if exc.returncode!=255:raise
            failures+=1
            folder=ROOT/'data/.elice';p=folder/'connection_wait.json'
            p.write_text(json.dumps({'state':'waiting_for_SSH_read_reconnection','failures':failures,'updated':time.time(),'scientific_job_restarted':False}))
            if (folder/'STOP').exists():raise RuntimeError('Author transport-stop sentinel present')
            time.sleep(min(10*failures,60))


def safe_copy(local,remote,download=False):
    failures=0
    while True:
        try:return BASE_COPY(local,remote,download)
        except subprocess.CalledProcessError as exc:
            if exc.returncode!=255:raise
            failures+=1
            if (ROOT/'data/.elice/STOP').exists():raise RuntimeError('Author transport-stop sentinel present')
            time.sleep(min(10*failures,60))


E.ssh=read_ssh;E.copy_file=safe_copy


def recover_complete():
    sys.path.insert(0,str(HERE.parent/'gpu_transition'));import runtime_gpu as G
    O=G.O
    local=ROOT/'data/.b135/workflow/gpu_author6/elice_jobs/V4a_LSTM'
    dispatch=O.load(local/'dispatch.json');remote=dispatch['remote']
    state=json.loads(read_ssh('cat '+shlex.quote(remote+'/remote_status.json'),True))
    assert state['state']=='complete','Remote job is not complete; do not restart it'
    assert O.sha(local/'packet.pt')==dispatch['packet_sha256']
    safe_copy(local/'result.tar.gz',remote+'/result.tar.gz',True)
    assert O.sha(local/'result.tar.gz')==state['result_sha256']
    extracted=local/'recovered_download';assert not extracted.exists();extracted.mkdir()
    with tarfile.open(local/'result.tar.gz') as tar:tar.extractall(extracted,filter='data')
    manifest=O.load(extracted/'receipt/result_manifest.json')
    assert manifest['sources']==dispatch['sources'] and manifest['packet_sha256']==dispatch['packet_sha256']
    prefix='data/.b135/fits/V4a/LSTM/'
    for rel,h in manifest['files'].items():
        assert rel.startswith(prefix) and O.sha(extracted/rel)==h
    fit=ROOT/prefix
    assert not (fit/'complete.json').exists(),'Completed local artifact already present'
    info=O.load(extracted/prefix/'complete.json');assert info['epochs']==8 and len(info['history'])==8
    checkpoint=O.torch.load(extracted/prefix/'batch_resume.pt',map_location='cpu',weights_only=False)
    for p in O.POLICIES:
        model=extracted/prefix/(p+'.pt');assert O.sha(model)==info['files'][p+'.pt']
        assert G.R.equal(O.torch.load(model,map_location='cpu',weights_only=True),checkpoint['models'][p])
    for h in info['history']:
        assert h['counts']['ZERO']==h['counts']['PRIOR_LOOP'] and h['updates']['ZERO']==h['updates']['PRIOR_LOOP']
    fit.mkdir(parents=True,exist_ok=True)
    for rel in manifest['files']:
        dest=ROOT/rel;tmp=dest.with_name(dest.name+'.recovered');tmp.write_bytes((extracted/rel).read_bytes());os.replace(tmp,dest)
    O.save(local/'import_checks.json',{'all_pass':True,'sources_checkpoint_output_hashes_verified':True,'paired_counts_final_weights_verified':True,'remote_wall_seconds':manifest['wall_seconds'],'recovered_without_refit':True,'updated':time.time()})
    saved=[{'path':p.relative_to(ROOT).as_posix(),'sha256':O.sha(p)} for p in (ROOT/'data/.b135/fits').rglob('batch_resume.pt')]
    receipt=ROOT/'data/.b135/workflow/elice_reconnected7.json';assert not receipt.exists()
    O.save(receipt,{'state':'stopped_by_author','reason':'Continue remaining registered work after verified completed remote import and observed restored SSH; preserve DNS-failed controller','last_progress':{'unit':'V4a','family':'LSTM','epochs':8,'completed':True},'saved_checkpoints':saved,'updated':time.time()})
    O.save(ROOT/'data/.b135/workflow/status.json',{'state':'stopped_by_author','stop_receipt':receipt.relative_to(ROOT).as_posix()})
    print('Remote V4 LSTM recovered and verified; no fit repeated')


def worker(batch):
    sys.path.insert(0,str(HERE.parent/'gpu_transition'));import runtime_gpu as G
    base=G.sources
    def sources():
        result=base()
        for p in [Path(__file__),*[HERE.parent/n for n in ('PREREGISTRATION_B135_ADDENDUM10.md','PREREGISTRATION_B136_ADDENDUM4.md','PREREGISTRATION_B137_ADDENDUM4.md')]]:
            rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
            assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');result[rel]=G.O.sha(p)
        return result
    G.sources=sources
    return E.worker(batch)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recover-complete',action='store_true');p.add_argument('--attempt');p.add_argument('--batch',choices=('B135','B136','B137'));a=p.parse_args()
    if a.recover_complete:recover_complete()
    else:
        assert a.attempt and a.attempt.isdigit()
        E.S.A.ATTEMPT=a.attempt;E.S.A.QUEUE=ROOT/'data/.gpu_research_queue'/('author_resume'+a.attempt);E.S.A.worker=worker;E.S.A.__file__=str(Path(__file__))
        awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:worker(a.batch) if a.batch else E.S.A.queue()
        except BaseException as exc:E.S.A.status('failed',error=str(exc),traceback=E.S.A.traceback.format_exc());raise
        finally:
            if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
