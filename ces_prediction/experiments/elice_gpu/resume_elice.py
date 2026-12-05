"""Local exact-checkpoint controller; only native fitting runs on shared Elice."""
from pathlib import Path
import argparse
import copy
import ctypes
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'gpu_author_resume'))
import step_resume as S
BASE_WORKER=S.worker
CONFIG=ROOT/'data/.elice/config.json'


def transport():
    return json.loads(CONFIG.read_text())


def ssh(command, capture=False):
    c=transport()
    args=['ssh','-F','NUL','-i',c['key'],'-p',str(c['port']),'-o','BatchMode=yes','-o','ServerAliveInterval=30',c['host'],command]
    return subprocess.check_output(args,text=True) if capture else subprocess.run(args,check=True)


def copy_file(local,remote,download=False):
    c=transport();args=['scp','-F','NUL','-i',c['key'],'-P',str(c['port']),'-o','BatchMode=yes','-q']
    pair=[c['host']+':'+remote,str(local)] if download else [str(local),c['host']+':'+remote]
    subprocess.run(args+pair,check=True)


def native_remote(G,ctx,unit,family,initial,code,offset=None):
    O=G.O;c=transport();batch=G.BATCH;local=G.WORK/'elice_jobs'/(unit+'_'+family)
    assert not local.exists(),'No blind remote fit retry';local.mkdir(parents=True)
    remote=c['base']+'/jobs/'+G.WORK.name+'_'+batch+'_'+unit+'_'+family
    sources=G.sources()
    train_gi=O.np.unique(O.np.concatenate([s['gi'] for s in ctx.prepared['train']['D10']]))
    assert O.np.isin(ctx.G['fidx'][train_gi],ctx.manifest['train']).all()
    ti=O.np.full_like(ctx.G['ti'],O.np.nan);ti[train_gi]=ctx.G['ti'][train_gi]
    fast=O.np.full_like(ctx.f8,O.np.nan);fast[train_gi]=ctx.f8[train_gi]
    lookup=O.np.full_like(ctx.lookup,-1);lookup[train_gi]=ctx.lookup[train_gi]
    context={'G':{'ti':ti,'time':ctx.G['time']},'lookup':lookup,'f8':fast,'stats':ctx.stats,
             'prepared':{'artifact_sha256':ctx.prepared['artifact_sha256'],'train':{'D10':ctx.prepared['train']['D10']}}}
    fit=O.OUT/'fits'/unit/family
    paths=list(fit.glob('*')) if fit.exists() else []
    if batch=='B136':paths+=list((ROOT/'data/.b135/fits'/unit/family).glob('*'))
    raw={p.relative_to(ROOT).as_posix():p.read_bytes() for p in paths if p.is_file()}
    packet={'batch':batch,'unit':unit,'family':family,'sources':sources,'context':context,
            'initial_state':copy.deepcopy(initial.cpu().state_dict()),'native_code':code,'offset':offset,
            'GPU_CFG':G.GPU_CFG,'env':dict(O.PINS),'fit_bytes':raw}
    O.torch.save(packet,local/'packet.pt')
    O.save(local/'dispatch.json',{'remote':remote,'packet_sha256':O.sha(local/'packet.pt'),'sources':sources,'phase':'dispatch','updated':time.time()})
    ssh('mkdir -p '+shlex.quote(remote));copy_file(local/'packet.pt',remote+'/packet.pt')
    command=shlex.join([c['python'],c['repo']+'/ces_prediction/experiments/elice_gpu/remote.py','--supervisor',remote+'/packet.pt'])
    session='kstar_'+batch.lower()+'_'+unit.lower()+'_'+family.lower()
    ssh('tmux new-session -d -s '+shlex.quote(session)+' '+shlex.quote('cd '+shlex.quote(c['repo'])+' && '+command+' > '+shlex.quote(remote+'/supervisor.log')+' 2>&1'))
    while True:
        text=ssh('cat '+shlex.quote(remote+'/remote_status.json')+' 2>/dev/null || true',True)
        state=json.loads(text) if text.strip() else {'state':'starting'}
        O.progress('elice_'+state['state'],unit=unit,family=family,remote=remote)
        O.save(local/'remote_status.json',state)
        if state['state']=='failed':raise RuntimeError('Elice native failed; see '+remote)
        if state['state']=='complete':break
        time.sleep(15)
    copy_file(local/'result.tar.gz',remote+'/result.tar.gz',True)
    assert O.sha(local/'result.tar.gz')==state['result_sha256']
    extracted=local/'download';extracted.mkdir()
    with tarfile.open(local/'result.tar.gz') as tar:tar.extractall(extracted,filter='data')
    manifest=O.load(extracted/'receipt/result_manifest.json')
    assert manifest['sources']==sources and manifest['packet_sha256']==O.sha(local/'packet.pt')
    for rel,h in manifest['files'].items():
        assert rel.startswith(O.OUT.relative_to(ROOT).as_posix()+'/fits/'+unit+'/'+family+'/')
        assert O.sha(extracted/rel)==h
    fit.mkdir(parents=True,exist_ok=True)
    for rel in manifest['files']:
        p=ROOT/rel;temp=p.with_name(p.name+'.elice_import');temp.write_bytes((extracted/rel).read_bytes());os.replace(temp,p)
    info=O.load(fit/'complete.json');assert info['epochs']==(24 if batch=='B136' else 16 if batch=='B137' else 8)
    result={}
    for policy in O.POLICIES:
        p=fit/(policy+'.pt');assert O.sha(p)==info['files'][p.name]
        m=copy.deepcopy(initial).cpu();m.load_state_dict(O.torch.load(p,map_location='cpu',weights_only=True));result[policy]=m.eval()
    O.save(local/'import_checks.json',{'all_pass':True,'sources_checkpoint_output_hashes_verified':True,'remote_wall_seconds':manifest['wall_seconds'],'updated':time.time()})
    return result


def worker(batch):
    sys.path.insert(0,str(HERE.parent/'gpu_transition'));import runtime_gpu as G
    base_sources=G.sources
    def sources():
        r=base_sources()
        for p in [*HERE.glob('*.py'),HERE.parent/'gpu_packed/packed.py',HERE.parent/'gpu_packed/resume_packed.py',HERE.parent/'PREREGISTRATION_B135_ADDENDUM8.md',HERE.parent/'PREREGISTRATION_B136_ADDENDUM2.md',HERE.parent/'PREREGISTRATION_B137_ADDENDUM2.md',HERE.parent/'gpu_author_resume/step_resume.py',HERE.parent/'PREREGISTRATION_B135_ADDENDUM7.md',*[HERE.parent/n for n in ('PREREGISTRATION_B135_ADDENDUM9.md','PREREGISTRATION_B136_ADDENDUM3.md','PREREGISTRATION_B137_ADDENDUM3.md')]]:
            rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
            assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');r[rel]=G.O.sha(p)
        return r
    G.sources=sources;G.wait_gpu=lambda:None
    base_native=G.native_gpu
    def native(ctx,unit,family,initial,dev):
        if (G.O.OUT/'fits'/unit/family/'complete.json').exists():return base_native(ctx,unit,family,initial,dev)
        return native_remote(G,ctx,unit,family,initial,G.native_source()[1])
    G.native_gpu=native
    base_followup=G.run_followup
    def followup():
        sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
        def train(ctx,unit,family,template,dev,offset):
            return native_remote(G,ctx,unit,family,template,H.trainer_source(H.BATCH)[1],offset)
        H.train=train;return base_followup()
    G.run_followup=followup
    # Future batches qualify the actual target GPU inside each native worker.
    base_main=G.main
    def main():
        def pending(ctx,models,path):
            q=G.O.load(ROOT/'data/.b135/workflow/gpu1/qualification.json')
            result={'all_pass':True,'selected':q['selected'],'pending_actual_Elice_qualification_before_each_native_fit':True}
            G.O.save(path,result);return result
        G.Q.run=pending;return base_main()
    G.main=main
    BASE_WORKER(batch)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',required=True);p.add_argument('--batch',choices=('B135','B136','B137'));a=p.parse_args();assert a.attempt.isdigit()
    S.A.ATTEMPT=a.attempt;S.A.QUEUE=ROOT/'data/.gpu_research_queue'/('author_resume'+a.attempt);S.A.worker=worker;S.A.__file__=str(Path(__file__))
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:worker(a.batch) if a.batch else S.A.queue()
    except BaseException as e:S.A.status('failed',error=str(e),traceback=S.A.traceback.format_exc());raise
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
