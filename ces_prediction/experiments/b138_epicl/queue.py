"""Elice-only follow-up: wait for B137, isolated EpICL env, audited comparison."""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib,fcntl,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent;BASE=ROOT.parent;OUT=ROOT/'data/.b138'
UPSTREAM='10322713540cfd327ec73c97e2994d26bb582d6c';WEIGHTS='5d862a60c254652df5278ca0a645c8b3a198e72e'
UNITS=('V1_r2_k0','V2_s1_k0','V3_q3','V4a')


def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,path)
def status(state,**kw):save(OUT/'queue.json',{'state':state,'updated':time.time(),'pid':os.getpid(),**kw})
def check_stop():assert not (OUT/'STOP').exists(),'Author STOP requested'
def run(args,name,python=None,timeout=900):
    check_stop()
    with (OUT/(name+'.stdout.log')).open('xb') as out,(OUT/(name+'.stderr.log')).open('xb') as err:
        subprocess.run(([str(python)] if python else [])+[str(a) for a in args],cwd=ROOT,stdout=out,stderr=err,check=True,timeout=timeout)


def main():
    assert os.name=='posix' and ROOT==Path('/home/elicer/extra_jobs/kstar_ces/repo'),'Server-only work'
    OUT.mkdir(exist_ok=True);lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (OUT/'queue_started.json').exists(),'No blind queue retry';save(OUT/'queue_started.json',{'started':time.time()})
    while not (ROOT/'data/.b137/publication.json').exists():
        check_stop()
        p=ROOT/'data/.elice_throughput/status.json'
        if p.exists():assert json.loads(p.read_text())['state']!='failed','Predecessor queue failed'
        status('waiting_for_audited_B137');time.sleep(30)
    assert json.loads((ROOT/'data/.b137/publication.json').read_text())['complete']
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HOME=str(BASE/'epicl_hf'))
    os.environ.update(env);status('isolated_environment_setup')
    vendor=BASE/'epicl_vendor'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=vendor,text=True).strip()==UPSTREAM
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=vendor,text=True).strip()
    venv=BASE/'epicl_venv';assert not venv.exists(),'Sidecar already exists; inspect instead of overwriting'
    uv=BASE/'bootstrap/bin/uv';py=venv/'bin/python'
    run([uv,'venv','--system-site-packages','--python',sys.executable,venv],'venv')
    run([uv,'pip','install','--python',py,'-e',vendor],'dependencies',timeout=900)
    code="from huggingface_hub import snapshot_download;print(snapshot_download('PotoSacho/epicl',revision='"+WEIGHTS+"',allow_patterns=['kumo-small.safetensors','epicl-small/config.json','epicl-small/model.safetensors']))"
    run(['-c',code],'weights',python=py,timeout=900)
    weights=Path((OUT/'weights.stdout.log').read_text().strip().splitlines()[-1]);assert weights.is_dir()
    hashes={p.relative_to(weights).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in weights.rglob('*') if p.is_file()}
    assert set(hashes)=={'kumo-small.safetensors','epicl-small/config.json','epicl-small/model.safetensors'}
    versions=subprocess.check_output([py,'-m','pip','list','--format=json'],text=True) if (venv/'bin/pip').exists() else subprocess.check_output([uv,'pip','freeze','--python',py],text=True)
    save(OUT/'environment.json',{'upstream_commit':UPSTREAM,'weights_revision':WEIGHTS,'weights_sha256':hashes,'packages':versions,'sidecar_only':True})
    status('exporting_real_data');run([HERE/'export.py'],'export',python=sys.executable,timeout=1200)
    for unit in UNITS:
        status('EpICL_inference',unit=unit)
        run([HERE/'worker.py','--unit',unit,'--weights',weights],unit,python=py,timeout=7200)
    status('independent_audit');run([HERE/'verify.py'],'verify',python=sys.executable,timeout=1200)
    run([ROOT/'ces_prediction/check_records.py'],'records',python=sys.executable)
    paths=['docs/paper/b138_epicl.json','docs/paper/b138_epicl.md','docs/paper/b138_checks.json']
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Persist independently audited EpICL additional model comparison'],cwd=ROOT,check=True)
    save(OUT/'publication.json',{'complete':True,'scope':'Private server artifact commit; GitHub synchronization deferred'})
    status('verified_complete')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);status('failed',error=str(exc),traceback=traceback.format_exc(),remaining_designs='NOT RUN; inspect partial files');raise
