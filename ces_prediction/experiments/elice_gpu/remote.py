"""Owned, preemptible shared-MIG native training. Never operates on other jobs."""
from pathlib import Path
import argparse
import copy
import hashlib
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent


def save(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp');temp.write_text(json.dumps(value, indent=2));os.replace(temp, path)


def memory():
    text = subprocess.check_output(['nvidia-smi'], text=True)
    # Match the four-ID MIG compute-memory row, not its second BAR1-memory row.
    found = re.findall(r'\|\s*\d+\s+\d+\s+\d+\s+\d+\s*\|\s*(\d+)MiB\s*/\s*(\d+)MiB', text)
    assert len(found) == 1, 'Ambiguous MIG memory inventory'
    used, total = map(int, found[0]);return used, total


def stage():
    p = Path('/home/elicer/2026_cvpr/experiments/42_training_free_operators/queue_status.json')
    if not p.exists():return 'unavailable'
    try:
        d = json.loads(p.read_text());return str((d.get('state'), d.get('stage')))
    except (OSError, ValueError):return 'unavailable'


def supervisor(packet):
    folder = packet.parent;attempt = 0
    assert not (folder/'supervisor_started.json').exists(), 'No blind supervisor retry'
    save(folder/'supervisor_started.json', {'started': time.time(), 'pid': os.getpid()})
    while True:
        used, total = memory()
        if total-used < 2560:
            save(folder/'remote_status.json', {'state': 'waiting_for_shared_VRAM', 'free_MiB': total-used, 'updated': time.time()})
            time.sleep(5);continue
        attempt += 1;old_stage = stage();resource_yield = False
        with (folder/f'worker{attempt}.stdout.log').open('xb') as out, (folder/f'worker{attempt}.stderr.log').open('xb') as err:
            p = subprocess.Popen([sys.executable, str(Path(__file__)), '--worker', str(packet)], stdout=out, stderr=err,
                                 env={**os.environ, 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','ELICE_PARENT_STAGE':old_stage})
            while p.poll() is None:
                used, total = memory()
                save(folder/'remote_status.json', {'state':'running','child_pid':p.pid,'attempt':attempt,'updated':time.time(),'free_MiB':total-used,'foreign_stage':old_stage})
                if total-used < 512 or stage() != old_stage:
                    resource_yield = True
                    p.terminate()  # This exact owned Popen child only. Durable snapshot remains.
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    break
                time.sleep(2)
        save(folder/f'worker{attempt}.exit.json', {'returncode':p.returncode,'resource_yield':resource_yield,'ended':time.time()})
        if resource_yield or p.returncode == 75:
            save(folder/'remote_status.json', {'state':'yielded_to_existing_research','updated':time.time()})
            time.sleep(15);continue
        if p.returncode:
            save(folder/'remote_status.json', {'state':'failed','returncode':p.returncode,'updated':time.time()});return p.returncode
        assert (folder/'result.tar.gz').exists()
        save(folder/'remote_status.json', {'state':'complete','result_sha256':digest(folder/'result.tar.gz'),'updated':time.time()});return 0


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def worker(packet):
    sys.path.insert(0,str(HERE.parent/'gpu_transition'))
    import runtime_gpu as G
    O=G.O;torch=O.torch
    # Imported legacy modules set thread environment variables; pin again before
    # CPU/GPU execution in this isolated interpreter.
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.15,1536*2**20/total))
    job=torch.load(packet,map_location='cpu',weights_only=False)
    for rel,h in job['sources'].items():assert digest(ROOT/rel)==h, 'Remote source mismatch '+rel
    folder=packet.parent;G.WORK=folder;G.GPU_CFG=job['GPU_CFG'];G.sources=lambda:job['sources'];O.sources=G.sources
    O.OUT=ROOT/'data'/('.'+job['batch'].lower());O.OUT.mkdir(parents=True,exist_ok=True)
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(job['env'])
    ctx=types.SimpleNamespace(**job['context'])
    initial=O.D.models116.LSTM() if job['family']=='LSTM' else O.D.model105.AnchorTCN()
    initial.load_state_dict(job['initial_state']);initial.eval()
    fit=O.OUT/'fits'/job['unit']/job['family'];fit.mkdir(parents=True,exist_ok=True)
    if not (folder/'payload_initialized.json').exists():
        for rel,data in job['fit_bytes'].items():
            p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        save(folder/'payload_initialized.json',{'packet_sha256':digest(packet),'updated':time.time()})
    save(O.OUT/'started.json',{'sources':job['sources']})
    def qualify(ctx,base,segments,dev):
        chosen=[]
        for s in segments:
            if len(s['gi'])>=32 and O.labels(ctx,s)[1][:32].any():chosen.append(s)
            if len(chosen)==16:break
        assert len(chosen)==16
        x=O.np.stack([s['x'][:32].copy() for s in chosen]);x[:,:,13:15]=0;x[:,:,16:]=0
        yy=[];mm=[]
        for s in chosen:
            y,m=O.labels(ctx,s);yy.append(O.np.where(m[:32],(y[:32]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'],0));mm.append(m[:32])
        xx=torch.from_numpy(x);y=torch.tensor(O.np.asarray(yy),dtype=torch.float32);mask=torch.tensor(O.np.asarray(mm),dtype=torch.bool)
        config=G.GPU_CFG[job['family']]
        cpu=G.Q.probe(base,xx,y,mask,{'cudnn':False,'linear':False},'cpu')
        gpu=G.Q.probe(base,xx,y,mask,config,'cuda')
        assert torch.allclose(cpu[0],gpu[0],atol=1e-4,rtol=1e-4),'Elice normalized output mismatch'
        for k in cpu[1]:assert torch.allclose(cpu[1][k],gpu[1][k],atol=2e-4,rtol=2e-3),'Elice gradient mismatch '+k
        for k in cpu[2]:assert torch.allclose(cpu[2][k],gpu[2][k],atol=3e-5,rtol=1e-4),'Elice AdamW mismatch '+k
        G.Q.probe(base,xx,y,mask,config,'cuda',True)
        result={'all_pass':True,'actual_TRAIN_segments':16,'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'maximum_normalized_difference':float((cpu[0]-gpu[0]).abs().max()),'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'allocator_cap_MiB':1536,'finite_backward':True,'device':str(dev),'limits':'Cross-hardware continuation; no future bitwise trajectory identity.'}
        assert result['peak_allocated_MiB']<1536
        save(folder/'qualification_elice.json',result);return result
    O.T.qualify=qualify
    ns=dict(vars(O));ns.update(restore_gpu=G.restore_gpu,install_models=G.install_models,GPU_CFG=G.GPU_CFG)
    if job['batch']!='B135':
        sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
        H.RECEIPT=job['sources']
        code=inspect.getsource(H.bridge)
        old="assert old['signature']=={'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256'],'device':str(dev)}"
        assert code.count(old)==1
        code=code.replace(old,"assert all(old['signature'][k]==v for k,v in {'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256']}.items())")
        old="if dev.type=='cuda':torch.cuda.set_rng_state_all(old['cuda_rng']);assert equal(torch.cuda.get_rng_state_all(),old['cuda_rng'])"
        assert code.count(old)==1
        code=code.replace(old,"if old['cuda_rng'] is not None:torch.cuda.set_rng_state_all(old['cuda_rng']);assert equal(torch.cuda.get_rng_state_all(),old['cuda_rng'])\n    else:torch.cuda.manual_seed_all(135)")
        exec(compile(code,'<Elice original GPU bridge>','exec'),vars(H))
        ns.update(bridge=H.bridge,math=H.math,offset=job['offset'])
    def boundary():
        used,total=memory()
        save(folder/'resource.json',{'used_MiB':used,'total_MiB':total,'own_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'own_reserved_MiB':torch.cuda.memory_reserved()/2**20,'updated':time.time()})
        if total-used<768 or stage()!=os.environ['ELICE_PARENT_STAGE']:raise SystemExit(75)
    ns['resource_boundary']=boundary
    code=job['native_code']
    if job['batch']!='B135':
        # Shared-resource yields must continue the already-started pair, rather
        # than reapply the initial B135 bridge or restart a B137 arm.
        original_bridge=ns['bridge']
        def restore_or_bridge(folder,ctx,unit,family,dev,models,opts):
            if (folder/'batch_resume.pt').exists():
                return G.restore_gpu(folder,ctx,unit,family,dev,models,opts)
            if job['batch']=='B136':
                history,updates,seconds=original_bridge(folder,ctx,unit,family,dev,models,opts)
                return history,updates,8,0,None,seconds
            return [],{p:0 for p in O.POLICIES},0,0,None,0.
        ns['restore_or_bridge']=restore_or_bridge
        code=code.replace('folder.mkdir(parents=True);','folder.mkdir(parents=True,exist_ok=True);')
        if job['batch']=='B136':
            old='history,updates,prior_seconds=bridge(folder,ctx,unit,family,dev,models,opts)'
            assert code.count(old)==1
            code=code.replace(old,'history,updates,epoch0,offset0,carried,elapsed0=restore_or_bridge(folder,ctx,unit,family,dev,models,opts)')
            code=code.replace('for epoch in range(8,24):','for epoch in range(epoch0,24):').replace('prior_seconds+time.monotonic()-started','elapsed0+time.monotonic()-started')
        else:
            old="source_receipt=load(OUT/'started.json')['sources']"
            assert code.count(old)==1
            code=code.replace(old,old+';history,updates,epoch0,offset0,carried,elapsed0=restore_or_bridge(folder,ctx,unit,family,dev,models,opts)')
            code=code.replace('for epoch in range(16):','for epoch in range(epoch0,16):').replace('time.monotonic()-started','elapsed0+time.monotonic()-started')
        old='for start in range(0,len(order),16):'
        assert code.count(old)==1
        code=code.replace(old,"if carried is not None and epoch==epoch0:counts=carried['counts'];losses=carried['losses']\n        for start in range(offset0 if epoch==epoch0 else 0,len(order),16):")
    marker="binary(folder/'batch_resume.pt',snapshot);progress("
    assert code.count(marker)==1
    code=code.replace(marker,"binary(folder/'batch_resume.pt',snapshot);resource_boundary();progress(")
    exec(compile(code,'<Elice frozen native math, checkpoint resource hook>','exec'),ns)
    started=time.perf_counter()
    ns['native'](ctx,job['unit'],job['family'],initial,torch.device('cuda'))
    files={p.relative_to(ROOT).as_posix():digest(p) for p in fit.iterdir() if p.is_file()}
    save(folder/'result_manifest.json',{'files':files,'sources':job['sources'],'packet_sha256':digest(packet),'wall_seconds':time.perf_counter()-started,'GPU':torch.cuda.get_device_name(0)})
    with tarfile.open(folder/'result.tar.gz.tmp','w:gz') as tar:
        for rel in files:tar.add(ROOT/rel,arcname=rel)
        for name in ('result_manifest.json','qualification_elice.json','resource.json','batch_restore.json'):
            if (folder/name).exists():tar.add(folder/name,arcname='receipt/'+name)
    os.replace(folder/'result.tar.gz.tmp',folder/'result.tar.gz')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--supervisor',type=Path);p.add_argument('--worker',type=Path);a=p.parse_args()
    if a.supervisor:raise SystemExit(supervisor(a.supervisor.resolve()))
    try:worker(a.worker.resolve())
    except Exception as e:
        if type(e).__name__=='OutOfMemoryError':raise SystemExit(75)
        raise
