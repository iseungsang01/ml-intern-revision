"""Source-bound real B137 artifacts; unique module avoids legacy common imports."""
from pathlib import Path
import sys,os,subprocess,hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b136_enhance'));import run_enhance as H
O=H.O;np=O.np;torch=O.torch;OUT=ROOT/'data/.b143'
sys.path.insert(0,str(HERE.parent/'elice_cache'));import cache as K
sys.path.insert(0,str(HERE.parent/'gpu_packed'));import packed as P
sys.path.insert(0,str(HERE.parent/'elice_block'));import ops
sys.path.insert(0,str(HERE.parent/'b134_stream'));import fast134
K.BASE_LABELS=O.labels;K.BASE_PACK=P.pack


def sources():
    result=dict(O.load(ROOT/'data/.b136/complete.json')['sources'])
    job=ROOT.parent/'jobs/compact1_B137_V1_r2_k0_LSTM/execution.json'
    result.update(O.load(job)['execution_sources'])
    for rel,h in result.items():assert O.sha(ROOT/rel)==h,rel
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B143.md',HERE.parent/'PREREGISTRATION_B143_ADDENDUM1.md']:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();head=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==head.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def packet(unit,family):
    d=ROOT/'data/.b137/workflow/compact1/elice_jobs'/(unit+'_'+family);receipt=O.load(d/'dispatch.json');p=d/'packet.pt'
    assert O.sha(p)==receipt['packet_sha256']
    job=torch.load(p,map_location='cpu',weights_only=False)
    assert job['sources']==receipt['sources'] and job['unit']==unit and job['family']==family
    for rel,h in job['sources'].items():assert O.sha(ROOT/rel)==h
    return job,O.sha(p)


def targets(ctx,segments,offset,policy):
    if policy=='PRIOR_LOOP':assert offset is not None,'Residual OOF offset is required'
    counts=0;different=False
    for s in segments:
        y,m=O.labels(ctx,s);gi=s['gi'];base=offset[gi] if policy=='PRIOR_LOOP' else np.full(len(gi),ctx.stats['ti_mu'])
        assert np.isfinite(base[m]).all() and np.isfinite(y[m]).all()
        target=(y-base)/ctx.stats['ti_sd'];assert np.isfinite(target[m]).all()
        counts+=int(m.sum())
        if policy=='PRIOR_LOOP':different|=bool(np.any(np.abs(base[m]-ctx.stats['ti_mu'])>1e-8))
    if policy=='PRIOR_LOOP':assert different,'OOF target collapsed to direct mean'
    return counts


def model(job,device):
    m=O.D.models116.LSTM() if job['family']=='LSTM' else O.D.model105.AnchorTCN()
    m.load_state_dict(job['initial_state']);m=m.to(device)
    if job['family']=='TCN':fast134.install(m)
    return m


def compare(a,b,atol,rtol):
    if isinstance(a,torch.Tensor):assert torch.allclose(a.cpu(),b.cpu(),atol=atol,rtol=rtol)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k],atol,rtol)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y,atol,rtol)
    else:assert a==b
