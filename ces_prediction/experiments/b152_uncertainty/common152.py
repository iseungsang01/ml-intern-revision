"""Conditional TCN uncertainty; importing never starts an experiment."""
import os,sys,time,subprocess,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b152'
sys.path.insert(0,str(HERE.parent/'b151_fusion'))
import common151 as P
O=P.O;np=P.np;torch=P.torch;UNITS=P.UNITS
A=P.P.P.A;N=P.P.P;S=P.P
EPOCHS=64
ARMS=('variance_BE','variance_BEMC')+tuple('joint_'+str(i) for i in range(5))

def pins():P.pins();os.environ['CES_B152_SCOPE']='ZERO_F_CONDITIONAL_UNCERTAINTY'

def sources():
    result=P.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B152.md']:
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B152_COMMIT']+':'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel;result[rel]=O.sha(p)
    return result

def status(phase,unit=None,**kw):O.save((OUT/unit if unit else OUT)/'status.json',dict(phase=phase,unit=unit,updated=time.time(),**kw))

def backbone(unit,device='cpu'):
    path=N.OUT/unit/'neural_continue_e64.pt';done=O.load(N.OUT/unit/'fits_complete.json')
    assert O.sha(path)==done['checkpoints']['neural_continue_e64']
    model=N.Model(unit,'neural_continue',device);model.load_state_dict(torch.load(path,map_location=device,weights_only=True));model.eval()
    return model.backbone,{'path':path.relative_to(ROOT).as_posix(),'sha256':O.sha(path)}

def split(groups,unit):
    unique=np.unique(groups);assert len(unique)>=3
    held=np.random.default_rng([152,UNITS.index(unit)]).permutation(unique)[:max(1,int(np.ceil(.2*len(unique))))]
    mask=np.isin(groups,held);assert mask.any() and (~mask).any();return mask,held

class Head(torch.nn.Module):
    def __init__(self,unit,arm):
        super().__init__();seed=15200+UNITS.index(unit)*10+(int(arm[-1])+1 if arm.startswith('joint_') else 0)
        torch.manual_seed(seed);self.net=torch.nn.Sequential(torch.nn.Linear(146,32),torch.nn.GELU(),torch.nn.Linear(32,2))
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x)

def head_numpy(model,x):
    from scipy.special import erf
    p={k:v.detach().cpu().numpy().astype(np.float64) for k,v in model.state_dict().items()}
    z=np.asarray(x,np.float64)@p['net.0.weight'].T+p['net.0.bias'];z=.5*z*(1+erf(z/np.sqrt(2.)))
    return z@p['net.2.weight'].T+p['net.2.bias']

def distribution(base,out,arm):
    mean=base+(out[:,0] if arm.startswith('joint_') else 0.)
    if torch.is_tensor(out):var=torch.exp(out[:,1].clamp(-9.,9.))+1e-6
    else:var=np.exp(np.clip(out[:,1],-9.,9.))+1e-6
    return mean,var

def nll(y,mean,var):return .5*((y-mean).square()/var+torch.log(var))

def features(a,mc,arm):
    tail=mc if arm=='variance_BEMC' else np.zeros_like(mc)
    out=np.c_[a['hidden'],a['X'],tail].astype(np.float32);assert out.shape[1]==146 and np.isfinite(out).all();return out

def summarize_rows(key,groups,values,seed=152,independent=False):
    """Row-weighted point estimates and paired discharge bootstrap, 20k draws."""
    names=list(values);mat=np.column_stack([values[k] for k in names]).astype(np.float64)
    assert np.isfinite(mat).all();unique,ids=np.unique(groups,return_inverse=True);n=len(unique)
    if len(groups)<30 or n<2:return {'status':'NOT READ','rows':len(groups),'clusters':n}
    counts=np.bincount(ids,minlength=n)
    if independent:
        sums=np.zeros((n,len(names)));np.add.at(sums,ids,mat)
    else:sums=np.array([np.bincount(ids,weights=mat[:,j],minlength=n) for j in range(len(names))]).T
    rng=np.random.default_rng([seed,zlib.crc32(key.encode())]);draw=[]
    for _ in range(40):
        w=rng.multinomial(n,np.full(n,1/n),size=500)
        d=np.einsum('bc,cm->bm',w,sums)/np.einsum('bc,c->b',w,counts)[:,None] if independent else w@sums/(w@counts)[:,None]
        draw.append(d)
    draw=np.concatenate(draw);point=mat.mean(0)
    return {'status':'EVALUATED','rows':len(groups),'clusters':n,'metrics':{k:{'point':float(point[j]),'ci95':np.percentile(draw[:,j],[2.5,97.5]).tolist(),'excludes_zero':bool(np.percentile(draw[:,j],2.5)>0 or np.percentile(draw[:,j],97.5)<0)} for j,k in enumerate(names)}}

def uq_values(y,mean,var,independent=False):
    from scipy.special import ndtr
    from scipy.stats import norm
    sd=np.sqrt(var);z=(y-mean)/sd
    pdf=norm.pdf(z) if independent else np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    cdf=norm.cdf(z) if independent else ndtr(z)
    out={'MSE_eV2':(y-mean)**2,'NLL':.5*(np.log(2*np.pi*var)+z*z),'CRPS_eV':sd*(z*(2*cdf-1)+2*pdf-1/np.sqrt(np.pi))}
    for level,c in ((90,1.6448536269514722),(95,1.959963984540054)):
        out['coverage'+str(level)]=(np.abs(z)<=c).astype(float);out['width'+str(level)+'_eV']=np.full(len(y),2*c)*sd
        out['coverage'+str(level)+'_minus_nominal']=out['coverage'+str(level)]-level/100.
    return out

def queue(batch,common,train,evaluate,predecessor,timeout):
    import concurrent.futures
    assert ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only'
    common.pins();receipt=common.sources();common.OUT.mkdir(exist_ok=False)
    common.status('waiting_for_B'+str(batch-1));O.save(common.OUT/'queue_started.json',{'sources':receipt,'started':time.time(),'source_commit':os.environ['KSTAR_B'+str(batch)+'_COMMIT']})
    while not (predecessor/'complete.json').exists():
        assert O.load(predecessor/'status.json')['phase']!='failed','Predecessor failed; no automatic continuation';time.sleep(10)
    assert O.load(predecessor/'complete.json')['all_pass'];O.save(common.OUT/'started.json',{'sources':receipt,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}});common.status('running',workers=2)
    def child(unit):
        folder=common.OUT/'logs';folder.mkdir(exist_ok=True)
        with (folder/(unit+'.log')).open('wb') as log:r=subprocess.run([sys.executable,str(common.HERE/('run'+str(batch)+'.py')),'--unit',unit],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        if r.returncode:raise RuntimeError('Worker failed '+unit)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(UNITS),2):
            futures=[pool.submit(child,u) for u in UNITS[start:start+2]]
            for f in futures:f.result()
    evaluate();common.status('independent_verification');subprocess.run([sys.executable,str(common.HERE/('verify'+str(batch)+'.py'))],cwd=ROOT,check=True,timeout=8*3600);common.status('verified_complete')

def finish(common,report,checks,stem):
    assert checks['all_pass'];checks['report_sha256']=O.sha(common.OUT/'report.json');O.save(common.OUT/'checks.json',checks)
    folder=ROOT/'paper/evidence';folder.mkdir(parents=True,exist_ok=True)
    (folder/(stem+'.json')).write_bytes((common.OUT/'report.json').read_bytes());O.save(folder/('b'+report['batch'][1:]+'_checks.json'),checks)
    O.save(common.OUT/'complete.json',checks)
