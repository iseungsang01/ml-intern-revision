"""Causal expert fusion: explicit ZERO/ALL_CES inputs and constrained gates."""
import os,sys,time,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b151'
sys.path.insert(0,str(HERE.parent/'b150_mixer'))
import common150 as P
O=P.O;np=P.np;torch=P.torch;UNITS=P.UNITS
NAMES=('half_T_M','uniform_available','convex_TRAIN','neural_gate')


def pins():P.pins();os.environ['CES_B151_SCOPE']='ZERO_ALL_CAUSAL_FUSION'


def sources():
    result=P.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B151.md']:
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B151_COMMIT']+':'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel;result[rel]=O.sha(p)
    return result


def status(phase,unit=None,**kw):O.save((OUT/unit if unit else OUT)/'status.json',{'phase':phase,'unit':unit,'updated':time.time(),**kw})


class Gate(torch.nn.Module):
    def __init__(self,unit):
        super().__init__();torch.manual_seed(15100+UNITS.index(unit));self.net=torch.nn.Sequential(torch.nn.Linear(25,32),torch.nn.GELU(),torch.nn.Linear(32,4))
    def forward(self,x,has):
        logits=self.net(x);logits=logits.clone();logits[:,3]=torch.where(has,logits[:,3],torch.full_like(logits[:,3],-1e9))
        return torch.softmax(logits,dim=-1)


def gate_numpy(model,x,has):
    from scipy.special import erf
    p={k:v.detach().cpu().numpy().astype(np.float64) for k,v in model.state_dict().items()}
    z=x@p['net.0.weight'].T+p['net.0.bias'];z=.5*z*(1+erf(z/np.sqrt(2.)));z=z@p['net.2.weight'].T+p['net.2.bias'];z[~has,3]=-1e9;z-=z.max(1,keepdims=True);z=np.exp(z);return z/z.sum(1,keepdims=True)


def inputs(a,experts,history,stats,mode):
    has=history['has'].copy() if mode=='ALL_CES' else np.zeros(len(a['gi']),bool)
    e=np.asarray(experts,np.float64).copy();e[~has,3]=e[~has,0];e=(e-stats['ti_mu'])/stats['ti_sd']
    age=np.where(has,history['age'],0.);last=np.where(has,(history['last']-stats['ti_mu'])/stats['ti_sd'],0.)
    count=np.where(has,history['count']/16.,0.);difference=e[:,1:]-e[:,:1];difference[~has,2]=0.
    x=np.c_[a['X'],e,difference,has.astype(float),np.log1p(age),last,count]
    assert x.shape[1]==25 and np.isfinite(x).all() and np.isfinite(e).all()
    return x,e,has


def simplex(experts,y,has):
    from scipy.optimize import minimize
    rules=[]
    for flag in (False,True):
        use=has==flag;assert use.any();x=experts[use];target=y[use];initial=np.array([1/3,1/3,1/3,0.]) if not flag else np.full(4,.25)
        objective=lambda w:float(np.mean((x@w-target)**2))
        gradient=lambda w:2*x.T@(x@w-target)/len(x)
        bounds=[(0.,1.)]*4
        if not flag:bounds[3]=(0.,0.)
        r=minimize(objective,initial,jac=gradient,bounds=bounds,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(4)},method='SLSQP',options={'ftol':1e-10,'maxiter':1000})
        assert r.success and np.all(r.x>=-1e-8) and np.isclose(r.x.sum(),1.,atol=1e-8),str(r.message);rules.append(r.x)
    return np.array(rules)


def predict(x,e,has,rule,model,mu,sd,numpy=False):
    n=len(x);half=np.tile([.5,0.,.5,0.],(n,1));uniform=np.ones((n,4));uniform[~has,3]=0;uniform/=uniform.sum(1,keepdims=True)
    if numpy:w=gate_numpy(model,(x-mu)/sd,has)
    else:
        model.eval()
        with torch.inference_mode():w=model(torch.from_numpy(((x-mu)/sd).astype(np.float32)),torch.from_numpy(has)).numpy()
    assert np.allclose(w.sum(1),1.,atol=1e-6) and not w[~has,3].any()
    return {name:np.sum(weights*e,axis=1) for name,weights in zip(NAMES,(half,uniform,rule[has.astype(int)],w))}
