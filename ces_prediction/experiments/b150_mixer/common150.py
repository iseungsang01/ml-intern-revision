"""Registered TSMixer-style causal-window model and real-data helpers."""
import os,sys,time,subprocess,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b150'
sys.path.insert(0,str(HERE.parent/'b149_neural'))
import common149 as P
O=P.O;np=P.np;torch=P.torch;UNITS=P.UNITS
CHECKPOINTS=(16,32,64,128);EPOCHS=128


def pins():P.pins();os.environ['CES_B150_SCOPE']='ZERO_F_MIXER'


def sources():
    result=P.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B150.md']:
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B150_COMMIT']+':'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel;result[rel]=O.sha(p)
    return result


def status(phase,unit=None,**kw):O.save((OUT/unit if unit else OUT)/'status.json',{'phase':phase,'unit':unit,'updated':time.time(),**kw})


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__();self.n1=torch.nn.LayerNorm(32);self.n2=torch.nn.LayerNorm(32)
        self.time=torch.nn.Sequential(torch.nn.Linear(127,64),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(64,127),torch.nn.Dropout(.1))
        self.feature=torch.nn.Sequential(torch.nn.Linear(32,64),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(64,32),torch.nn.Dropout(.1))
    def forward(self,x):
        x=x+self.time(self.n1(x).transpose(1,2)).transpose(1,2)
        return x+self.feature(self.n2(x))


class Mixer(torch.nn.Module):
    def __init__(self,unit):
        super().__init__();torch.manual_seed(15000+UNITS.index(unit));self.stem=torch.nn.Linear(15,32)
        self.blocks=torch.nn.ModuleList([Block(),Block()]);self.temporal=torch.nn.Linear(127,1)
        self.head=torch.nn.Sequential(torch.nn.LayerNorm(32),torch.nn.Linear(32,32),torch.nn.GELU(),torch.nn.Linear(32,1))
    def forward(self,x):
        h=torch.nn.functional.gelu(self.stem(x))
        for block in self.blocks:h=block(h)
        h=self.temporal(h.transpose(1,2)).squeeze(-1)
        return self.head(h).squeeze(-1)


def numpy_forward(model,x):
    from scipy.special import erf
    p={k:v.detach().cpu().numpy().astype(np.float64) for k,v in model.state_dict().items()}
    def linear(x,key):return x@p[key+'.weight'].T+p[key+'.bias']
    def norm(x,key):return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*p[key+'.weight']+p[key+'.bias']
    def gelu(x):return .5*x*(1+erf(x/np.sqrt(2.)))
    h=gelu(linear(np.asarray(x,np.float64),'stem'))
    for i in range(2):
        key='blocks.'+str(i);z=norm(h,key+'.n1').transpose(0,2,1);z=linear(gelu(linear(z,key+'.time.0')),key+'.time.3');h=h+z.transpose(0,2,1)
        h=h+linear(gelu(linear(norm(h,key+'.n2'),key+'.feature.0')),key+'.feature.3')
    h=linear(h.transpose(0,2,1),'temporal').squeeze(-1)
    return linear(gelu(linear(norm(h,'head.0'),'head.1')),'head.3').squeeze(-1)


def build(ctx,role):
    a=P.A.C.build(ctx,role);starts=[];at=0
    for s in ctx.prepared[role]['D10']:starts.extend([at]*len(s['gi']));at+=len(s['gi'])
    assert at==len(a['gi']);a['start']=np.array(starts,np.int64);groups=np.full(at,-1,np.int64);good=ctx.lookup[a['gi']]>=0
    groups[good]=ctx.R['clus'][ctx.lookup[a['gi'][good]]];a['groups']=groups;return a


def windows(x,starts,queries):
    if isinstance(x,np.ndarray):
        idx=queries[:,None]+np.arange(-126,1)[None];real=idx>=starts[queries,None];idx=np.maximum(idx,0)
        return np.concatenate((x[idx]*real[...,None],real[...,None].astype(np.float32)),2)
    q=torch.as_tensor(queries,device=x.device);idx=q[:,None]+torch.arange(-126,1,device=x.device)[None];real=idx>=starts[q,None]
    return torch.cat((x[idx.clamp_min(0)]*real[...,None],real[...,None].to(x.dtype)),2)


def summarize(unit,a,pred,pairs,seed=150):
    result={};names=list(pred);matrix=np.column_stack([pred[k] for k in names])
    for scope,(lo,hi) in P.A.BINS.items():
        mask=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);key=unit+'|'+scope;u,ids=np.unique(a['groups'][mask],return_inverse=True);n=len(u)
        if mask.sum()<30 or n<2:result[key]={'status':'NOT READ','rows':int(mask.sum()),'clusters':n};continue
        error=matrix[mask]-a['y'][mask,None];sq=error**2;point=sq.mean(0);count=np.bincount(ids,minlength=n)
        sums=np.array([np.bincount(ids,weights=sq[:,j],minlength=n) for j in range(len(names))]).T
        rng=np.random.default_rng([seed,zlib.crc32(key.encode())]);draw=[]
        for _ in range(40):
            w=rng.multinomial(n,np.repeat(1/n,n),size=500);draw.append(w@sums/(w@count)[:,None])
        draw=np.concatenate(draw);contrasts={}
        for name,ref in pairs:
            j,k=names.index(name),names.index(ref);ci=np.quantile(100*(draw[:,j]/draw[:,k]-1),[.025,.975])
            contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
        result[key]={'status':'EVALUATED','rows':int(mask.sum()),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'MSE_ci95':np.quantile(draw[:,j],[.025,.975]).tolist(),'RMSE_eV':float(np.sqrt(point[j])),'MAE_eV':float(np.abs(error[:,j]).mean()),'bias_eV':float(error[:,j].mean())} for j,name in enumerate(names)},'contrasts':contrasts}
    return result
