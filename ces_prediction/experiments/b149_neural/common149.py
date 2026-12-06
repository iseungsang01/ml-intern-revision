"""Fixed B149 causal neural models, data packing and source identity."""
import os,sys,subprocess,time,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b149'
sys.path.insert(0,str(HERE.parent/'b148_targeted'))
import common148 as A
O=A.O;np=A.np;torch=A.torch;UNITS=A.UNITS
TCN_ARMS=('neural_continue','neural_balanced','neural_current_branch','neural_slow_branch')
LSTM_ARMS=('lstm_continue','lstm_balanced')
ARMS=TCN_ARMS+LSTM_ARMS
EPOCHS=64
CHECKPOINTS=(8,16,32,64)


def pins():
    A.pins();os.environ['CES_B149_SCOPE']='ZERO_F_NEURAL_CORRECTIONS'
    torch.backends.cudnn.benchmark=False


def sources():
    result=A.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B149.md']:
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B149_COMMIT']+':'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel
        result[rel]=O.sha(p)
    return result


def status(phase,unit=None,**kwargs):
    O.save((OUT/unit if unit else OUT)/'status.json',{'phase':phase,'unit':unit,'updated':time.time(),**kwargs})


class Model(torch.nn.Module):
    def __init__(self,unit,arm,device='cpu'):
        super().__init__();assert arm in ARMS;self.arm=arm
        if arm in LSTM_ARMS:
            p=ROOT/'data/.b136/fits'/unit/'LSTM/ZERO.pt';info=O.load(p.parent/'complete.json');assert O.sha(p)==info['files']['ZERO.pt']
            self.backbone=O.D.models116.LSTM();self.backbone.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        else:self.backbone,_=A.load_model(unit,'cpu')
        self.branch=None
        if 'branch' in arm:
            torch.manual_seed(14900+UNITS.index(unit))
            self.branch=torch.nn.Sequential(torch.nn.Linear(53,32),torch.nn.GELU(),torch.nn.Linear(32,1))
            torch.nn.init.zeros_(self.branch[-1].weight);torch.nn.init.zeros_(self.branch[-1].bias)
        self.to(device)

    def delta(self,x,slow):
        if self.branch is None:return 0.
        if self.arm=='neural_current_branch':slow=torch.zeros_like(slow)
        return self.branch(torch.cat((x[...,:13],x[...,15:16],slow),dim=-1)).squeeze(-1)

    def forward(self,x,slow):
        base=self.backbone(x)
        if self.arm not in LSTM_ARMS:base=base[...,0]
        return base+self.delta(x,slow)

    def step(self,x,slow,state=None):
        base,state=self.backbone.forward_step(x,state)
        if self.arm not in LSTM_ARMS:base=base[...,0]
        return base+self.delta(x,slow),state

    def stream(self,x,state=None):
        assert self.arm in LSTM_ARMS
        h,state=self.backbone.recurrent(x,state)
        return self.backbone.readout(h).squeeze(-1),state


def build(ctx,role):
    a=A.C.build(ctx,role);x=np.zeros((len(a['gi']),35),np.float32);x[:,:13]=a['X'][:,:13];x[:,15]=a['X'][:,13]
    slow=[];windows=[];segments=[];at=0
    for s in ctx.prepared[role]['D10']:
        n=len(s['gi']);segments.append((at,n));dt=np.r_[0.,np.diff(ctx.G['time'][s['gi']])];slow.append(A.ema(x[at:at+n,:13],dt))
        for start in range(0,n,32):
            stop=min(n,start+32);begin=max(0,start-126)
            if a['eligible'][at+start:at+stop].any():windows.append((at+begin,stop-begin,start-begin,stop-begin))
        at+=n
    assert at==len(x);a['X35']=x;a['slow']=np.concatenate(slow).astype(np.float32);a['windows']=np.array(windows,np.int64);a['segments']=np.array(segments,np.int64)
    groups=np.full(len(x),-1,np.int64);good=ctx.lookup[a['gi']]>=0;groups[good]=ctx.R['clus'][ctx.lookup[a['gi'][good]]];a['groups']=groups
    assert (groups[a['eligible']]>=0).all()
    return a


def device_data(a,stats,device):
    eligible=a['eligible'];y=np.zeros(len(eligible),np.float32);y[eligible]=(a['y'][eligible]-stats['ti_mu'])/stats['ti_sd']
    weights=np.ones(len(y),np.float32);weights[eligible]=A.weights(a['groups'][eligible],True)
    raw={'x':a['X35'],'slow':a['slow'],'y':y,'mask':eligible,'weight':weights}
    return {k:torch.from_numpy(v).to(device) for k,v in raw.items()}


def batch(data,windows):
    start,length,lo,hi=windows.T;pos=torch.arange(int(length.max()),device=data['x'].device)[None]
    starts=torch.as_tensor(start,device=pos.device)[:,None];lengths=torch.as_tensor(length,device=pos.device)[:,None]
    idx=(starts+pos).clamp_max(len(data['x'])-1);real=pos<lengths
    x=data['x'][idx]*real[...,None];slow=data['slow'][idx]*real[...,None]
    target=(pos>=torch.as_tensor(lo,device=pos.device)[:,None])&(pos<torch.as_tensor(hi,device=pos.device)[:,None])
    mask=data['mask'][idx]&real&target
    return x,slow,data['y'][idx],mask,data['weight'][idx]


def summarize(unit,a,pred):
    names=list(pred);matrix=np.column_stack([pred[k] for k in names]);result={}
    pairs=[]
    for epoch in CHECKPOINTS:
        suffix='_e'+str(epoch)
        pairs.extend((n+suffix,r) for n in ARMS for r in ('TCN_extended','LSTM_B134'))
        pairs.extend((left+suffix,right+suffix) for left,right in [('neural_balanced','neural_continue'),('neural_current_branch','neural_continue'),('neural_slow_branch','neural_current_branch'),('neural_slow_branch','neural_continue'),('lstm_balanced','lstm_continue')])
    pairs.extend((n+'_e64',n+'_e8') for n in ARMS)
    pairs.extend((n+'_e64',n+'_e32') for n in ARMS)
    for scope,(lo,hi) in A.BINS.items():
        mask=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);key=unit+'|'+scope;u,ids=np.unique(a['groups'][mask],return_inverse=True);n=len(u)
        if mask.sum()<30 or n<2:result[key]={'status':'NOT READ','rows':int(mask.sum()),'clusters':n};continue
        err=matrix[mask]-a['y'][mask,None];e=err**2;point=e.mean(0);count=np.bincount(ids,minlength=n)
        sums=np.array([np.bincount(ids,weights=e[:,j],minlength=n) for j in range(len(names))]).T
        alternative=np.zeros_like(sums);np.add.at(alternative,ids,e);assert np.allclose(sums,alternative,atol=1e-4,rtol=1e-11)
        rng=np.random.default_rng([149,zlib.crc32(key.encode())]);draw=[]
        for _ in range(40):
            w=rng.multinomial(n,np.repeat(1/n,n),size=500);d=w@sums/(w@count)[:,None]
            assert np.allclose(d,np.einsum('bc,cm->bm',w,alternative)/np.einsum('bc,c->b',w,count)[:,None],atol=1e-4,rtol=1e-11);draw.append(d)
        draw=np.concatenate(draw);contrasts={}
        for name,ref in pairs:
            j,k=names.index(name),names.index(ref);ci=np.quantile(100*(draw[:,j]/draw[:,k]-1),[.025,.975])
            contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
        result[key]={'status':'EVALUATED','rows':int(mask.sum()),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'MSE_ci95':np.quantile(draw[:,j],[.025,.975]).tolist(),'RMSE_eV':float(np.sqrt(point[j])),'MAE_eV':float(np.abs(err[:,j]).mean()),'bias_eV':float(err[:,j].mean())} for j,name in enumerate(names)},'contrasts':contrasts}
    return result
