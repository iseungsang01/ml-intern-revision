"""Source-pinned B148 helpers. Importing performs no scientific run."""
from pathlib import Path
import os,sys,subprocess,zlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b148'
sys.path.insert(0,str(HERE.parent/'b147_rtstyle'))
import common147 as C
O=C.O;np=C.np;torch=C.torch
UNITS=C.UNITS;TAUS=np.array([.1,1.,5.],dtype=np.float64)
ALPHAS=(1e-4,1e-3,1e-2,.1,1.)
ARMS=('TCN_offset','TCN_head','TCN_slow','TCN_balanced','snapshot','snapshot_slow','BES_slow','ECEI_slow')
CHOICES=('TCN_current','TCN_offset','TCN_head','TCN_slow','TCN_balanced')
BINS={'all':(-1e-8,np.inf),'0_100ms':(-1e-8,.1),'100_500ms':(.1,.5),'500_1000ms':(.5,1.),'1000_3000ms':(1.,3.),'3000ms_plus':(3.,np.inf)}


def pins():
    C.pins();os.environ['CES_B148_SCOPE']='ZERO_F_TARGETED_READOUT'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
    torch.set_num_threads(1)


def sources():
    commit=os.environ['KSTAR_B148_COMMIT'];receipt=O.load(ROOT/'data/.b147/complete.json')
    assert receipt['all_pass'];result=dict(receipt['sources'])
    for rel,h in result.items():assert O.sha(ROOT/rel)==h,'Legacy source drift '+rel
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B148.md']:
        rel=p.relative_to(ROOT).as_posix();head=subprocess.check_output(['git','show',commit+':'+rel],cwd=ROOT)
        assert head.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel
        result[rel]=O.sha(p)
    return result


def status(phase,unit=None,**kwargs):
    import time
    O.save((OUT/unit if unit else OUT)/'status.json',{'phase':phase,'unit':unit,'updated':time.time(),**kwargs})


def load_model(unit,device):
    p=ROOT/'data/.b136/fits'/unit/'TCN/ZERO.pt';info=O.load(p.parent/'complete.json')
    assert O.sha(p)==info['files']['ZERO.pt']
    model=O.D.model105.AnchorTCN().eval();model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return model.to(device),{'path':p.relative_to(ROOT).as_posix(),'sha256':O.sha(p)}


def ema(x,dt):
    assert len(x) and dt[0]==0 and np.isfinite(x).all() and (dt>=0).all()
    out=np.empty((len(x),3,13),np.float64);state=np.broadcast_to(x[0],(3,13)).copy()
    for j in range(len(x)):
        if j:
            a=np.exp(-dt[j]/TAUS)[:,None];state=a*state+(1-a)*x[j]
        out[j]=state
    return out.reshape(len(x),39)


def feature_rows(model,x):
    h=torch.nn.functional.gelu(model.stem(x))
    for block in model.blocks:h=block(h)
    hidden=model.heads.norm(h);pred=model.heads.head_F(hidden).squeeze(-1)
    return hidden,pred


def feature_set(ctx,role,model,device):
    a=C.build(ctx,role);hs=[];ps=[];slow=[];position=0;prefix_proof=[]
    with torch.inference_mode():
        for s in ctx.prepared[role]['D10']:
            length=len(s['gi']);f=a['X'][position:position+length];x=np.zeros((length,35),np.float32)
            x[:,:13]=f[:,:13];x[:,15]=f[:,13]
            xx=torch.from_numpy(x[None]).to(device);hidden,pred=feature_rows(model,xx)
            direct=model(xx)[...,0]
            assert torch.allclose(pred,direct,atol=1e-6,rtol=1e-6)
            hs.append(hidden[0].cpu().numpy());ps.append(pred[0].cpu().numpy())
            tm=ctx.G['time'][s['gi']];dt=np.r_[0.,np.diff(tm)];slow.append(ema(f[:,:13],dt))
            if role=='train' and len(prefix_proof)<2:
                cut=min(100,length);hp,pp=feature_rows(model,xx[:,:cut])
                assert torch.allclose(pp,pred[:,:cut],atol=1e-5,rtol=1e-5)
                # Independent prefix inputs from raw TRAIN sensor values.
                raw=ctx.G['fast'][s['gi'][:cut]].astype(np.float32)
                independent=np.zeros((cut,35),np.float32)
                fast=(raw-np.array(ctx.stats['fast_mu']))/np.array(ctx.stats['fast_sd'])
                independent[:,:13]=np.where(np.isfinite(fast),fast,0.)
                independent[:,15]=np.log1p(dt[:cut]);assert np.allclose(independent,x[:cut],atol=2e-6,rtol=2e-6)
                cpu=O.D.model105.AnchorTCN().eval();cpu.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()})
                state=None;original=[]
                for row in independent:
                    value,state=cpu.forward_step(torch.from_numpy(row[None]),state);original.append(float(value[0,0]))
                original=np.array(original);actual=pp[0].cpu().numpy()
                assert np.allclose(original*ctx.stats['ti_sd'],actual*ctx.stats['ti_sd'],atol=.1,rtol=1e-5)
                assert np.array_equal(ema(f[:cut,:13],dt[:cut]),slow[-1][:cut])
                prefix_proof.append({'rows':cut,'CPU_GPU_max_eV':float(np.max(np.abs(original-actual))*ctx.stats['ti_sd'])})
            position+=length
    assert position==len(a['gi'])
    a.update(hidden=np.concatenate(hs),base=np.concatenate(ps),slow=np.concatenate(slow))
    a['groups']=np.full(len(a['gi']),-1,np.int64);ok=ctx.lookup[a['gi']]>=0
    a['groups'][ok]=ctx.R['clus'][ctx.lookup[a['gi'][ok]]]
    assert (a['groups'][a['eligible']]>=0).all()
    return a,prefix_proof


def features(a,arm):
    fast=a['X'];slow=a['slow'];n=len(fast)
    if arm=='TCN_offset':return np.empty((n,0),np.float64)
    if arm in ('TCN_head','TCN_balanced','TCN_slow'):
        cols=[a['hidden'],fast,a['base'][:,None]]
        if arm=='TCN_slow':cols.append(slow)
        return np.concatenate(cols,1).astype(np.float64)
    if arm=='snapshot':return fast.astype(np.float64)
    if arm=='snapshot_slow':return np.c_[fast,slow].astype(np.float64)
    ids=np.arange(9) if arm=='BES_slow' else np.arange(9,13)
    si=np.concatenate([ids+13*k for k in range(3)])
    return np.c_[fast[:,ids],fast[:,13],slow[:,si]].astype(np.float64)


def calibration(groups,unit):
    unique=np.unique(groups);assert len(unique)>=3
    order=np.random.default_rng([148,UNITS.index(unit)]).permutation(unique)
    held=order[:max(1,int(np.ceil(.2*len(order))))];cal=np.isin(groups,held)
    assert cal.any() and (~cal).any() and not set(groups[cal])&set(groups[~cal])
    return cal


def weights(groups,balanced):
    if not balanced:return np.ones(len(groups),np.float64)
    _,ids,count=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/count[ids];return w/w.mean()


def ridge(x,y,groups,alpha,balanced,device='cpu',numpy=False):
    w=weights(groups,balanced);mu=x.mean(0);sd=x.std(0);sd=np.where(sd<1e-8,1.,sd)
    z=(x-mu)/sd;xm=np.average(z,axis=0,weights=w);ym=float(np.average(y,weights=w));zc=z-xm;yc=y-ym
    if x.shape[1]==0:beta=np.empty(0,np.float64)
    elif numpy:
        gram=np.einsum('ni,n,nj->ij',zc,w,zc,optimize=True)/w.sum()+alpha*np.eye(x.shape[1])
        rhs=np.einsum('ni,n,n->i',zc,w,yc,optimize=True)/w.sum();beta=np.linalg.solve(gram,rhs)
    else:
        a=torch.as_tensor(zc,device=device,dtype=torch.float64);v=torch.as_tensor(w,device=device);b=torch.as_tensor(yc,device=device)
        gram=a.T@(v[:,None]*a)/v.sum()+alpha*torch.eye(x.shape[1],device=device,dtype=torch.float64)
        beta=torch.linalg.solve(gram,a.T@(v*b)/v.sum()).cpu().numpy()
    return {'mu':mu,'sd':sd,'beta':beta,'intercept':ym-float(xm@beta),'alpha':float(alpha),'balanced':balanced}


def apply(x,model):return ((x-model['mu'])/model['sd'])@model['beta']+model['intercept']


def references(ctx,unit,a):
    refs,receipt=C.references(unit,a)
    actual=a['base']*ctx.stats['ti_sd']+ctx.stats['ti_mu']
    assert np.allclose(actual,refs['TCN_extended'],atol=.1,rtol=1e-5),'Frozen TCN changed'
    return refs,receipt,float(np.max(np.abs(actual-refs['TCN_extended'])))


def summarize(unit,a,pred):
    names=list(pred);matrix=np.column_stack([pred[k] for k in names]);result={}
    pairs=[(name,ref) for name in ARMS+('TRAIN_selected',) for ref in ('TCN_current','LSTM_B134') if ref in names]
    pairs += [('TCN_slow','TCN_head'),('TCN_balanced','TCN_head'),('snapshot_slow','snapshot'),('snapshot_slow','BES_slow'),('snapshot_slow','ECEI_slow')]
    for scope,(lo,hi) in BINS.items():
        mask=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);key=unit+'|'+scope
        unique,inv=np.unique(a['groups'][mask],return_inverse=True);n=len(unique)
        if mask.sum()<30 or n<2:result[key]={'status':'NOT READ','rows':int(mask.sum()),'clusters':n};continue
        err=matrix[mask]-a['y'][mask,None];e=err**2;point=e.mean(0)
        count=np.bincount(inv,minlength=n);sums=np.array([np.bincount(inv,weights=e[:,j],minlength=n) for j in range(len(names))]).T
        alternative=np.zeros_like(sums);np.add.at(alternative,inv,e);assert np.allclose(sums,alternative,rtol=1e-11,atol=1e-4)
        assert np.allclose(point,sums.sum(0)/count.sum(),rtol=1e-11)
        rng=np.random.default_rng([148,zlib.crc32(key.encode())]);draws=[];other=[]
        for _ in range(40):
            w=rng.multinomial(n,np.full(n,1/n),size=500)
            draws.append(w@sums/(w@count)[:,None]);other.append(np.einsum('bg,gm->bm',w,alternative)/np.einsum('bg,g->b',w,count)[:,None])
        draws=np.concatenate(draws);other=np.concatenate(other);contrasts={}
        assert np.allclose(draws,other,rtol=1e-11,atol=1e-4)
        for name,ref in pairs:
            j,k=names.index(name),names.index(ref);ci=np.quantile(100*(draws[:,j]/draws[:,k]-1),[.025,.975])
            ci2=np.percentile(100*(other[:,j]/other[:,k]-1),[2.5,97.5]);assert np.allclose(ci,ci2,atol=1e-8,rtol=1e-8)
            contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
        result[key]={'status':'EVALUATED','rows':int(mask.sum()),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'MSE_ci95':np.quantile(draws[:,j],[.025,.975]).tolist(),'RMSE_eV':float(np.sqrt(point[j])),'MAE_eV':float(np.abs(err[:,j]).mean()),'bias_eV':float(err[:,j].mean())} for j,name in enumerate(names)},'contrasts':contrasts}
    return result
