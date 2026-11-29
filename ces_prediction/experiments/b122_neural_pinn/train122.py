"""Matched neural controls and differential-residual PINNs on real TRAIN/VAL only."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import random
import time
import numpy as np
import torch
import common122 as C
import data122 as D
from models122 import NeuralPINN,numpy_curve

BATCH=2048
MIN_EPOCHS,MAX_EPOCHS,FIT_SECONDS=100,500,3600


def tensors(a,device):
    return {k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in a.items()
            if k in ('context','tau','anchor','forcing','truth')}


def qualification(data):
    # Use an actual TRAIN prefix only; perturb weights without any optimizer step
    # so derivative agreement is nontrivial even with a zero-initialized output head.
    torch.manual_seed(C.SEED);m=NeuralPINN('combined').cuda()
    with torch.no_grad():m.net[4].weight.add_(.01)
    a={k:v[:8] for k,v in data.items()};b=tensors(a,'cuda')
    tau=b['tau'][:,0:1]
    value,derivative,residual=m.residual(b['context'],tau,b['anchor'],b['forcing'][:,0])
    w={k:v.detach().cpu().numpy() for k,v in m.state_dict().items()}
    nv,nd=numpy_curve(w,a['context'],a['tau'][:,0:1],a['anchor'],True)
    assert np.allclose(value.detach().cpu().numpy(),nv,rtol=1e-5,atol=1e-5)
    assert np.allclose(derivative.detach().cpu().numpy(),nd,rtol=1e-5,atol=1e-5)
    assert torch.allclose(m(b['context'],torch.zeros_like(tau),b['anchor']),b['anchor'],rtol=1e-5,atol=1e-6)
    loss=(value-b['truth'][:,None]/1000).square().mean()+.1*residual.square().mean()
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    return {'all_pass':True,'real_TRAIN_examples':len(a['truth']),'optimizer_steps':0,
            'independent_numpy_forward_derivative':True,'exact_positive_initial_boundary':True}


def predict(model,t):
    values=[]
    with torch.no_grad():
        for begin in range(0,len(t['truth']),BATCH*4):
            sl=slice(begin,begin+BATCH*4)
            values.append(model(t['context'][sl],t['tau'][sl,0:1],t['anchor'][sl]).squeeze(1).cpu().numpy()*1000.)
    return np.concatenate(values)


def run(unit,kind,qualify=False):
    C.configure(unit);sources=C.sources();data,meta=D.build(unit)
    if qualify:
        C.save(C.OUT/'qualification.json',{'sources':sources,**qualification(data['train'])})
        return
    q=C.read(C.OUT/'qualification.json');assert q['all_pass'] and q['sources']==sources
    folder=C.folder(unit,kind);folder.mkdir(parents=True,exist_ok=False)
    C.save(folder/'config.json',{'unit':unit,'kind':kind,'seed':C.SEED,'sources':sources,'data':meta,
        'min_epochs':MIN_EPOCHS,'max_epochs':MAX_EPOCHS,'fit_seconds':FIT_SECONDS,
        'lambda_equation':.1,'lambda_rate':.1,'TRAIN_VAL_only':True})
    random.seed(C.SEED);np.random.seed(C.SEED);torch.manual_seed(C.SEED);torch.cuda.manual_seed_all(C.SEED)
    model=NeuralPINN(kind).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=5,min_lr=1e-5)
    train,val=tensors(data['train'],'cuda'),tensors(data['val'],'cuda')
    best,significant=float('inf'),float('inf');last,low,best_epoch=0,0,0
    history=[];converged=False;updates=0;reason='epoch_safety_cap'
    started=time.monotonic();deadline=started+FIT_SECONDS
    for epoch in range(1,MAX_EPOCHS+1):
        selected=D.epoch_indices(data['train'],unit,epoch)
        model.train();loss_sum=0.;count=0;interrupted=False;lr=float(optimizer.param_groups[0]['lr'])
        components=np.zeros(3)
        for begin in range(0,len(selected),BATCH):
            if time.monotonic()>=deadline:interrupted=True;break
            ix=selected[begin:begin+BATCH]
            ctx,a=train['context'][ix],train['anchor'][ix]
            optimizer.zero_grad(set_to_none=True)
            out=model(ctx,train['tau'][ix,0:1],a)
            target=train['truth'][ix,None]/1000.
            fit=(out-target).square().mean();eq=fit*0.;rate=fit*0.
            if kind in ('relaxation','rate','heating','combined'):
                # Two existing timestamps, endpoint and actual mid-row; no artificial observations.
                c2=ctx.repeat_interleave(2,dim=0);a2=a.repeat_interleave(2,dim=0)
                tau=train['tau'][ix].reshape(-1,1);forcing=train['forcing'][ix].reshape(-1,3)
                _,derivative,residual=model.residual(c2,tau,a2,forcing)
                if kind in ('relaxation','heating','combined'):eq=residual.square().mean()
                if kind in ('rate','combined'):
                    bound=meta['slope_bound_keV_per_s']
                    rate=(torch.relu(derivative.abs()-bound)/bound).square().mean()
            loss=fit+.1*eq+.1*rate
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            n=len(ix);loss_sum+=float(loss.detach())*n;count+=n;updates+=1
            components+=np.asarray([float(fit.detach()),float(eq.detach()),float(rate.detach())])*n
        if interrupted:reason='wall_safety_incomplete_epoch';break
        model.eval();p=predict(model,val)
        mse=[float(np.mean((p[data['val']['rule']==r].astype('float64')-data['val']['truth'][data['val']['rule']==r])**2)) for r in range(7)]
        score=float(np.mean(mse));scheduler.step(score)
        if score<best:
            best,best_epoch=score,epoch;C.atomic_pt(folder/'best.pt',model.state_dict())
        if score<significant*.999:significant,last=score,epoch
        low=low+1 if lr<=1e-5 else 0
        entry={'epoch':epoch,'updates':updates,'train_count':count,'train_objective':loss_sum/count,
            'data_eq_rate':(components/count).tolist(),'val_mse_by_rule_eV2':mse,'mean_val_mse_eV2':score,
            'lr_used':lr,'lr_next':float(optimizer.param_groups[0]['lr']),'low_lr_streak':low,
            'last_significant_epoch':last,'best_epoch':best_epoch,'elapsed_seconds':time.monotonic()-started}
        history.append(entry);C.save(folder/'history.json',history)
        C.atomic_pt(folder/'latest.pt',{'model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'scheduler':scheduler.state_dict(),'history':history,'next_epoch':epoch+1,'validated':True,
            'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),
            'rng_numpy':np.random.get_state(),'rng_python':random.getstate(),
            'significant_best':significant,'last_significant_epoch':last,'low_lr_streak':low,
            'best_epoch':best_epoch,'best_val_mse':best,'sources':sources})
        C.event(unit=unit,kind=kind,phase='epoch_complete',**entry)
        if epoch>=MIN_EPOCHS and low>=10 and epoch-last>=20 and time.monotonic()<deadline:
            converged,reason=True,'registered_statistical_stop';break
        if time.monotonic()>=deadline:reason='wall_safety_after_validation';break
    assert history
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda',weights_only=True));model.eval()
    p=predict(model,val)
    np.savez_compressed(folder/'validation.npz',prediction=p,**{k:data['val'][k] for k in
        ('truth','rule','row_idx','cluster','gp_fair','gi','source_gi','mid_gi')})
    C.save(folder/'complete.json',{'all_pass':True,'converged':converged,'stop':reason,
        'epochs':len(history),'best_epoch':best_epoch,'best_val_mse':best,'updates':updates,
        'sources':sources,'seconds':time.monotonic()-started,
        'files':{p.name:C.sha(p) for p in folder.iterdir() if p.is_file()}})
    assert C.sources()==sources


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',required=True,choices=C.UNITS)
    p.add_argument('--kind',required=True,choices=C.KINDS);p.add_argument('--qualify',action='store_true')
    a=p.parse_args();run(a.unit,a.kind,a.qualify)
