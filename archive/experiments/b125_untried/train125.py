"""Sufficient-learning, full-prefix GPU fits; no TEST construction."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import random
import time
import numpy as np
import torch
import common125 as C
import data125 as D
from models125 import Model,numpy_forward,training_loss

MIN_EPOCHS,MAX_EPOCHS,FIT_SECONDS=100,1000,7200

def make(kind,meta,device):
    torch.manual_seed(C.SEED);torch.cuda.manual_seed_all(C.SEED)
    return Model(kind,meta['stats']['ti_mu'],meta['stats']['ti_sd']).to(device)

def qualification(data,meta):
    s=next(s for s in data['train']['D10'] if len(s['gi'])>=64 and s['mask'][:64].any())
    n=64;x=torch.tensor(s['x'][:n][None],device='cuda')
    mask=torch.tensor(s['mask'][:n][None],device='cuda')
    target=torch.tensor(s['truth'][:n][None]/1000.,device='cuda');sd=meta['stats']['ti_sd']/1000.
    receipts={}
    for kind in C.KINDS:
        model=make(kind,meta,'cuda');opt=torch.optim.AdamW(model.parameters(),lr=.001)
        with torch.no_grad():model.readout[-1].weight.add_(.01)
        out=model(x);loss=training_loss(out,target,sd,mask,kind,model)
        e=((out-target)/sd).detach().cpu().numpy()[mask.cpu().numpy()]
        if kind=='huber':expected=np.where(abs(e)<=1,.5*e**2,abs(e)-.5).mean()
        elif kind=='student':expected=(2.5*np.log1p(e**2/4.)).mean()
        elif kind=='gaussian':
            lv=model.latest_logvar.detach().cpu().numpy()[mask.cpu().numpy()]
            expected=(.5*(lv+e**2*np.exp(-lv))).mean()
        else:expected=(e**2).mean()
        assert np.isclose(float(loss.detach()),expected,atol=2e-6,rtol=1e-5)
        loss.backward();assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        if kind=='gaussian':assert model.readout[-1].weight.grad[1].abs().sum()>0
        opt.step();model.eval()
        with torch.no_grad():
            full=model(x);logvar=model.latest_logvar.detach().cpu().numpy() if kind=='gaussian' else None
            state=None;seq=[]
            for j in range(n):
                p,state=model.forward_step(x[:,j],state);seq.append(p)
            sequential=torch.stack(seq,dim=1)
            assert torch.allclose(full,sequential,atol=3e-5,rtol=1e-4),kind+' stream'
            cut=n//2;assert torch.allclose(full[:,:cut],model(x[:,:cut]),atol=3e-5,rtol=1e-4),kind+' prefix'
            assert (full>0).all()
            weights={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
            independent,lv=numpy_forward(weights,x.cpu().numpy(),kind,meta['stats']['ti_mu'],meta['stats']['ti_sd'],return_logvar=True)
            assert np.allclose(full.cpu().numpy(),independent,atol=3e-5,rtol=1e-4),kind+' numpy'
            if kind=='gaussian':assert np.allclose(logvar,lv,atol=3e-5,rtol=1e-4)
            copy=make(kind,meta,'cuda');copy.load_state_dict(model.state_dict());copy.eval();assert torch.equal(copy(x),full)
            padded=torch.cat((x,torch.zeros_like(x[:,:3])),dim=1)
            assert torch.allclose(copy(padded)[:,:n],full,atol=3e-5,rtol=1e-4)
        receipts[kind]={'real_prefix_rows':n,'discarded_diagnostic_optimizer_steps':1,'finite_backward':True,
            'stream_prefix_reset_padding':True,'independent_numpy_mean_and_gaussian_logvariance':True,'independent_loss_formula':True,
            'max_numpy_difference_keV':float(np.max(np.abs(full.cpu().numpy()-independent)))}
    return {'all_pass':True,'variants':receipts,'scientific_production_checkpoints_created':0}


@torch.no_grad()
def validate(model,data,refs,export=False):
    model.eval();metrics=[];arrays={k:[] for k in ('prediction','truth','rule','row_idx','cluster','gp_fair','gp_mixture')}
    for rid,rule in enumerate(C.RULES):
        ids=[];pred=[];truth=[];clusters=[]
        for b in D.batches(data[rule]):
            m=b['mask'].numpy();p=model(b['x'].cuda()).cpu().numpy()*1000.
            ids.extend(b['row_idx'][m]);pred.extend(p[m]);truth.extend(b['truth_eV'][m]);clusters.extend(b['cluster'][m])
        ids=np.asarray(ids);order=np.argsort(ids);ids=ids[order]
        assert np.array_equal(ids,refs[rule]['row_idx'])
        p=np.asarray(pred)[order];y=np.asarray(truth)[order];cl=np.asarray(clusters)[order]
        metrics.append(float(np.mean((p.astype('float64')-y)**2)))
        if export:
            vals={'prediction':p,'truth':y,'rule':np.full(len(ids),rid),'row_idx':ids,'cluster':cl,'gp_fair':refs[rule]['gp'],'gp_mixture':refs[rule]['gp_mixture']}
            for k,v in vals.items():arrays[k].append(v)
    return metrics,({k:np.concatenate(v) for k,v in arrays.items()} if export else None)

def run(unit,kind,qualify=False):
    C.configure(unit);sources=C.sources();data,refs,meta=D.build(unit)
    C.save(C.OUT/'data'/f'{unit}.json',meta)
    if qualify:
        C.save(C.OUT/'qualification.json',{'sources':sources,**qualification(data,meta)})
        return
    q=C.read(C.OUT/'qualification.json');assert q['all_pass'] and q['sources']==sources
    folder=C.folder(unit,kind);folder.mkdir(parents=True,exist_ok=False)
    C.save(folder/'config.json',{'unit':unit,'kind':kind,'seed':C.SEED,'data':meta,'sources':sources,
        'parameters':sum(p.numel() for p in make(kind,meta,'cpu').parameters()),
        'minimum_epochs':MIN_EPOCHS,'maximum_epochs':MAX_EPOCHS,'fit_seconds':FIT_SECONDS,
        'objective':kind+' registered loss in TRAIN-normalized residual units; pure MSE VAL selection',
        'scope':'Previously untried robust losses, variance head and latent observers; exploratory no physical-state claim'})
    random.seed(C.SEED);np.random.seed(C.SEED)
    model=make(kind,meta,'cuda');opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=5,min_lr=1e-5)
    best,significant=float('inf'),float('inf');best_epoch,last,low=0,0,0;history=[];updates=0;converged=False
    start=time.monotonic();reason='epoch_safety_cap';sd=meta['stats']['ti_sd']/1000.
    for epoch in range(1,MAX_EPOCHS+1):
        segments,binding=D.epoch_segments(data['train'],unit,epoch);model.train();total=0.;objective_total=0.;count=0;interrupted=False
        lr=float(opt.param_groups[0]['lr'])
        for b in D.batches(segments,shuffle_seed=C.SEED*1000+epoch):
            if time.monotonic()-start>=FIT_SECONDS:interrupted=True;break
            mask=b['mask'].cuda()
            if not mask.any():continue
            opt.zero_grad(set_to_none=True);p=model(b['x'].cuda());e=(p[mask]-b['y'].cuda()[mask])/sd
            loss=training_loss(p,b['y'].cuda(),sd,mask,kind,model);assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            n=int(mask.sum());total+=float(e.detach().double().square().sum());objective_total+=float(loss.detach())*n;count+=n;updates+=1
        if interrupted:reason='wall_safety_incomplete_epoch';break
        vals,_=validate(model,data['val'],refs);score=float(np.mean(vals));sched.step(score)
        if score<best:
            best,best_epoch=score,epoch;C.atomic_pt(folder/'best.pt',model.state_dict())
        if score<significant*.999:significant,last=score,epoch
        low=low+1 if lr<=1e-5 else 0
        h={'epoch':epoch,'updates':updates,'training_normalized_MSE':total/count,'training_objective':objective_total/count,'train_count':count,
            'assignment_sha256':binding,'val_mse_by_rule_eV2':vals,'mean_val_mse_eV2':score,
            'lr_used':lr,'lr_next':float(opt.param_groups[0]['lr']),'low_lr_streak':low,
            'last_significant_epoch':last,'best_epoch':best_epoch,'elapsed_seconds':time.monotonic()-start}
        h['stop_check_elapsed_seconds']=time.monotonic()-start
        history.append(h);C.save(folder/'history.json',history)
        C.atomic_pt(folder/'latest.pt',{'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),
            'history':history,'next_epoch':epoch+1,'validated':True,'sources':sources,
            'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_numpy':np.random.get_state(),
            'rng_python':random.getstate(),'significant_best':significant,'last_significant_epoch':last,
            'low_lr_streak':low,'best_epoch':best_epoch,'best_val_mse':best})
        C.event(unit=unit,kind=kind,phase='epoch_complete',**h)
        if epoch>=MIN_EPOCHS and low>=10 and epoch-last>=20 and h['stop_check_elapsed_seconds']<FIT_SECONDS:
            converged,reason=True,'registered_statistical_stop';break
        if h['stop_check_elapsed_seconds']>=FIT_SECONDS:reason='wall_safety_after_validation';break
    assert history
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda',weights_only=True))
    _,saved=validate(model,data['val'],refs,True);np.savez_compressed(folder/'validation.npz',**saved)
    C.save(folder/'complete.json',{'all_pass':True,'converged':converged,'stop':reason,'epochs':len(history),
        'best_epoch':best_epoch,'best_val_mse':best,'updates':updates,'seconds':time.monotonic()-start,'sources':sources,
        'files':{p.name:C.sha(p) for p in folder.iterdir() if p.is_file()}})
    assert C.sources()==sources

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--unit',required=True,choices=C.UNITS);a.add_argument('--kind',choices=C.KINDS,default='direct');a.add_argument('--qualify',action='store_true');v=a.parse_args();run(v.unit,v.kind,v.qualify)
